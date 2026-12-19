// Draws a scene's placed cards as palette indices: `reference.rs`'s `Band::draw`, four pixels of a row per
// invocation (one word of the frame). Each workgroup is a 16×16 tile and walks its tile's cards in the scene's order,
// keeping each pixel's column and what the columns before it came to in registers. A card is read and its homography
// taken once for the four: the next pixel's is two half pixels on, so whole-number adds. Whole numbers only, so every
// pixel is the reference's: 32-bit for narrow cards (`Placed::narrow`: most, and GPUs without native 64-bit integers
// emulate them slowly), 64-bit where `Placed::sample` needs it.

struct Placed {
    to_sprite: array<i64, 9>, // half pixels from the box's top-left (X, Y, 1) to (U, V, W)
    fold: array<i64, 3>,      // the half of a folded ground tile it keeps: fold[0] s + fold[1] t + fold[2] >= 0
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    push: i32,
    push_x: i32,
    push_y: i32,
    atlas_origin: u32, // the sprite's top-left, as an index into the atlas
    size: u32,         // width | height << 16
    column: u32,       // the column + 1 | BLENDED | BLEND_SOURCE | NARROW | GROUND | SURFACE | UNDER | DITHER | DITHER_ODD | SNAP
    remap: u32,
    remap_size: u32,
    under_origin: u32, // an overlay's tile's ground sprite (reference.rs `Placed::under_origin`)
    under_size: u32,
    under_x: i32,
    under_y: i32,
    snap_x: i32,       // the sprite's top-left moved whole pixels (reference.rs `Placed::snap`)
    snap_y: i32,
}

struct Params {
    width: u32,
    height: u32,
    tiles_x: u32,
    backing: u32,
    max_push: i32,
    pitch_words: u32, // a row of the frame, in words
    edge_shift: u32,  // the margin (reference.rs `edge_shift`)
}

const ATLAS_SIZE: u32 = 8192u;
const COLUMN_MASK: u32 = 0x7FFFu;
const FILLED: u32 = 0x8000u;
const BLENDED: u32 = 0x10000u;
const BLEND_SOURCE: u32 = 0x20000u;
const NARROW: u32 = 0x40000u;
const GROUND: u32 = 0x80000u;
const SURFACE: u32 = 0x100000u;
const UNDER: u32 = 0x200000u;
const DITHER: u32 = 0x400000u;     // reference.rs `Placed::dither`, and its parity
const DITHER_ODD: u32 = 0x800000u;
const SNAP: u32 = 0x1000000u;
const VEIL_MARGIN: i32 = 256; // reference.rs VEIL_MARGIN
const OFF: vec2<i32> = vec2<i32>(-1, -1);

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> atlas: array<u32>; // four indices to a word, little end first
@group(0) @binding(2) var<storage, read> remaps: array<u32>;
@group(0) @binding(3) var<storage, read> placed: array<Placed>;
@group(0) @binding(4) var<storage, read> tile_starts: array<u32>; // a tile's cards are tile_cards[start..next start]
@group(0) @binding(5) var<storage, read> tile_cards: array<u32>;
@group(0) @binding(6) var<storage, read_write> frame: array<u32>; // rows of pitch_words

fn atlas_index(i: u32) -> u32 {
    return (atlas[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
}

fn remap_index(i: u32) -> u32 {
    return (remaps[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
}

// a / b for 0 <= a and 0 < b (both under 2^62), or -1 when it is `limit` or more. 64-bit division is slow on GPUs
// that emulate it, so a float estimate is corrected to the exact floor: it is within one of it below 2^17.
fn floor_divide(a: i64, b: i64, limit: u32) -> i32 {
    let estimate = f32(a) / f32(b);
    if estimate >= f32(limit) + 1.0 {
        return -1;
    }
    var q = i32(estimate);
    let r = a - i64(q) * b;
    if r < 0li {
        q -= 1;
    } else if r >= b {
        q += 1;
    }
    if q >= i32(limit) {
        return -1;
    }
    return q;
}

// floor_divide in 32 bits, for 0 <= a, 0 < b, both under 2^30: q b stays under 2^31
fn floor_divide32(a: i32, b: i32, limit: u32) -> i32 {
    let estimate = f32(a) / f32(b);
    if estimate >= f32(limit) + 1.0 {
        return -1;
    }
    var q = i32(estimate);
    let r = a - q * b;
    if r < 0 {
        q -= 1;
    } else if r >= b {
        q += 1;
    }
    if q >= i32(limit) {
        return -1;
    }
    return q;
}

// The sprite pixel at a narrow card's (U, V, W) off the ground, or OFF
fn plain32(size: u32, fold: vec3<i32>, u: i32, v: i32, w: i32) -> vec2<i32> {
    if w <= 0 || u < 0 || v < 0 {
        return OFF;
    }
    let s = floor_divide32(u, w, size & 0xFFFFu);
    let t = floor_divide32(v, w, size >> 16u);
    if s < 0 || t < 0 || fold.x * s + fold.y * t + fold.z < 0 {
        return OFF;
    }
    return vec2<i32>(s, t);
}

// The same for a wide card
fn plain64(size: u32, fold: array<i64, 3>, u: i64, v: i64, w: i64) -> vec2<i32> {
    if w <= 0li || u < 0li || v < 0li {
        return OFF;
    }
    let s = floor_divide(u, w, size & 0xFFFFu);
    let t = floor_divide(v, w, size >> 16u);
    if s < 0 || t < 0 || fold[0] * i64(s) + fold[1] * i64(t) + fold[2] < 0li {
        return OFF;
    }
    return vec2<i32>(s, t);
}

// A sprite pixel along an axis of a narrow card and the way to the one beside it, when within the margin of it
// (reference.rs `Placed::sample`); -2 when off the card
fn cell32(a: i32, w: i32, size: u32, margin: i32) -> vec2<i32> {
    if a < -margin {
        return vec2<i32>(-2, 0);
    }
    if a < 0 {
        return vec2<i32>(-1, 1);
    }
    let q = floor_divide32(a, w, size + 1u);
    if q < 0 {
        return vec2<i32>(-2, 0);
    }
    let r = a - q * w;
    if 0 < r && r < margin {
        return vec2<i32>(q, -1);
    }
    if r >= w - margin {
        return vec2<i32>(q, 1);
    }
    return vec2<i32>(q, 0);
}

// The same for a wide card
fn cell64(a: i64, w: i64, size: u32, margin: i64) -> vec2<i32> {
    if a < -margin {
        return vec2<i32>(-2, 0);
    }
    if a < 0li {
        return vec2<i32>(-1, 1);
    }
    let q = floor_divide(a, w, size + 1u);
    if q < 0 {
        return vec2<i32>(-2, 0);
    }
    let r = a - i64(q) * w;
    if 0li < r && r < margin {
        return vec2<i32>(q, -1);
    }
    if r >= w - margin {
        return vec2<i32>(q, 1);
    }
    return vec2<i32>(q, 0);
}

// The sprite pixel at a narrow ground card's (U, V, W) and the ways to those beside it: (s, t, ds, dt), s -2 when off
fn sample32(size: u32, u: i32, v: i32, w: i32) -> vec4<i32> {
    if w <= 0 {
        return vec4<i32>(-2, 0, 0, 0);
    }
    let margin = w >> params.edge_shift;
    let s = cell32(u, w, size & 0xFFFFu, margin);
    let t = cell32(v, w, size >> 16u, margin);
    if s.x == -2 || t.x == -2 {
        return vec4<i32>(-2, 0, 0, 0);
    }
    return vec4<i32>(s.x, t.x, s.y, t.y);
}

// The same for a wide card
fn sample64(size: u32, u: i64, v: i64, w: i64) -> vec4<i32> {
    if w <= 0li {
        return vec4<i32>(-2, 0, 0, 0);
    }
    let margin = w >> params.edge_shift;
    let s = cell64(u, w, size & 0xFFFFu, margin);
    let t = cell64(v, w, size >> 16u, margin);
    if s.x == -2 || t.x == -2 {
        return vec4<i32>(-2, 0, 0, 0);
    }
    return vec4<i32>(s.x, t.x, s.y, t.y);
}

// Whether a ground card's sprite pixel is on it
fn inside(card: Placed, s: i32, t: i32) -> bool {
    if s < 0 || t < 0 || s >= i32(card.size & 0xFFFFu) || t >= i32(card.size >> 16u) {
        return false;
    }
    if (card.column & NARROW) != 0u {
        return i32(card.fold[0]) * s + i32(card.fold[1]) * t + i32(card.fold[2]) >= 0;
    }
    return card.fold[0] * i64(s) + card.fold[1] * i64(t) + card.fold[2] >= 0li;
}

// Whether a ground card's sprite pixel is on it and shows anything
fn shows(card: Placed, s: i32, t: i32) -> bool {
    return inside(card, s, t) && atlas_index(card.atlas_origin + u32(t) * ATLAS_SIZE + u32(s)) != 0u;
}

// Whether an overlay's tile's ground shows anything at its sprite pixel (reference.rs `Placed::under_shows`)
fn under_shows(card: Placed, s: i32, t: i32) -> bool {
    let gs = s + card.under_x;
    let gt = t + card.under_y;
    if gs < 0 || gt < 0 || gs >= i32(card.under_size & 0xFFFFu) || gt >= i32(card.under_size >> 16u) {
        return false;
    }
    return atlas_index(card.under_origin + u32(gt) * ATLAS_SIZE + u32(gs)) != 0u;
}

// Whether sprite pixel (s, t) of a dithered overlay is on pixel (x, y)'s checkerboard parity (reference.rs
// `Placed::parity`)
fn parity(card: Placed, x: i32, y: i32, s: i32, t: i32) -> bool {
    let odd = select(0, 1, (card.column & DITHER_ODD) != 0u);
    return ((s + t + x + y + odd) & 1) == 0;
}

// Whether a dithered overlay's sprite pixel has one beside it that shows: solid there, where parity shows nothing
fn solid(card: Placed, s: i32, t: i32) -> bool {
    return shows(card, s + 1, t) || shows(card, s - 1, t) || shows(card, s, t + 1) || shows(card, s, t - 1);
}

// For a dithered overlay's sprite pixel c at (U, V, W) / W: the way to the nearer neighbour along each axis (1 just
// before the card) and whether across is nearer (reference.rs `Placed::snap`), narrow and wide
fn ways32(c: vec2<i32>, u: i32, v: i32, w: i32) -> vec3<i32> {
    let rs = u - c.x * w;
    let rt = v - c.y * w;
    let ms = select(1, -1, u >= 0 && 2 * rs < w);
    let mt = select(1, -1, v >= 0 && 2 * rt < w);
    let cost_s = select(w - rs, rs, 2 * rs < w);
    let cost_t = select(w - rt, rt, 2 * rt < w);
    return vec3<i32>(ms, mt, select(0, 1, cost_s <= cost_t));
}

fn ways64(c: vec2<i32>, u: i64, v: i64, w: i64) -> vec3<i32> {
    let rs = u - i64(c.x) * w;
    let rt = v - i64(c.y) * w;
    let ms = select(1, -1, u >= 0li && 2li * rs < w);
    let mt = select(1, -1, v >= 0li && 2li * rt < w);
    let cost_s = select(w - rs, rs, 2li * rs < w);
    let cost_t = select(w - rt, rt, 2li * rt < w);
    return vec3<i32>(ms, mt, select(0, 1, cost_s <= cost_t));
}

// The ground's sprite pixel sampled (`sample32`/`sample64`) for pixel (x, y) if it shows, else the first beside it
// within the margin that does, or OFF; but an overlay's that shows nothing over its tile's ground is a hole in it,
// OFF, and on a dithered one those beside on the pixel's parity come first (reference.rs `Placed::sample`)
fn pick(card: Placed, c: vec4<i32>, x: i32, y: i32, ways: vec3<i32>) -> vec2<i32> {
    if c.x == -2 {
        return OFF;
    }
    if shows(card, c.x, c.y) {
        return c.xy;
    }
    if (card.column & UNDER) != 0u && inside(card, c.x, c.y) && under_shows(card, c.x, c.y) {
        return OFF;
    }
    let dither = (card.column & DITHER) != 0u;
    if dither {
        // Those on the pixel's parity (reference.rs `Placed::sample`): across and along where the sprite pixel there is
        // on it, else beside, the margin's way then towards the nearer edge; their holes are holes
        if c.z == 0 && c.w == 0 {
            return OFF;
        }
        let ms = select(ways.x, c.z, c.z != 0);
        let mt = select(ways.y, c.w, c.w != 0);
        var at: array<vec2<i32>, 2>;
        var n = 1;
        if parity(card, x, y, c.x, c.y) {
            at[0] = vec2<i32>(c.x + ms, c.y + mt);
        } else if c.z != 0 {
            at[0] = vec2<i32>(c.x + ms, c.y);
            at[1] = vec2<i32>(c.x, c.y + mt);
            n = 2;
        } else {
            at[0] = vec2<i32>(c.x, c.y + mt);
            at[1] = vec2<i32>(c.x + ms, c.y);
            n = 2;
        }
        for (var i = 0; i < n; i++) {
            if shows(card, at[i].x, at[i].y) {
                return at[i];
            }
            if on_tile(card, at[i].x, at[i].y) {
                return OFF;
            }
        }
    }
    // Else the first beside that shows; on a dithered overlay only where it is solid
    if c.z != 0 && shows(card, c.x + c.z, c.y) && (!dither || solid(card, c.x + c.z, c.y)) {
        return vec2<i32>(c.x + c.z, c.y);
    }
    if c.w != 0 && shows(card, c.x, c.y + c.w) && (!dither || solid(card, c.x, c.y + c.w)) {
        return vec2<i32>(c.x, c.y + c.w);
    }
    if c.z != 0 && c.w != 0 && shows(card, c.x + c.z, c.y + c.w) && (!dither || solid(card, c.x + c.z, c.y + c.w)) {
        return vec2<i32>(c.x + c.z, c.y + c.w);
    }
    return OFF;
}

// On the card and its tile's ground, where that is known (reference.rs `Placed::sample`)
fn on_tile(card: Placed, s: i32, t: i32) -> bool {
    return inside(card, s, t) && ((card.column & UNDER) == 0u || shows(card, s, t) || under_shows(card, s, t));
}

// On a dithered overlay, the sprite pixel st on its tile, or the nearest beside it on its tile of pixel (x, y)'s
// checkerboard parity (reference.rs `Placed::snap`); z 1 when it moved
fn snap(card: Placed, x: i32, y: i32, st: vec2<i32>, ways: vec3<i32>) -> vec3<i32> {
    if parity(card, x, y, st.x, st.y) {
        return vec3<i32>(st, 0);
    }
    var a = vec2<i32>(st.x + ways.x, st.y);
    var b = vec2<i32>(st.x, st.y + ways.y);
    if ways.z == 0 {
        let c = a;
        a = b;
        b = c;
    }
    if on_tile(card, a.x, a.y) {
        return vec3<i32>(a, 1);
    }
    if on_tile(card, b.x, b.y) {
        return vec3<i32>(b, 1);
    }
    let a_away = 2 * st - a;
    let b_away = 2 * st - b;
    if on_tile(card, a_away.x, a_away.y) {
        return vec3<i32>(a_away, 1);
    }
    if on_tile(card, b_away.x, b_away.y) {
        return vec3<i32>(b_away, 1);
    }
    return vec3<i32>(st, 0);
}

// Off the ground, the sprite pixel st (`plain32`/`plain64`) snapped on a dithered overlay; on it, the cell c
// (`sample32`/`sample64`), snapped on its tile, else left to the margin
fn snapped(card: Placed, x: i32, y: i32, st: vec2<i32>, ways: vec3<i32>) -> vec2<i32> {
    if st.x < 0 || !on_tile(card, st.x, st.y) {
        return st;
    }
    return snap(card, x, y, st, ways).xy;
}

fn snapped_cell(card: Placed, x: i32, y: i32, c: vec4<i32>, ways: vec3<i32>) -> vec4<i32> {
    if c.x == -2 || !on_tile(card, c.x, c.y) {
        return c;
    }
    let r = snap(card, x, y, c.xy, ways);
    if r.z == 1 {
        return vec4<i32>(r.xy, 0, 0);
    }
    return c;
}

// A card's sprite pixel for pixel (x, y) at its (U, V, W): on the ground and off it, narrow and wide. Only dithered
// overlays take the ways and the snap.
fn ground32(card: Placed, x: i32, y: i32, u: i32, v: i32, w: i32) -> vec2<i32> {
    var c = sample32(card.size, u, v, w);
    var ways = vec3<i32>(1, 1, 1);
    if (card.column & DITHER) != 0u && c.x != -2 {
        ways = ways32(c.xy, u, v, w);
        c = snapped_cell(card, x, y, c, ways);
    }
    return pick(card, c, x, y, ways);
}

fn ground64(card: Placed, x: i32, y: i32, u: i64, v: i64, w: i64) -> vec2<i32> {
    var c = sample64(card.size, u, v, w);
    var ways = vec3<i32>(1, 1, 1);
    if (card.column & DITHER) != 0u && c.x != -2 {
        ways = ways64(c.xy, u, v, w);
        c = snapped_cell(card, x, y, c, ways);
    }
    return pick(card, c, x, y, ways);
}

fn plain32_at(card: Placed, fold: vec3<i32>, x: i32, y: i32, u: i32, v: i32, w: i32) -> vec2<i32> {
    let st = plain32(card.size, fold, u, v, w);
    if (card.column & DITHER) == 0u || st.x < 0 {
        return st;
    }
    return snapped(card, x, y, st, ways32(st, u, v, w));
}

fn plain64_at(card: Placed, x: i32, y: i32, u: i64, v: i64, w: i64) -> vec2<i32> {
    let st = plain64(card.size, card.fold, u, v, w);
    if (card.column & DITHER) == 0u || st.x < 0 {
        return st;
    }
    return snapped(card, x, y, st, ways64(st, u, v, w));
}

// One pixel: the column being drawn (its last index, the column + 1, how far behind) and what the columns before
// came to
struct Pixel {
    column: u32,
    column_index: u32,
    column_push: i32,
    park_index: u32,
    park_push: i32,
    veil_push: i32, // the nearest blended card's (reference.rs VEIL_MARGIN), its map and column
    veil_map: u32,
    veil_column: u32,
}

// A visible sprite pixel, either its own or only filling in (reference.rs `Band::draw`)
fn paint(p: ptr<function, Pixel>, card: Placed, s: i32, t: i32, colour: u32, fills: bool) {
    var index = colour;
    let push = card.push + card.push_x * s + card.push_y * t;
    let card_column = card.column & COLUMN_MASK;

    if (card.column & BLENDED) != 0u {
        var map = 0u;
        if (card.column & BLEND_SOURCE) != 0u {
            map = (index - 1u) * 256u;
        }
        if map + 256u > card.remap_size {
            return;
        }
        if ((*p).column & COLUMN_MASK) != card_column {
            if (*p).column != 0u && (*p).column_push <= (*p).park_push {
                (*p).park_index = (*p).column_index;
                (*p).park_push = (*p).column_push;
            }
            if push > (*p).park_push {
                return;
            }
            (*p).column = card_column;
            (*p).column_index = (*p).park_index;
            if (*p).park_index == 0u {
                (*p).column_index = params.backing; // what the frame's column is cleared to
            }
            (*p).column_push = (*p).park_push;
        } else if (*p).park_index != 0u && push + VEIL_MARGIN < (*p).park_push {
            let parked = remap_index(card.remap + map + (*p).park_index);
            if parked != 0u {
                (*p).park_index = parked;
            }
        }
        let remapped = remap_index(card.remap + map + (*p).column_index);
        if remapped != 0u {
            (*p).column_index = remapped;
        }
        if push < (*p).veil_push {
            (*p).veil_push = push;
            (*p).veil_map = card.remap + map;
            (*p).veil_column = card_column;
        }
        return;
    }

    if push > (*p).veil_push + VEIL_MARGIN && ((*p).veil_column != card_column || (card.column & SURFACE) != 0u) {
        let veiled = remap_index((*p).veil_map + index);
        if veiled != 0u {
            index = veiled;
        }
    }
    if ((*p).column & COLUMN_MASK) != card_column {
        if (*p).column != 0u && (*p).column_push <= (*p).park_push {
            (*p).park_index = (*p).column_index;
            (*p).park_push = (*p).column_push;
        }
    }
    (*p).column = card_column | select(0u, FILLED, fills);
    (*p).column_index = index;
    (*p).column_push = select(push, params.max_push, fills);
}

// Draw the sprite moved whole pixels. Only a gap past a surface's outline can need the homography;
// never tint twice or fill over a neighbour's own pixel in this column.
fn draw_snapped(p: ptr<function, Pixel>, card: Placed, x: i32, y: i32) -> bool {
    if x < card.left || x >= card.right {
        return false;
    }
    let s = x - card.snap_x;
    let t = y - card.snap_y;
    let can_fill = (card.column & (SURFACE | BLENDED)) == SURFACE && (*p).column != (card.column & COLUMN_MASK);
    if inside(card, s, t) {
        let index = atlas_index(card.atlas_origin + u32(t) * ATLAS_SIZE + u32(s));
        if index != 0u {
            paint(p, card, s, t, index, false);
            return false;
        }
        if can_fill && (card.column & UNDER) != 0u && under_shows(card, s, t) {
            return false;
        }
    }
    return can_fill;
}

// A sprite pixel as placed, or OFF
fn visit(p: ptr<function, Pixel>, card: Placed, x: i32, st: vec2<i32>, fills: bool) {
    if x < card.left || x >= card.right || st.x < 0 {
        return;
    }
    let index = atlas_index(card.atlas_origin + u32(st.y) * ATLAS_SIZE + u32(st.x));
    if index != 0u {
        paint(p, card, st.x, st.y, index, fills);
    }
}

fn resolve(p: Pixel) -> u32 {
    var park_index = p.park_index;
    if p.column != 0u && p.column_push <= p.park_push {
        park_index = p.column_index;
    }
    if park_index == 0u {
        return params.backing;
    }
    return park_index;
}

@compute @workgroup_size(4, 16)
fn draw(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
    if id.x >= params.pitch_words || id.y >= params.height {
        return;
    }
    let x = i32(id.x * 4u);
    let y = i32(id.y);

    let start = Pixel(0u, 0u, 0, 0u, params.max_push, params.max_push, 0u, 0u);
    var p0 = start;
    var p1 = start;
    var p2 = start;
    var p3 = start;

    let tile = group.y * params.tiles_x + group.x;
    let end = tile_starts[tile + 1u];
    for (var n = tile_starts[tile]; n < end; n++) {
        let card = placed[tile_cards[n]];
        if y < card.top || y >= card.bottom || x + 3 < card.left || x >= card.right {
            continue;
        }
        let fills = (card.column & SNAP) != 0u;
        var need = vec4<bool>(true);
        if fills {
            need.x = draw_snapped(&p0, card, x, y);
            need.y = draw_snapped(&p1, card, x + 1, y);
            need.z = draw_snapped(&p2, card, x + 2, y);
            need.w = draw_snapped(&p3, card, x + 3, y);
            if !any(need) {
                continue;
            }
        }
        // Half pixels from the box's top-left
        let px = 2 * (x - card.left) + 1;
        let py = 2 * (y - card.top) + 1;
        let m = card.to_sprite;
        var st0: vec2<i32>;
        var st1: vec2<i32>;
        var st2: vec2<i32>;
        var st3: vec2<i32>;
        let ground = (card.column & GROUND) != 0u;
        if (card.column & NARROW) != 0u {
            let u = i32(m[0]) * px + i32(m[1]) * py + i32(m[2]);
            let v = i32(m[3]) * px + i32(m[4]) * py + i32(m[5]);
            let w = i32(m[6]) * px + i32(m[7]) * py + i32(m[8]);
            let du = 2 * i32(m[0]);
            let dv = 2 * i32(m[3]);
            let dw = 2 * i32(m[6]);
            if ground {
                st0 = ground32(card, x, y, u, v, w);
                st1 = ground32(card, x + 1, y, u + du, v + dv, w + dw);
                st2 = ground32(card, x + 2, y, u + 2 * du, v + 2 * dv, w + 2 * dw);
                st3 = ground32(card, x + 3, y, u + 3 * du, v + 3 * dv, w + 3 * dw);
            } else {
                let fold = vec3<i32>(i32(card.fold[0]), i32(card.fold[1]), i32(card.fold[2]));
                st0 = plain32_at(card, fold, x, y, u, v, w);
                st1 = plain32_at(card, fold, x + 1, y, u + du, v + dv, w + dw);
                st2 = plain32_at(card, fold, x + 2, y, u + 2 * du, v + 2 * dv, w + 2 * dw);
                st3 = plain32_at(card, fold, x + 3, y, u + 3 * du, v + 3 * dv, w + 3 * dw);
            }
        } else {
            let u = m[0] * i64(px) + m[1] * i64(py) + m[2];
            let v = m[3] * i64(px) + m[4] * i64(py) + m[5];
            let w = m[6] * i64(px) + m[7] * i64(py) + m[8];
            let du = m[0] + m[0];
            let dv = m[3] + m[3];
            let dw = m[6] + m[6];
            let u1 = u + du;
            let v1 = v + dv;
            let w1 = w + dw;
            let u2 = u1 + du;
            let v2 = v1 + dv;
            let w2 = w1 + dw;
            let u3 = u2 + du;
            let v3 = v2 + dv;
            let w3 = w2 + dw;
            if ground {
                st0 = ground64(card, x, y, u, v, w);
                st1 = ground64(card, x + 1, y, u1, v1, w1);
                st2 = ground64(card, x + 2, y, u2, v2, w2);
                st3 = ground64(card, x + 3, y, u3, v3, w3);
            } else {
                st0 = plain64_at(card, x, y, u, v, w);
                st1 = plain64_at(card, x + 1, y, u1, v1, w1);
                st2 = plain64_at(card, x + 2, y, u2, v2, w2);
                st3 = plain64_at(card, x + 3, y, u3, v3, w3);
            }
        }
        if need.x { visit(&p0, card, x, st0, fills); }
        if need.y { visit(&p1, card, x + 1, st1, fills); }
        if need.z { visit(&p2, card, x + 2, st2, fills); }
        if need.w { visit(&p3, card, x + 3, st3, fills); }
    }

    frame[id.y * params.pitch_words + id.x] =
        resolve(p0) | resolve(p1) << 8u | resolve(p2) << 16u | resolve(p3) << 24u;
}
