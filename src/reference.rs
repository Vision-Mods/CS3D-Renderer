//! The reference renderer: draws a scene in 3D on the CPU, as palette indices. A port of OpenLoco's `ParkRenderer`
//! (MIT) to the atlas form, and the output the GPU renderer must match.
//!
//! The game's window is a screen `SCREEN_WIDTH` across with the eye resting `SCREEN_DISTANCE` square in front of it.
//! Each card is sunk behind the screen's surface as far as it is from the game's camera, scaled down, along the rays
//! from where the eye rests, so from there it lines up with the 2D frame; the viewport is a window onto the cards, so
//! nothing shows outside it. Within a paint column the cards are drawn in the game's order, so what covers what is
//! exactly as in 2D; between columns, which only overlap seen from aside, the nearer wins.
//!
//! Placing cards follows the C++ (f64). Per pixel it is whole numbers (`Placed::sample`): a fixed-point homography
//! and depth, so the GPU (`gpu/scene.wgsl`) comes to the same pixels, and at rest sampling is exactly the 2D frame's.
//! The C++'s floating point, which M4 matched, strayed from 2D on sprite pixels' edges.

use crate::atlas::ATLAS_SIZE;
use crate::camera::Eye;
use crate::geometry::{
    BLEND_SOURCE as CARD_BLEND_SOURCE, BLENDED as CARD_BLENDED, COLUMN_SHIFT as CARD_COLUMN_SHIFT, Card,
    GROUND as CARD_GROUND, OVERLAY as CARD_OVERLAY, SURFACE as CARD_SURFACE,
};
use std::thread;

/// What to draw: the cards, their sprites (the atlas, `ATLAS_SIZE` rows of `ATLAS_SIZE` indices, or empty) and the
/// rows of it drawn into since the last scene (which a renderer keeping a copy needs), the blended cards' maps, the
/// view units a pixel of the viewport spans (its zoom: a power of two, under 1 zoomed in), and the view units a sprite
/// pixel spans (1, or the zoom's for sprites drawn zoomed out)
pub struct Scene<'a> {
    pub atlas: &'a [u8],
    pub atlas_changed: std::ops::Range<u32>,
    pub cards: &'a [Card],
    pub remaps: &'a [u8],
    pub view_per_pixel: f64,
    pub sprite_scale: u32,
}

/// Where to draw: the viewport within the game's frame, which the screen spans, and the index where no card is
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Target {
    pub viewport_x: i32,
    pub viewport_y: i32,
    pub width: u32,
    pub height: u32,
    pub frame_width: u32,
    pub frame_height: u32,
    pub backing: u8,
}

/// In metres: the window, and where the eye rests in front of it
pub(crate) const SCREEN_WIDTH: f64 = 2.0;
pub(crate) const SCREEN_DISTANCE: f64 = 2.5;
/// How much of the world's real depth (at the screen's scale) it gets, and the most it sinks or comes forward
pub(crate) const DEPTH_STRENGTH: f64 = 0.2;
pub(crate) const MAX_PUSH: f32 = 0.6;

/// A card's depth across it, as metres (`depth × metres per unit`), within what sinks or comes forward `MAX_PUSH`
/// at most (`sink`). It is the card's order in depth, so cards are compared by it.
pub(crate) fn linear_push(depth: f64, metres_per_unit: f64) -> f64 {
    let most = f64::from(MAX_PUSH);
    let (near, far) = (
        -SCREEN_DISTANCE * most / (SCREEN_DISTANCE - most),
        SCREEN_DISTANCE * most / (SCREEN_DISTANCE + most),
    );
    (-depth * metres_per_unit).clamp(near, far)
}

/// How far behind the screen's surface (metres) a point with a linear push (`linear_push`) sinks along the ray from
/// where the eye rests. One over the sinking's scale ((D + push) / D) is then linear across a card, so a card is a
/// plane in the window's space, which the eye sees through one projective map from anywhere: cards cut from one
/// image (its paint columns, the rows that show) and the ground's tiles meet exactly. (Pushing by the linear value
/// itself bent them, and each card's map through its own corners left seams where they met.) About the linear push
/// near the surface; at most `MAX_PUSH` either way.
pub(crate) fn sink(linear: f64) -> f64 {
    SCREEN_DISTANCE * linear / (SCREEN_DISTANCE - linear)
}

#[derive(Clone, Copy)]
struct Point {
    x: f64,
    y: f64,
}

/// The homography that takes the unit square's corners (0,0), (1,0), (1,1), (0,1) to a quad's, inverted: pixel to
/// unit square. None for a quad seen edge-on.
fn quad_to_square(quad: &[Point; 4]) -> Option<[f64; 9]> {
    let sx = quad[0].x - quad[1].x + quad[2].x - quad[3].x;
    let sy = quad[0].y - quad[1].y + quad[2].y - quad[3].y;
    let (dx1, dx2) = (quad[1].x - quad[2].x, quad[3].x - quad[2].x);
    let (dy1, dy2) = (quad[1].y - quad[2].y, quad[3].y - quad[2].y);
    let den = dx1 * dy2 - dx2 * dy1;
    if den.abs() < 1e-9 {
        return None;
    }
    let g = (sx * dy2 - dx2 * sy) / den;
    let h = (dx1 * sy - sx * dy1) / den;
    let (a, b) = (
        quad[1].x - quad[0].x + g * quad[1].x,
        quad[3].x - quad[0].x + h * quad[3].x,
    );
    let (d, e) = (
        quad[1].y - quad[0].y + g * quad[1].y,
        quad[3].y - quad[0].y + h * quad[3].y,
    );
    let (c, f) = (quad[0].x, quad[0].y);
    // The adjugate of [a b c; d e f; g h 1]: its inverse up to scale, which the divide cancels
    let m = [
        e - f * h,
        c * h - b,
        b * f - c * e,
        f * g - d,
        a - c * g,
        c * d - a * f,
        d * h - e * g,
        b * g - a * h,
        a * e - b * d,
    ];
    ((a * m[0] + b * m[3] + c * m[6]).abs() > 1e-12).then_some(m)
}

/// Pixels are sampled at their centres, which are whole in half pixels: X = 2x + 1, Y = 2y + 1
pub(crate) const HALF_PIXEL_BITS: u32 = 1;
/// A card's homography is scaled by a power of two so that its denominator is about 2^31 over the card: exact for the
/// whole numbers the map has at rest, and a few billionths of a sprite pixel elsewhere
const HOMOGRAPHY_BITS: i32 = 31;
/// On a sloped ground tile, where a pixel's centre falls on a sprite pixel that shows nothing (or just off the card)
/// within 1/2^EDGE_SHIFT of one that shows, that one. Neighbouring tiles on different planes meet along their edges, but
/// their sprites' edges are steps of whole pixels off those lines, where the planes part a little as the eye moves:
/// without the margin a pixel centre falling in between was on neither tile, a seam. Level tiles meet each other
/// exactly, and where they meet a slope its margin covers the gap. At rest pixel centres are half a sprite pixel inside
/// theirs, so the margin changes nothing there; zoomed in, a sprite pixel spans several pixels, whose centres come
/// nearer its edges, so the margin narrows with it (`edge_shift`).
pub(crate) const EDGE_SHIFT: u32 = 2;

/// The margin as a shift (of W): a quarter of a pixel, in sprite pixels, for a view's pixel size and its sprites'
/// scale. (Where a pixel spans several sprite pixels its centre at rest lies on their edges, exactly: a remainder of
/// 0, which is no nearer the one before.)
pub(crate) fn edge_shift(view_per_pixel: f64, sprite_scale: u32) -> u32 {
    EDGE_SHIFT + (-(view_per_pixel / f64::from(sprite_scale.max(1))).log2().round()).max(0.0) as u32
}
/// A narrow card's every per-pixel number is under this, so the GPU works it in 32 bits (`Placed::narrow`)
const NARROW_LIMIT: f64 = (1u64 << 30) as f64;
/// The most a narrow card's coarser homography may stray, in sprite pixels: far under anything seen
const NARROW_ERROR: f64 = 1.0 / 64.0;
/// Pushes are fixed point, 2^24 to the metre
const PUSH_ONE: f64 = (1 << 24) as f64;
pub(crate) const MAX_PUSH_FIXED: i32 = (MAX_PUSH as f64 * PUSH_ONE + 0.5) as i32;
/// A blended card (water) tints what its column drew before it, as in 2D. Seen from aside, what shows through it may
/// be drawn after it: another column's (which only overlap seen from aside), or the ground of a tile later in its own
/// column, shifted under it. So it leaves a veil on the pixel: its map, at its own push, which tints what is drawn later
/// behind it, more than this behind (fixed point: well past rounding where land meets the water, far under the
/// shallowest water). Within its column only the ground (`geometry::SURFACE`): what else the game draws after the water
/// over it at rest (a bridge's pier) shows untinted, as in 2D. `gpu/scene.wgsl` has the same.
pub(crate) const VEIL_MARGIN: i32 = 256;

/// A card on the screen: from a pixel to its sprite, and the rows and columns of the view it covers. Per pixel it is
/// whole numbers only (`sample`), so the GPU (`gpu/scene.wgsl`) comes to exactly the same.
#[derive(Clone, Copy, Default)]
pub(crate) struct Placed {
    /// Half pixels from the box's top-left (X, Y, 1) to (U, V, W): the sprite pixel is (U / W, V / W), W > 0 on the
    /// card
    pub to_sprite: [i64; 9],
    pub push: i32,   // fixed point (PUSH_ONE): the linear push (`linear_push`) at the sprite's top-left
    pub push_x: i32, // and per sprite pixel across and down
    pub push_y: i32,
    /// The half of a folded ground tile it keeps (`Card::fold`), in sprite pixels: fold[0] s + fold[1] t + fold[2] >= 0
    pub fold: [i64; 3],
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
    pub card: usize,
    /// Every coefficient, U, V, W over the box and the fold's sum fit 32 bits (under 2^30, as a quotient's correction
    /// needs): what GPUs without native 64-bit integers want. The CPU's 64-bit sums come to the same.
    pub narrow: bool,
    /// The margin (`edge_shift`) on ground tiles, 0 for none (elsewhere)
    pub edge_shift: u32,
    /// An overlay on a sloped tile: its tile's ground sprite (`Card::under`), as an index into the atlas, its
    /// width | height << 16 (0 for none) and the ground's sprite pixel at the overlay's (0, 0)
    pub under_origin: u32,
    pub under_size: u32,
    pub under_offset: [i32; 2],
    /// An overlay seen a sprite pixel to a pixel (`snap`): 2 | the parity of its pixels at rest; 0 for none
    pub dither: u32,
    /// Whole-pixel origin for overlay and underlying texture reads only. Coverage and depth stay projected:
    /// moving the ground itself can expose seams or cover roads in neighbouring columns.
    pub snap: Option<[i32; 2]>,
}

impl Placed {
    /// Whether it shows on the view at all
    pub fn shows(&self) -> bool {
        self.left < self.right
    }

    /// Whether an overlay's tile's ground shows anything at the overlay's sprite pixel (s, t): on its tile
    pub fn under_shows(&self, atlas: &[u8], s: i64, t: i64) -> bool {
        let (s, t) = (s + i64::from(self.under_offset[0]), t + i64::from(self.under_offset[1]));
        let (width, height) = (i64::from(self.under_size & 0xFFFF), i64::from(self.under_size >> 16));
        (0..width).contains(&s)
            && (0..height).contains(&t)
            && atlas[self.under_origin as usize + (t * i64::from(ATLAS_SIZE) + s) as usize] != 0
    }

    /// The sprite pixel at the centre of view pixel (x, y) and how far behind the surface it is, if on the sprite. On
    /// the ground, where it shows nothing there (`shows` says which of the sprite's pixels show anything), one beside
    /// it within the margin (`EDGE_SHIFT`) that does; but on an overlay not where its tile's ground shows (`under`
    /// says where, `under_shows`), which is a hole in it.
    pub fn sample(
        &self,
        card: &Card,
        x: i32,
        y: i32,
        shows: impl Fn(u32, u32) -> bool,
        under: impl Fn(i64, i64) -> bool,
    ) -> Option<(u32, u32, i32)> {
        let m = &self.to_sprite;
        let (px, py) = (i64::from(2 * (x - self.left) + 1), i64::from(2 * (y - self.top) + 1));
        let at = |r: usize| {
            m[r].wrapping_mul(px)
                .wrapping_add(m[r + 1].wrapping_mul(py))
                .wrapping_add(m[r + 2])
        };
        let (u, v, w) = (at(0), at(3), at(6));
        let inside = |s: i64, t: i64| {
            (0..i64::from(card.width)).contains(&s)
                && (0..i64::from(card.height)).contains(&t)
                && self.fold[0] * s + self.fold[1] * t + self.fold[2] >= 0
        };
        // On the card and its tile's ground, where that is known
        let on_tile =
            |s: i64, t: i64| inside(s, t) && (self.under_size == 0 || shows(s as u32, t as u32) || under(s, t));
        if self.edge_shift == 0 {
            if w <= 0 {
                return None;
            }
            // Off the ground: just the sprite pixel there
            if u < 0 || v < 0 {
                return None;
            }
            let (s, t) = (u / w, v / w);
            if !inside(s, t) {
                return None;
            }
            let (s, t, _) = match self.dither != 0 && on_tile(s, t) {
                true => self.snap(x, y, s, t, u, v, w, on_tile),
                false => (s, t, false),
            };
            return Some(self.at(s as i32, t as i32));
        }
        let margin = w >> self.edge_shift;
        if w <= 0 || u < -margin || v < -margin {
            return None;
        }
        // The sprite pixel along an axis, and the way to the one beside it when within the margin of it
        let cell = |a: i64| {
            if a < 0 {
                return (-1, 1);
            }
            let (q, r) = (a / w, a % w);
            let nudge = if 0 < r && r < margin {
                -1
            } else if r >= w - margin {
                1
            } else {
                0
            };
            (q, nudge)
        };
        let ((s, ds), (t, dt)) = (cell(u), cell(v));
        let on = |s: i64, t: i64| inside(s, t) && shows(s as u32, t as u32);
        // On its tile, snapped; past it, the margin
        let (s, t, ds, dt) = match self.dither != 0 && on_tile(s, t) {
            true => match self.snap(x, y, s, t, u, v, w, on_tile) {
                (s, t, true) => (s, t, 0, 0),
                _ => (s, t, ds, dt),
            },
            false => (s, t, ds, dt),
        };
        if on(s, t) {
            return Some(self.at(s as i32, t as i32));
        }
        if self.under_size != 0 && inside(s, t) && under(s, t) {
            // A transparent projected texel can still have a visible texture sample.
            return self.snap.map(|_| self.at(s as i32, t as i32));
        }
        // On a dithered overlay, those on the pixel's parity (`snap`): across and along where the sprite pixel there is
        // on it, else beside, the margin's way then towards the nearer edge; their holes are holes. Where one card's
        // margin meets another's own pixels (where tiles and columns meet) each holds the checkerboard. Else only where
        // the overlay is solid, where parity shows nothing (as full snow at a tile's corners).
        let solid = |s: i64, t: i64| {
            [(1, 0), (-1, 0), (0, 1), (0, -1)]
                .iter()
                .any(|&(a, b)| on(s + a, t + b))
        };
        if self.dither != 0 {
            if ds == 0 && dt == 0 {
                return None;
            }
            // At a paint cut or tile edge, the ground's margin can cover this pixel
            // even when the local overlay texel is clear. If the locked texture is
            // on the tile, use the ground's coverage and let that texture decide opacity.
            if let Some([left, top]) = self.snap
                && under(i64::from(x - left), i64::from(y - top))
                && let Some((a, b)) = [(s + ds, t), (s, t + dt), (s + ds, t + dt)]
                    .into_iter()
                    .find(|&(a, b)| inside(a, b) && under(a, b))
            {
                return Some(self.at(a as i32, b as i32));
            }
            let toward = |a: i64, q: i64| if a >= 0 && 2 * (a - q * w) < w { -1 } else { 1 };
            let ms = if ds != 0 { ds } else { toward(u, s) };
            let mt = if dt != 0 { dt } else { toward(v, t) };
            let moves: &[(i64, i64)] = match (self.parity(x, y, s, t), ds != 0) {
                (true, _) => &[(ms, mt)],
                (false, true) => &[(ms, 0), (0, mt)],
                (false, false) => &[(0, mt), (ms, 0)],
            };
            for (s, t) in moves.iter().map(|(ms, mt)| (s + ms, t + mt)) {
                if on(s, t) {
                    return Some(self.at(s as i32, t as i32));
                }
                if on_tile(s, t) {
                    return None;
                }
            }
        }
        let (s, t) = [
            (ds != 0, (s + ds, t)),
            (dt != 0, (s, t + dt)),
            (ds != 0 && dt != 0, (s + ds, t + dt)),
        ]
        .into_iter()
        .filter(|&(near, _)| near)
        .map(|(_, at)| at)
        .find(|&(s, t)| on(s, t) && (self.dither == 0 || solid(s, t)))?;
        Some(self.at(s as i32, t as i32))
    }

    /// On a dithered overlay seen a sprite pixel to a pixel (`dither`), the sprite pixel (s, t) on its tile at
    /// (u, v) / w, or the nearest beside it on its tile (`on_tile`) whose checkerboard parity is the pixel's, as at rest, and whether
    /// it moved. The games dither their overlays (snow, edge blends) in single pixels; leaning, pixel centres fall a
    /// little apart across a card, so the sprite pixels sampled shift by one here and there and the dithering
    /// shimmered. Kept to the pixels' own checkerboard it holds still, as it shows at rest.
    #[allow(clippy::too_many_arguments)]
    fn snap(
        &self,
        x: i32,
        y: i32,
        s: i64,
        t: i64,
        u: i64,
        v: i64,
        w: i64,
        on_tile: impl Fn(i64, i64) -> bool,
    ) -> (i64, i64, bool) {
        if self.dither == 0 || self.parity(x, y, s, t) {
            return (s, t, false);
        }
        // Towards the nearer edge along each axis, the nearer first; then away, where the tile or the card (cut at its
        // paint column) ends that way
        let way = |a: i64, q: i64| {
            let r = a - q * w;
            let near = 2 * r < w;
            (if a >= 0 && near { -1 } else { 1 }, if near { r } else { w - r })
        };
        let ((ms, cost_s), (mt, cost_t)) = (way(u, s), way(v, t));
        let moves = match cost_s <= cost_t {
            true => [(s + ms, t), (s, t + mt), (s - ms, t), (s, t - mt)],
            false => [(s, t + mt), (s + ms, t), (s, t - mt), (s - ms, t)],
        };
        match moves.into_iter().find(|&(s, t)| on_tile(s, t)) {
            Some((s, t)) => (s, t, true),
            None => (s, t, false),
        }
    }

    /// Whether sprite pixel (s, t) of a dithered overlay is on pixel (x, y)'s checkerboard parity, as at rest
    fn parity(&self, x: i32, y: i32, s: i64, t: i64) -> bool {
        (s + t + i64::from(x) + i64::from(y) + i64::from(self.dither)) & 1 == 0
    }

    // A sprite pixel with how far behind the surface it is
    fn at(&self, s: i32, t: i32) -> (u32, u32, i32) {
        let push = self
            .push
            .wrapping_add(self.push_x.wrapping_mul(s))
            .wrapping_add(self.push_y.wrapping_mul(t));
        (s as u32, t as u32, push)
    }
}

/// Places the scene's cards on the view, seen from the eye, each at its index: those that don't show are empty
/// (`Placed::shows`)
pub(crate) fn place(scene: &Scene, view: &Target, eye: Eye, placed: &mut Vec<Placed>) {
    place_with(scene, view, eye, placed, true, None);
}

/// Bands of rows: how many, and the rows each
#[derive(Clone, Copy)]
struct Bands {
    count: usize,
    rows: i32,
}

/// Lists of placed cards (their indices) by band (`Bands`), in runs in the scene's order, a list a band in each
type Binned = Vec<Vec<Vec<u32>>>;

/// `place`, without narrow cards where not `narrow` (tests: the finest map, to measure the narrow's against)
/// With `bands`, also each band's cards: a band only looks at the cards on its rows, which zoomed out are a small
/// share of hundreds of thousands (binned as they are placed, as reading them again took as long)
fn place_with(
    scene: &Scene,
    view: &Target,
    eye: Eye,
    placed: &mut Vec<Placed>,
    narrow: bool,
    bands: Option<Bands>,
) -> Binned {
    let allow_narrow = narrow;
    let (width, height) = (view.width as i32, view.height as i32);
    // The view's pixels from the frame's middle, and the eye's, in pixels (y down)
    let view_per_pixel = scene.view_per_pixel;
    let pixels_per_metre = f64::from(view.frame_width) / SCREEN_WIDTH;
    let middle = Point {
        x: f64::from(view.frame_width) / 2.0 - f64::from(view.viewport_x),
        y: f64::from(view.frame_height) / 2.0 - f64::from(view.viewport_y),
    };
    let eye_at = Point {
        x: f64::from(eye.x) * pixels_per_metre,
        y: f64::from(-eye.y) * pixels_per_metre,
    };
    let eye_distance = SCREEN_DISTANCE + f64::from(eye.z);
    // A unit of depth is sqrt(2) view units
    let metres_per_unit = DEPTH_STRENGTH * 2f64.sqrt() / view_per_pixel / pixels_per_metre;

    // A point of the view sunk push metres behind the surface, along the ray from where the eye rests: where the
    // ray from the eye meets the surface
    // (Sinking and coming back towards the eye in one ratio, whose two sides are the same products when the eye
    // rests: exactly 1, so at rest the cards land exactly on the 2D frame's pixels.)
    let project = |view_x: f64, view_y: f64, push: f64| {
        let (qx, qy) = (view_x / view_per_pixel - middle.x, view_y / view_per_pixel - middle.y);
        let scale = ((SCREEN_DISTANCE + push) * eye_distance) / (SCREEN_DISTANCE * (eye_distance + push));
        let towards = eye_distance / (eye_distance + push);
        Point {
            x: qx * scale + eye_at.x * (1.0 - towards) + middle.x,
            y: qy * scale + eye_at.y * (1.0 - towards) + middle.y,
        }
    };

    let sprite_scale = i64::from(scene.sprite_scale.max(1));
    let ground_edge_shift = edge_shift(view_per_pixel, scene.sprite_scale);
    let scale = sprite_scale as f64;
    let place_card = |index: usize, card: &Card| -> Option<Placed> {
        // Its sprite's size, and the view it spans
        let (w, h) = (f64::from(card.width), f64::from(card.height));
        const CORNERS: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let mut quad = [Point { x: 0.0, y: 0.0 }; 4];
        let mut push = [0f64; 4];
        for c in 0..4 {
            let x = f64::from(card.view_x) + CORNERS[c][0] * w * scale;
            let y = f64::from(card.view_y) + CORNERS[c][1] * h * scale;
            let depth = f64::from(card.depth) + f64::from(card.depth_step_x) * x + f64::from(card.depth_step_y) * y;
            push[c] = linear_push(depth, metres_per_unit);
            quad[c] = project(x, y, sink(push[c]));
        }
        // Use the same texture displacement for the ground seen through an overlay's
        // holes. Otherwise the hole stays put but the colour in it flickers. A folded
        // tile may have a second ground card before its first overlay.
        let mut under = card.under;
        let mut under_offset = [under.view_x, under.view_y].map(|d| -(i64::from(d) / sprite_scale) as i32);
        let lateral = view_per_pixel == scale && eye.z == 0.0;
        if lateral
            && card.flags & (CARD_SURFACE | CARD_OVERLAY | CARD_BLENDED) == CARD_SURFACE
            && let Some(overlay) = scene.cards[index + 1..].iter().take(2).find(|next| {
                next.flags & (CARD_OVERLAY | CARD_BLENDED) == CARD_OVERLAY
                    && next.flags >> CARD_COLUMN_SHIFT == card.flags >> CARD_COLUMN_SHIFT
                    && next.anchor == card.anchor
                    && next.under.width != 0
                    && next.under.atlas_x.checked_add(card.padding[0]) == Some(card.atlas_x)
                    && next.under.atlas_y.checked_add(card.padding[2]) == Some(card.atlas_y)
            })
        {
            under = overlay.under;
            under_offset = [i32::from(card.padding[0]), i32::from(card.padding[2])];
        }
        // Stabilize the texture during lateral lean at 1:1 when we have a ground mask.
        let snap = (lateral && card.flags & CARD_BLENDED == 0 && under.width != 0).then(|| {
            let moved = |x: f64, y: f64| {
                let depth = f64::from(card.depth) + f64::from(card.depth_step_x) * x + f64::from(card.depth_step_y) * y;
                let p = project(x, y, sink(linear_push(depth, metres_per_unit)));
                (p.x - x / view_per_pixel, p.y - y / view_per_pixel)
            };
            // The same tile centre for every column and overlay.
            let (dx, dy) = moved(f64::from(card.anchor[0]), f64::from(card.anchor[1]));
            // At rest pixel x shows sprite pixel x - n, n = ceil(view_x / view_per_pixel - 1/2)
            let n = |at: f32, by: f64| (f64::from(at) / view_per_pixel - 0.5).ceil() as i32 + by.round() as i32;
            // Round on the checkerboard lattice, not separately on x and y: neighbouring tiles and
            // the projected samples filling a gap must agree on the dither phase.
            let a = ((dx + dy) * 0.5).round();
            let b = ((dx - dy) * 0.5).round();
            [n(card.view_x, a + b), n(card.view_y, a - b)]
        });

        let min_x = quad.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let max_x = quad.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max);
        let min_y = quad.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let max_y = quad.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
        let left = (min_x.floor() as i32).max(0);
        let right = (max_x.ceil() as i32).min(width);
        let top = (min_y.floor() as i32).max(0);
        let bottom = (max_y.ceil() as i32).min(height);
        if left >= right || top >= bottom {
            return None;
        }
        let m = quad_to_square(&quad)?;
        let (to_sprite, narrow) = fixed_homography(&m, &quad, w, h, [left, top, right, bottom], allow_narrow)?;
        let fixed = |metres: f64| (metres * PUSH_ONE).round() as i32;
        // A sprite pixel's centre is (2s + 1) scale half view units from the card's top-left
        let [a, b, c] = card.fold.map(i64::from);
        let fold = [2 * a * sprite_scale, 2 * b * sprite_scale, (a + b) * sprite_scale + c];
        // The fold's sum within 32 bits over the sprite
        let fold_largest =
            fold[0].unsigned_abs() as f64 * w + fold[1].unsigned_abs() as f64 * h + fold[2].unsigned_abs() as f64;
        let narrow = narrow && fold_largest < NARROW_LIMIT;
        Some(Placed {
            to_sprite,
            push: fixed(push[0]),
            push_x: fixed((push[1] - push[0]) / w),
            push_y: fixed((push[3] - push[0]) / h),
            fold,
            left,
            top,
            right,
            bottom,
            card: index,
            narrow,
            edge_shift: if card.flags & CARD_GROUND != 0 {
                ground_edge_shift
            } else {
                0
            },
            under_origin: u32::from(under.atlas_y) * ATLAS_SIZE + u32::from(under.atlas_x),
            under_size: u32::from(under.width) | u32::from(under.height) << 16,
            // The overlay's sprite pixels on the ground's: both are the game's sprites at one zoom, whole pixels apart
            under_offset,
            // At rest pixel x samples sprite pixel x - n, n = ceil(view_x / view_per_pixel - 1/2)
            dither: if card.flags & CARD_OVERLAY != 0 && view_per_pixel == scale {
                let n = |at: f32| (f64::from(at) / view_per_pixel - 0.5).ceil() as i64;
                2 | ((n(card.view_x) + n(card.view_y)) & 1) as u32
            } else {
                0
            },
            snap,
        })
    };

    // In runs of cards across threads, each in its card's place: moving them together after was much of the time
    let count = scene.cards.len();
    placed.clear();
    placed.reserve(count);
    let binned = crate::parallel::runs_mut(&mut placed.spare_capacity_mut()[..count], PLACE_RUN, |first, run| {
        let mut lists = vec![Vec::new(); bands.map_or(0, |bands| bands.count)];
        for (index, slot) in run.iter_mut().enumerate() {
            let index = first + index;
            let p = place_card(index, &scene.cards[index]).unwrap_or_default();
            if let Some(Bands { rows, .. }) = bands
                && p.shows()
            {
                for list in &mut lists[(p.top / rows) as usize..=((p.bottom - 1) / rows) as usize] {
                    list.push(index as u32);
                }
            }
            slot.write(p);
        }
        lists
    });
    // Every place was written above
    unsafe { placed.set_len(count) };
    binned
}

/// The fewest cards a thread places
const PLACE_RUN: usize = 1024;

/// The pixel-to-unit-square map in whole numbers: from half pixels (from the box's top-left) to sprite pixels, scaled by
/// a power of two (exact) so W is positive and about 2^31 over the quad. None where a pixel of the box could overflow
/// i64. Where a coarser scale keeps every number under 2^30 and strays under `NARROW_ERROR`, that instead, and true.
fn fixed_homography(
    m: &[f64; 9],
    quad: &[Point; 4],
    w: f64,
    h: f64,
    rect: [i32; 4],
    allow_narrow: bool,
) -> Option<([i64; 9], bool)> {
    let centre = Point {
        x: quad.iter().map(|p| p.x).sum::<f64>() / 4.0,
        y: quad.iter().map(|p| p.y).sum::<f64>() / 4.0,
    };
    let w_centre = m[6] * centre.x + m[7] * centre.y + m[8];
    if !w_centre.is_finite() || w_centre == 0.0 {
        return None;
    }
    // 2^31 over the power of two at or above |W| (from its bits: a call to log2 and powi a card adds up)
    let bits = w_centre.abs().to_bits();
    let exponent = ((bits >> 52) as i32 - 1023) + i32::from(bits & ((1 << 52) - 1) != 0);
    let [left, top, right, bottom] = rect;
    let wide = fixed_at(m, HOMOGRAPHY_BITS - exponent, w_centre, w, h, right, bottom)?;
    let wide = from_box(wide, left, top);
    if !allow_narrow {
        return Some((wide, false));
    }

    // The box in half pixels from its top-left, and the largest any row comes to over it
    let (x_max, y_max) = (f64::from(2 * (right - left) + 1), f64::from(2 * (bottom - top) + 1));
    let largest = |f: &[i64; 9]| {
        (0..3)
            .map(|r| (f[3 * r].abs() as f64) * x_max + (f[3 * r + 1].abs() as f64) * y_max + f[3 * r + 2].abs() as f64)
            .fold(0.0, f64::max)
    };
    // Coarser by as many bits as bring the wide map's numbers under the limit (one more if rounding tips it over)
    let over = largest(&wide) / NARROW_LIMIT;
    let shift = if over < 1.0 { 0 } else { over.log2().floor() as i32 + 1 };
    for shift in [shift, shift + 1] {
        let Some(narrow) = fixed_at(m, HOMOGRAPHY_BITS - exponent - shift, w_centre, w, h, right, bottom) else {
            break;
        };
        let narrow = from_box(narrow, left, top);
        if largest(&narrow) >= NARROW_LIMIT {
            continue;
        }
        // Each coefficient is within a half of the exact; over the box U and W within e, so a sprite pixel within
        // e (1 + its size) / W, W its least (at a corner: it is linear)
        let corners = [(1.0, 1.0), (x_max, 1.0), (1.0, y_max), (x_max, y_max)];
        let w_least = corners
            .iter()
            .map(|(x, y)| narrow[6] as f64 * x + narrow[7] as f64 * y + narrow[8] as f64)
            .fold(f64::INFINITY, f64::min);
        let error = 0.5 * (x_max + y_max + 1.0) * (1.0 + w.max(h)) / w_least;
        if w_least > 0.0 && error <= NARROW_ERROR {
            return Some((narrow, true));
        }
        break;
    }
    Some((wide, false))
}

/// The map's rows to sprite pixels, its columns from half pixels of the view, scaled by 2^bits_over (W's sign taken
/// off). None where a pixel of the view's box could overflow i64.
fn fixed_at(m: &[f64; 9], bits_over: i32, w_centre: f64, w: f64, h: f64, right: i32, bottom: i32) -> Option<[i64; 9]> {
    let scale = power_of_two(bits_over)?.copysign(w_centre);
    // Rows to sprite pixels; columns from half pixels
    let row_scale = [w, h, 1.0];
    let half = 2f64.powi(-(HALF_PIXEL_BITS as i32));
    let mut fixed = [0i64; 9];
    let (x_max, y_max) = (f64::from(2 * right + 1), f64::from(2 * bottom + 1));
    for r in 0..3 {
        let row = [m[3 * r] * half, m[3 * r + 1] * half, m[3 * r + 2]].map(|c| (c * row_scale[r] * scale).round());
        // Every term and their sum well inside i64 (and not NaN)
        let largest = row[0].abs() * x_max + row[1].abs() * y_max + row[2].abs();
        if largest.is_nan() || largest >= 2f64.powi(62) {
            return None;
        }
        for c in 0..3 {
            fixed[3 * r + c] = row[c] as i64;
        }
    }
    Some(fixed)
}

/// A map from the view's half pixels as one from the box's: the same numbers at every pixel. Its constants are the
/// map's a half pixel off the box's top-left, so within the bound `fixed_at` checked.
fn from_box(mut f: [i64; 9], left: i32, top: i32) -> [i64; 9] {
    let (x, y) = (2 * i64::from(left), 2 * i64::from(top));
    for r in 0..3 {
        f[3 * r + 2] = f[3 * r + 2]
            .wrapping_add(f[3 * r].wrapping_mul(x))
            .wrapping_add(f[3 * r + 1].wrapping_mul(y));
    }
    f
}

/// 2^n as an f64, where it is a normal number
fn power_of_two(n: i32) -> Option<f64> {
    (-1022..=1023)
        .contains(&n)
        .then(|| f64::from_bits(((n + 1023) as u64) << 52))
}

/// Per pixel, together so a pixel is one load: the column being drawn (its last index, the column + 1, and how far
/// behind the surface) and what the columns before it came to (index 0 where only the backing is)
#[derive(Clone, Copy, Default)]
struct Pixel {
    // Twice the fixed-point push (bounded by MAX_PUSH_FIXED), plus one if this
    // column has anchored terrain here. Keep the full depth precision and 16-byte pixel.
    column_depth: i32,
    park_push: i32,
    veil_push: i32, // the nearest blended card's (`VEIL_MARGIN`); its map and column are in `Veil`
    column: u16,
    column_index: u8,
    park_index: u8,
}

const _: () = assert!(size_of::<Pixel>() == 16);

/// A pixel's veil (`VEIL_MARGIN`), apart from `Pixel` so that pixels stay 16 bytes: read only where one is
#[derive(Clone, Copy, Default)]
struct Veil {
    map: u32,
    column: u16,
}

#[derive(Default)]
pub struct ReferenceRenderer {
    pixels: Vec<Pixel>,
    veils: Vec<Veil>,
    placed: Vec<Placed>,
}

impl ReferenceRenderer {
    /// Draws the scene for the view, seen from the eye, into `out`: `view.height` rows of `view.width` indices,
    /// `pitch` apart. The view must be valid (`context::check_view`) and `out` at least `(height - 1) * pitch + width`
    /// long.
    pub fn draw(&mut self, scene: &Scene, view: &Target, eye: Eye, out: &mut [u8], pitch: usize) {
        let height = view.height as i32;
        let size = view.width as usize * view.height as usize;
        self.pixels.resize(size, Pixel::default());
        self.veils.resize(size, Veil::default());

        // In bands of rows, which share nothing
        let threads = thread::available_parallelism().map_or(1, |n| n.get());
        let bands = (threads as i32 * BANDS_PER_THREAD).clamp(1, height);
        let rows_per_band = ((height + bands - 1) / bands) as usize;
        let band_pixels = rows_per_band * view.width as usize;
        let binned = place_with(
            scene,
            view,
            eye,
            &mut self.placed,
            true,
            Some(Bands {
                count: bands as usize,
                rows: rows_per_band as i32,
            }),
        );
        let placed = &self.placed;
        let binned = &binned;
        let backing = view.backing;
        let width = view.width as usize;
        let mut out = out;
        let mut work = Vec::with_capacity(bands as usize);
        let veils = self.veils.chunks_mut(band_pixels);
        for ((band, pixels), veils) in self.pixels.chunks_mut(band_pixels).enumerate().zip(veils) {
            let top = band * rows_per_band;
            let rows = pixels.len() / width;
            let take = if top + rows >= view.height as usize {
                out.len()
            } else {
                rows * pitch
            };
            let (band_out, rest) = std::mem::take(&mut out).split_at_mut(take);
            out = rest;
            let drawn = Band {
                top: top as i32,
                bottom: (top + rows) as i32,
                width,
                pixels,
                veils,
            };
            work.push((band, drawn, band_out));
        }
        crate::parallel::for_each(work, |(band, mut drawn, band_out)| {
            let cards = binned.iter().map(|run| &run[band][..]);
            drawn.draw(scene, placed, cards, backing, band_out, pitch);
        });
    }
}

/// Bands a thread has on average, which threads take as they finish
const BANDS_PER_THREAD: i32 = 4;

/// A band of rows, with its own part of each per-pixel buffer (indexed from the band's top-left)
struct Band<'a> {
    top: i32,
    bottom: i32,
    width: usize,
    pixels: &'a mut [Pixel],
    veils: &'a mut [Veil], // where a pixel's veil_push is set
}

impl Band<'_> {
    // A new column takes over from the columns before it where it ended nearer
    fn end_column(&mut self, i: usize) {
        let push = self.pixels[i].column_depth >> 1;
        if self.pixels[i].column != 0 && push <= self.pixels[i].park_push {
            self.pixels[i].park_index = self.pixels[i].column_index;
            self.pixels[i].park_push = push;
        }
    }

    // Draws the band's cards (runs of indices into placed, in the scene's order)
    fn draw<'a>(
        &mut self,
        scene: &Scene,
        placed: &[Placed],
        cards: impl Iterator<Item = &'a [u32]>,
        backing: u8,
        out: &mut [u8],
        pitch: usize,
    ) {
        self.pixels.fill(Pixel {
            park_push: MAX_PUSH_FIXED,
            veil_push: MAX_PUSH_FIXED,
            ..Pixel::default()
        });

        if !scene.atlas.is_empty() {
            for &index in cards.flatten() {
                let placed = &placed[index as usize];
                self.draw_card(&scene.cards[placed.card], placed, scene.atlas, scene.remaps, backing);
            }
        }

        for (row, line) in out.chunks_mut(pitch).enumerate() {
            for (x, pixel) in line[..self.width].iter_mut().enumerate() {
                let i = row * self.width + x;
                self.end_column(i);
                *pixel = if self.pixels[i].park_index != 0 {
                    self.pixels[i].park_index
                } else {
                    backing
                };
            }
        }
    }

    fn draw_card(&mut self, card: &Card, placed: &Placed, atlas: &[u8], remaps: &[u8], backing: u8) {
        let (y0, y1) = (placed.top.max(self.top), placed.bottom.min(self.bottom));
        if y0 >= y1 {
            return;
        }
        let column = ((card.flags >> CARD_COLUMN_SHIFT) + 1).min(u32::from(u16::MAX)) as u16;
        let blended = card.flags & CARD_BLENDED != 0;
        let blend_source = card.flags & CARD_BLEND_SOURCE != 0;
        let surface = card.flags & CARD_SURFACE != 0;
        let sprite_origin = card.atlas_y as usize * ATLAS_SIZE as usize + card.atlas_x as usize;

        for y in y0..y1 {
            let row = (y - self.top) as usize * self.width;
            for x in placed.left..placed.right {
                let i = row + x as usize;
                let index_at = |s: u32, t: u32| atlas[sprite_origin + t as usize * ATLAS_SIZE as usize + s as usize];
                let Some((s, t, push)) = placed.sample(
                    card,
                    x,
                    y,
                    |s, t| index_at(s, t) != 0,
                    |s, t| placed.under_shows(atlas, s, t),
                ) else {
                    continue;
                };
                let mut anchored = false;
                let mut index = if let Some([left, top]) = placed.snap {
                    // Level ground has no margin test to clip its transparent outline.
                    if placed.dither == 0 && placed.edge_shift == 0 && index_at(s, t) == 0 {
                        continue;
                    }
                    // Texture reads may cross a paint column within the same sprite, but
                    // never leave the tile. At its outline use the projected sample.
                    let (a, b) = (x - left, y - top);
                    if (-i32::from(card.padding[0])..i32::from(card.width) + i32::from(card.padding[1])).contains(&a)
                        && (-i32::from(card.padding[2])..i32::from(card.height) + i32::from(card.padding[3]))
                            .contains(&b)
                        && placed.under_shows(atlas, i64::from(a), i64::from(b))
                    {
                        anchored = true;
                        atlas[(sprite_origin as i32 + a + b * ATLAS_SIZE as i32) as usize]
                    } else if self.pixels[i].column == column && self.pixels[i].column_depth & 1 != 0 {
                        // At a shared edge, a projected fallback texel must not briefly
                        // cover the adjacent tile's stable texture. Still fill bare seams.
                        continue;
                    } else {
                        index_at(s, t)
                    }
                } else {
                    index_at(s, t)
                };
                if index == 0 {
                    continue;
                }

                if blended {
                    // Remaps what its column drew before it, in the game's order as the frame does; where its column
                    // drew nothing (its edge, seen from aside) what the columns before came to, when in front of it;
                    // where nothing is, the backing, as the frame's column is cleared to it
                    let map = if blend_source { (u32::from(index) - 1) * 256 } else { 0 };
                    if map + 256 > card.remap_size {
                        continue;
                    }
                    if self.pixels[i].column != column {
                        self.end_column(i);
                        if push > self.pixels[i].park_push {
                            continue;
                        }
                        self.pixels[i].column = column;
                        self.pixels[i].column_index = if self.pixels[i].park_index == 0 {
                            backing
                        } else {
                            self.pixels[i].park_index
                        };
                        self.pixels[i].column_depth = self.pixels[i].park_push << 1;
                    } else if self.pixels[i].park_index != 0 && push + VEIL_MARGIN < self.pixels[i].park_push {
                        // What the columns before came to, behind it, may yet show over what its column drew: tinted
                        // too (`VEIL_MARGIN`). At rest columns don't overlap, so nothing is parked here.
                        let parked = remaps[(card.remap + map) as usize + usize::from(self.pixels[i].park_index)];
                        if parked != 0 {
                            self.pixels[i].park_index = parked;
                        }
                    }
                    let remapped = remaps[(card.remap + map) as usize + usize::from(self.pixels[i].column_index)];
                    if remapped != 0 {
                        self.pixels[i].column_index = remapped;
                    }
                    self.pixels[i].column_depth &= !1;
                    if push < self.pixels[i].veil_push {
                        self.pixels[i].veil_push = push;
                        self.veils[i] = Veil {
                            map: card.remap + map,
                            column,
                        };
                    }
                    continue;
                }

                if push > self.pixels[i].veil_push + VEIL_MARGIN && (self.veils[i].column != column || surface) {
                    let veiled = remaps[self.veils[i].map as usize + usize::from(index)];
                    if veiled != 0 {
                        index = veiled;
                    }
                }
                if self.pixels[i].column != column {
                    self.end_column(i);
                    self.pixels[i].column = column;
                }
                self.pixels[i].column_index = index;
                self.pixels[i].column_depth = (push << 1) | i32::from(anchored);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Zoomed {
        view: Target,
        view_per_pixel: f64,
        eye: Eye,
    }

    const W: u32 = 16;
    const H: u32 = 8;
    const BACKING: u8 = 9;

    fn view() -> Zoomed {
        Zoomed {
            view: Target {
                width: W,
                height: H,
                frame_width: 640,
                frame_height: 480,
                backing: BACKING,
                ..Default::default()
            },
            view_per_pixel: 1.0,
            eye: Eye::default(),
        }
    }

    /// A card showing a solid w×h sprite from the atlas at (atlas_x, 0)
    fn card(column: u32, x: f32, y: f32, atlas_x: u16, w: u16, h: u16) -> Card {
        Card {
            view_x: x,
            view_y: y,
            atlas_x,
            width: w,
            height: h,
            flags: column << CARD_COLUMN_SHIFT,
            ..Default::default()
        }
    }

    // Draws cards over sprites given as (atlas x, pixels of one row, height), returning rows as strings of hex digits
    fn draw(zoomed: &Zoomed, sprites: &[(u16, &[u8], u16)], cards: &[Card], remaps: &[u8]) -> Vec<String> {
        let view = &zoomed.view;
        // Each sprite's rows at (its x, 0) in the atlas
        let mut atlas = vec![0u8; ATLAS_SIZE as usize * ATLAS_SIZE as usize];
        for (x, row, h) in sprites {
            for y in 0..*h as usize {
                let start = y * ATLAS_SIZE as usize + *x as usize;
                atlas[start..start + row.len()].copy_from_slice(row);
            }
        }
        let scene = Scene {
            atlas: &atlas,
            atlas_changed: 0..ATLAS_SIZE,
            cards,
            remaps,
            view_per_pixel: zoomed.view_per_pixel,
            sprite_scale: 1,
        };
        let pitch = view.width as usize + 3;
        let mut out = vec![0xEE; pitch * view.height as usize];
        ReferenceRenderer::default().draw(&scene, view, zoomed.eye, &mut out, pitch);
        out.chunks(pitch)
            .map(|line| {
                assert!(
                    line[view.width as usize..].iter().all(|&b| b == 0xEE),
                    "wrote past the width"
                );
                line[..view.width as usize]
                    .iter()
                    .map(|i| format!("{:x}", i % 16))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn backing_where_no_card_is() {
        let rows = draw(&view(), &[], &[], &[]);
        assert!(rows.iter().all(|row| row == "9999999999999999"));
    }

    #[test]
    fn at_rest_cards_land_as_in_2d() {
        // A 3×2 sprite with a transparent middle at view (2, 1)
        let rows = draw(&view(), &[(0, &[1, 0, 2], 2)], &[card(0, 2.0, 1.0, 0, 3, 2)], &[]);
        assert_eq!(rows[0], "9999999999999999");
        assert_eq!(rows[1], "9919299999999999");
        assert_eq!(rows[2], "9919299999999999");
        assert_eq!(rows[3], "9999999999999999");
    }

    #[test]
    fn within_a_column_the_last_painted_covers() {
        // The second card is far behind, but later in the same column
        let far = Card {
            depth: -1000.0,
            ..card(0, 1.0, 0.0, 4, 2, 1)
        };
        let rows = draw(
            &view(),
            &[(0, &[1, 1], 1), (4, &[2, 2], 1)],
            &[card(0, 0.0, 0.0, 0, 2, 1), far],
            &[],
        );
        assert_eq!(rows[0], "1229999999999999");
    }

    #[test]
    fn between_columns_the_nearer_wins() {
        let near = |column| card(column, 0.0, 0.0, 0, 2, 1);
        let far = |column| Card {
            depth: -1000.0,
            ..card(column, 1.0, 0.0, 4, 2, 1)
        };
        let sprites: &[(u16, &[u8], u16)] = &[(0, &[1, 1], 1), (4, &[2, 2], 1)];
        assert_eq!(draw(&view(), sprites, &[near(0), far(1)], &[])[0], "1129999999999999");
        assert_eq!(draw(&view(), sprites, &[far(0), near(1)], &[])[0], "1129999999999999");
    }

    #[test]
    fn blended_cards_remap_what_is_behind() {
        let mut remaps = vec![0u8; 3 * 256];
        remaps[1] = 5; // map 0: 1 → 5
        remaps[256 + 1] = 6; // with BLEND_SOURCE, sprite index 1's map: 1 → 6
        remaps[512 + 1] = 7; // sprite index 2's map: 1 → 7
        let glass = Card {
            flags: CARD_BLENDED,
            remap: 0,
            remap_size: 256,
            ..card(0, 1.0, 0.0, 4, 3, 1)
        };
        let tinted = Card {
            flags: CARD_BLENDED | CARD_BLEND_SOURCE,
            remap: 256,
            remap_size: 512,
            ..card(0, 1.0, 0.0, 8, 3, 1)
        };
        let sprites: &[(u16, &[u8], u16)] = &[(0, &[1, 1, 1], 1), (4, &[3, 3, 3], 1), (8, &[1, 2, 1], 1)];
        let under = card(0, 0.0, 0.0, 0, 3, 1);
        assert_eq!(draw(&view(), sprites, &[under, glass], &remaps)[0], "1559999999999999");
        assert_eq!(draw(&view(), sprites, &[under, tinted], &remaps)[0], "1679999999999999");
        // Over nothing it remaps the backing, as the frame does over its cleared column
        remaps[usize::from(BACKING)] = 4;
        assert_eq!(draw(&view(), sprites, &[under, glass], &remaps)[0], "1554999999999999");
    }

    #[test]
    fn zoomed_out_samples_pixel_centres() {
        // Two view units per pixel: a 4-wide sprite 1, 2, 3, 4 shows its 2nd and 4th
        let zoomed = Zoomed {
            view_per_pixel: 2.0,
            ..view()
        };
        let rows = draw(&zoomed, &[(0, &[1, 2, 3, 4], 2)], &[card(0, 0.0, 0.0, 0, 4, 2)], &[]);
        assert_eq!(rows[0], "2499999999999999");
    }

    #[test]
    fn a_moved_eye_shifts_what_lies_behind() {
        let deep = Card {
            depth: -1000.0,
            ..card(0, 6.0, 2.0, 0, 2, 2)
        };
        let surface = card(1, 12.0, 2.0, 4, 2, 2);
        let sprites: &[(u16, &[u8], u16)] = &[(0, &[1, 1], 2), (4, &[2, 2], 2)];
        let at_rest = draw(&view(), sprites, &[deep, surface], &[]);
        assert_eq!(at_rest[2], "9999991199992299");
        let leaned = Zoomed {
            eye: Eye {
                x: -1.0,
                ..Eye::default()
            },
            ..view()
        };
        let moved = draw(&leaned, sprites, &[deep, surface], &[]);
        assert_eq!(&moved[2][12..14], "22", "the surface stays put");
        assert_ne!(moved[2], at_rest[2], "what lies behind moves");
    }

    #[test]
    fn what_shows_through_water_is_tinted_though_drawn_after_it() {
        let mut remaps = vec![0u8; 256];
        remaps[1] = 5; // the water's map: 1 → 5
        let water = Card {
            flags: CARD_BLENDED,
            remap_size: 256,
            ..card(0, 0.0, 0.0, 0, 4, 1)
        };
        let sprites: &[(u16, &[u8], u16)] = &[(0, &[3, 3, 3, 3], 1), (4, &[1, 1], 1)];
        // Seen from aside, the bed drawn after the water, deeper, where the water's column drew no bed
        let bed = |column: u32, flags: u32| Card {
            depth: -1000.0,
            flags: column << CARD_COLUMN_SHIFT | flags,
            ..card(0, 1.0, 0.0, 4, 2, 1)
        };
        let row = |cards: &[Card]| draw(&view(), sprites, cards, &remaps)[0].clone();
        assert_eq!(row(&[water, bed(1, 0)]), "9559999999999999", "another column's");
        assert_eq!(
            row(&[water, bed(0, CARD_SURFACE)]),
            "9559999999999999",
            "its column's ground"
        );
        // What the game draws after the water in its column over it shows as in 2D
        assert_eq!(row(&[water, bed(0, 0)]), "9119999999999999", "its column's other");
        // In front of the water, untinted
        let boat = Card {
            depth: 1000.0,
            ..bed(1, 0)
        };
        assert_eq!(row(&[water, boat]), "9119999999999999", "in front");
    }

    #[test]
    fn road_across_columns_is_not_cut_by_ground() {
        // A road lies just above the land, painted after it in each column. Leaning
        // must not let a neighbouring column's ground show through the road.
        let mut cards = Vec::new();
        for column in 0..2 {
            let ground = Card {
                depth: -90.0,
                depth_step_x: -0.6,
                depth_step_y: 1.25,
                anchor: [8.0, 4.0],
                flags: (column << CARD_COLUMN_SHIFT) | CARD_SURFACE,
                ..card(column, (8 * column) as f32, 0.0, 0, 8, 8)
            };
            cards.push(ground);
            cards.push(Card {
                flags: column << CARD_COLUMN_SHIFT,
                depth: ground.depth + 0.25,
                atlas_x: 8,
                ..ground
            });
        }
        for step in -12..=12 {
            let mut zoomed = view();
            zoomed.eye.x = step as f32 * 0.025;
            zoomed.eye.y = -0.03;
            let rows = draw(&zoomed, &[(0, &[5; 8], 8), (8, &[3; 8], 8)], &cards, &[]);
            assert!(
                rows[2..6].iter().all(|row| &row[4..12] == "33333333"),
                "{step}: {rows:?}"
            );
        }
    }

    #[test]
    fn irregular_snow_moves_intact_across_paint_columns() {
        // The game's snow is not just alternating pixels. Holding parity alone can move
        // isolated speckles or turn a two-pixel run into a hole as the eye moves.
        let mut cards = Vec::new();
        for column in 0..2 {
            let x = column * 8;
            let ground = Card {
                depth: -90.0,
                depth_step_y: 2.0,
                anchor: [8.0, 4.0],
                flags: (column << CARD_COLUMN_SHIFT) | CARD_SURFACE | CARD_GROUND,
                ..card(column, x as f32, 0.0, x as u16, 8, 8)
            };
            cards.push(ground);
            cards.push(Card {
                flags: ground.flags | CARD_OVERLAY,
                atlas_x: 16 + x as u16,
                padding: [x as u16, 8 - x as u16, 0, 0],
                under: crate::geometry::Under {
                    view_x: -(x as i32),
                    width: 16,
                    height: 8,
                    ..Default::default()
                },
                ..ground
            });
        }
        let snow = [0, 7, 0, 0, 7, 7, 0, 7, 7, 0, 7, 0, 0, 7, 0, 0];
        for step in -12..=12 {
            let mut zoomed = view();
            zoomed.eye.x = step as f32 * 0.025;
            let rows = draw(&zoomed, &[(0, &[5; 16], 8), (16, &snow, 8)], &cards, &[]);
            // The outline follows the projection, but the interior moves as one pattern.
            let pattern = "5755775775755755";
            assert!(
                (-4i32..=4).step_by(2).any(|shift| {
                    let start = (4 - shift) as usize;
                    rows.iter().all(|row| row[4..12] == pattern[start..start + 8])
                }),
                "{step}: {rows:?}"
            );
        }
    }

    // Reduced from a frozen OpenLoco lean. At frames 40, 41, 42 the eye moves steadily,
    // yet (430, 355) shows snow, grass, snow. Keep the slope and eye positions, not the
    // game's art. Look only at the middle 24×24, well away from the diamond's edges.
    fn snow_patch(column_width: u16, eye: Eye) -> [u8; 24 * 24] {
        let mut atlas = vec![0; ATLAS_SIZE as usize * 64];
        for (y, row) in atlas.chunks_mut(ATLAS_SIZE as usize).enumerate() {
            for x in 0..64usize {
                if x.abs_diff(32) + y.abs_diff(32) < 32 {
                    // Ground visible through a hole must move with the snow, too.
                    row[x] = 5 + ((x + 2 * y) % 3 == 0) as u8;
                    // A mix of isolated gaps and runs, varying along both axes.
                    if (3 * x + 5 * y + x * y) % 11 < 7 {
                        row[64 + x] = 7;
                    }
                }
            }
        }
        let mut cards = Vec::new();
        for x in (0..64u16).step_by(column_width.into()) {
            // The original tile starts at (400, 315). Translate the plane to tile-local coordinates.
            let ground = Card {
                depth: 19.8 + 315.0 / 6f32.sqrt(),
                depth_step_y: 1.0 / 6f32.sqrt(),
                anchor: [32.0, 32.0],
                flags: (u32::from(x / column_width) << CARD_COLUMN_SHIFT) | CARD_SURFACE | CARD_GROUND,
                padding: [x, 64 - x - column_width, 0, 0],
                ..card(0, f32::from(x), 0.0, x, column_width, 64)
            };
            cards.push(ground);
            cards.push(Card {
                flags: ground.flags | CARD_OVERLAY,
                atlas_x: 64 + x,
                under: crate::geometry::Under {
                    view_x: -i32::from(x),
                    width: 64,
                    height: 64,
                    ..Default::default()
                },
                ..ground
            });
        }
        let scene = Scene {
            atlas: &atlas,
            atlas_changed: 0..64,
            cards: &cards,
            remaps: &[],
            view_per_pixel: 1.0,
            sprite_scale: 1,
        };
        let target = Target {
            viewport_x: 400,
            viewport_y: 315,
            width: 64,
            height: 64,
            frame_width: 719,
            frame_height: 473,
            ..Default::default()
        };
        let mut pixels = [0; 64 * 64];
        ReferenceRenderer::default().draw(&scene, &target, eye, &mut pixels, 64);
        std::array::from_fn(|i| pixels[(20 + i / 24) * 64 + 20 + i % 24])
    }

    fn snow_lean() -> [Eye; 3] {
        [
            (0.06237854, -0.02792794),
            (0.07262598, -0.03262564),
            (0.08283877, -0.03734887),
        ]
        .map(|(x, y)| Eye { x, y, z: 0.0 })
    }

    #[test]
    fn snow_lean_controls() {
        let rest = snow_patch(64, Eye::default());
        assert!(rest.contains(&5) && rest.contains(&7));
        assert_eq!(rest, snow_patch(32, Eye::default()));
        let [before, during, after] = snow_lean().map(|eye| snow_patch(64, eye));
        assert_ne!(before, rest, "lean must move the pattern");
        assert!(before.contains(&5) && before.contains(&7));
        assert_eq!(before, during);
        assert_eq!(during, after);
    }

    #[test]
    fn snow_gaps_do_not_flash_during_lean() {
        // Compare at the SAME eye. The intact sprite can move freely, but cutting it
        // into paint columns must never open or close a hole. Check the recorded
        // triplet and sweep both directions so shifting the flash a frame won't pass.
        let sweep = (-45..=45).map(|step| Eye {
            x: step as f32 * 0.005,
            y: step as f32 * -0.0025,
            z: 0.0,
        });
        let mut mismatches = 0;
        for eye in snow_lean().into_iter().chain(sweep) {
            let whole = snow_patch(64, eye);
            let split = snow_patch(32, eye);
            for (i, (expected, actual)) in whole.into_iter().zip(split).enumerate() {
                if expected != actual {
                    if mismatches < 5 {
                        let (x, y) = (420 + i % 24, 335 + i / 24);
                        eprintln!("{eye:?} ({x}, {y}): whole {expected}, split {actual} (5/6 grass, 7 snow)");
                    }
                    mismatches += 1;
                }
            }
        }
        assert_eq!(
            mismatches, 0,
            "snow pixels differing solely because of a paint column cut"
        );
    }

    #[test]
    fn leaning_leaves_no_holes_in_water() {
        use crate::geometry::{Image, Placer, ViewRect};
        // An 8×8 lake: each tile's bed (index 1, at heights and slopes of all kinds, steep ones too: underwater hills)
        // then its water, which tints 1 → 5. Each bed's sprite is its quad on the screen; painted in the game's order
        // and cut into 32-wide paint columns.
        const WATER: u16 = 0;
        const WATER_HEIGHT: i32 = 96;
        const SPRITE_HEIGHT: i32 = 80;
        let mut atlas = vec![0u8; ATLAS_SIZE as usize * ATLAS_SIZE as usize];
        for t in 0..32usize {
            for s in 0..64usize {
                let d = (2 * s as i32 + 1 - 64).abs();
                if d <= 4 * t as i32 + 2 && d <= 126 - 4 * t as i32 {
                    atlas[t * ATLAS_SIZE as usize + WATER as usize + s] = 3;
                }
            }
        }
        let mut remaps = vec![0u8; 256];
        remaps[1] = 5;
        let (width, height) = (480u32, 320u32);
        let view = ViewRect {
            rotation: 0,
            view_x: -240,
            view_y: 0,
            view_height: height,
        };
        // Corners off the base, in steps: the game's slopes, and steep ones (two steps at one corner)
        const SHAPES: [[i32; 4]; 19] = [
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            [1, 0, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 1, 1, 0],
            [0, 1, 1, 1],
            [1, 0, 1, 1],
            [1, 1, 0, 1],
            [2, 1, 0, 1],
            [1, 2, 1, 0],
            [0, 1, 2, 1],
            [1, 0, 1, 2],
        ];
        const EDGES: [[i32; 2]; 4] = [[0, 0], [32, 0], [32, 32], [0, 32]];
        let mut rng = random::Rng::new(7);
        let mut painted = Vec::new();
        let mut sprites = 0u16;
        for sum in 0..15 {
            for tx in 0..8 {
                let ty = sum - tx;
                if !(0..8).contains(&ty) {
                    continue;
                }
                let (x, y) = (tx * 32, ty * 32);
                let base = 16 * rng.below(4) as i32;
                let shape = SHAPES[rng.below(SHAPES.len() as u32) as usize];
                let heights = shape.map(|step| base + 16 * step);
                // The quad on the screen, from the sprite's top-left: (-32, top of the highest corner)
                let corners = std::array::from_fn::<_, 4, _>(|i| {
                    let (cx, cy) = (EDGES[i][0], EDGES[i][1]);
                    (cy - cx + 32, (cx + cy) / 2 - heights[i])
                });
                let top = corners.iter().map(|c| c.1).min().unwrap();
                let inside = |px: f64, py: f64, [a, b, c]: [usize; 3]| {
                    let cross = |i: usize, j: usize| {
                        let ((x0, y0), (x1, y1)) = (corners[i], corners[j]);
                        (f64::from(x1 - x0)) * (py - f64::from(y0 - top)) - (f64::from(y1 - y0)) * (px - f64::from(x0))
                    };
                    let (p, q, r) = (cross(a, b), cross(b, c), cross(c, a));
                    (p >= 0.0 && q >= 0.0 && r >= 0.0) || (p <= 0.0 && q <= 0.0 && r <= 0.0)
                };
                let atlas_x = 64 + sprites * 64;
                sprites += 1;
                for t in 0..SPRITE_HEIGHT {
                    for s in 0..64 {
                        let (px, py) = (f64::from(s) + 0.5, f64::from(t) + 0.5);
                        if [[0, 1, 2], [0, 2, 3], [1, 2, 3], [1, 3, 0]]
                            .into_iter()
                            .any(|tri| inside(px, py, tri))
                        {
                            atlas[t as usize * ATLAS_SIZE as usize + atlas_x as usize + s as usize] = 1;
                        }
                    }
                }
                painted.push(Image {
                    view_x: y - x - 32,
                    view_y: (x + y) / 2 + top,
                    atlas_x,
                    width: 64,
                    height: SPRITE_HEIGHT as u16,
                    bounds_min: [x, y, base],
                    bounds_max: [x + 31, y + 31, base],
                    flags: CARD_SURFACE,
                    tile_x: x,
                    tile_y: y,
                    corner_heights: heights,
                    base_height: base,
                    ..Default::default()
                });
                painted.push(Image {
                    view_x: y - x - 32,
                    view_y: (x + y) / 2 - WATER_HEIGHT,
                    atlas_x: WATER,
                    width: 64,
                    height: 32,
                    bounds_min: [x, y, WATER_HEIGHT],
                    bounds_max: [x + 32, y + 32, WATER_HEIGHT - 1],
                    flags: CARD_BLENDED,
                    remap_size: 256,
                    ..Default::default()
                });
            }
        }
        // Cut into columns, each's images in the game's order
        let mut images = Vec::new();
        for column in 0..(width as i32 / 32) {
            let (left, right) = (view.view_x + column * 32, view.view_x + column * 32 + 32);
            for image in &painted {
                let (from, to) = (
                    image.view_x.max(left),
                    (image.view_x + i32::from(image.width)).min(right),
                );
                if from < to {
                    images.push(Image {
                        view_x: from,
                        atlas_x: image.atlas_x + (from - image.view_x) as u16,
                        width: (to - from) as u16,
                        flags: image.flags | (column as u32) << CARD_COLUMN_SHIFT,
                        ..*image
                    });
                }
            }
        }
        let mut cards = Vec::new();
        Placer::default().place(&view, &images, &mut cards);
        let scene = Scene {
            atlas: &atlas,
            atlas_changed: 0..ATLAS_SIZE,
            cards: &cards,
            remaps: &remaps,
            view_per_pixel: 1.0,
            sprite_scale: 1,
        };
        let target = Target {
            width,
            height,
            frame_width: width,
            frame_height: height,
            backing: 9,
            ..Default::default()
        };
        // The lake's middle, away from its shores
        let holes = |eye: Eye| {
            let mut out = vec![0u8; (width * height) as usize];
            ReferenceRenderer::default().draw(&scene, &target, eye, &mut out, width as usize);
            let mut holes = 0;
            for y in 10..60 {
                for x in 200..280 {
                    holes += usize::from(out[y * width as usize + x] == 1);
                }
            }
            holes
        };
        assert_eq!(holes(Eye::default()), 0, "at rest");
        for x in [-1.0, -0.5, 0.5, 1.0] {
            for y in [-0.4, 0.0, 0.4] {
                assert_eq!(holes(Eye { x, y, z: 0.0 }), 0, "leaned {x}, {y}");
            }
        }
    }

    #[test]
    fn at_rest_sampling_is_exactly_2d() {
        // Sunk cards, seen from where the eye rests, sample what the 2D frame shows, even on sprite pixels' edges
        let (mut checked, mut placed) = (0, Vec::new());
        for seed in 0..40 {
            let mut owned = random::ground_scene(seed, 320, 200, 300);
            owned.eye = Eye::default();
            let zoom = i64::from(owned.view_width / 320);
            // Zoomed-out sprites lie on the frame's pixels
            let scale = i64::from(owned.sprite_scale);
            for card in &mut owned.cards {
                card.view_x = ((card.view_x / scale as f32).round() * scale as f32).round();
                card.view_y = ((card.view_y / scale as f32).round() * scale as f32).round();
            }
            place(&owned.scene(), &owned.view, owned.eye, &mut placed);
            for p in &placed {
                let card = &owned.cards[p.card];
                for y in p.top..p.bottom {
                    for x in p.left..p.right {
                        // Half pixels: the centre is at (2x + 1) / 2 pixels, zoom view units each, then sprite pixels
                        let s = (i64::from(2 * x + 1) * zoom - 2 * card.view_x as i64).div_euclid(2 * scale);
                        let t = (i64::from(2 * y + 1) * zoom - 2 * card.view_y as i64).div_euclid(2 * scale);
                        let on = s >= 0 && t >= 0 && s < i64::from(card.width) && t < i64::from(card.height);
                        // On its half of a folded tile, by its pixel's centre in half view units from its top-left
                        let [a, b, c] = card.fold.map(i64::from);
                        let on = on && a * (2 * s + 1) * scale + b * (2 * t + 1) * scale + c >= 0;
                        let expected = on.then_some((s as u32, t as u32));
                        assert_eq!(
                            p.sample(card, x, y, |_, _| true, |_, _| false).map(|(s, t, _)| (s, t)),
                            expected,
                            "seed {seed} ({x}, {y})"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 100_000);
    }

    #[test]
    fn narrow_cards_sample_as_the_finest_map() {
        // Seen from aside, a narrow card's coarser map lands on another sprite pixel only on pixels' very edges
        let (mut checked, mut apart, mut narrow_cards) = (0u64, 0u64, 0);
        let (mut narrow, mut finest) = (Vec::new(), Vec::new());
        for seed in 0..40 {
            let owned = random::scene(seed, 320, 200, 300);
            place_with(&owned.scene(), &owned.view, owned.eye, &mut narrow, true, None);
            place_with(&owned.scene(), &owned.view, owned.eye, &mut finest, false, None);
            assert_eq!(narrow.len(), finest.len());
            for (n, f) in narrow.iter().zip(&finest) {
                narrow_cards += usize::from(n.narrow);
                let card = &owned.cards[n.card];
                for y in n.top..n.bottom {
                    for x in n.left..n.right {
                        let (a, b) = (
                            n.sample(card, x, y, |_, _| true, |_, _| false),
                            f.sample(card, x, y, |_, _| true, |_, _| false),
                        );
                        checked += 1;
                        if a.map(|(s, t, _)| (s, t)) != b.map(|(s, t, _)| (s, t)) {
                            apart += 1;
                        }
                    }
                }
            }
        }
        assert!(narrow_cards > 1000);
        assert!(apart * 1000 < checked, "{apart} of {checked} apart");
    }

    #[test]
    fn large_close_cards_stay_wide() {
        // A 1024-pixel sprite zoomed in 4×, leaned: too coarse in 32 bits
        let mut zoomed = view();
        zoomed.view_per_pixel = 0.25;
        zoomed.view.width = 4096;
        zoomed.view.height = 4096;
        zoomed.eye = Eye { x: 0.8, y: 0.3, z: 0.0 };
        let big = Card {
            depth: -2000.0,
            depth_step_x: 0.5,
            ..card(0, 0.0, 0.0, 0, 1024, 1024)
        };
        let small = Card {
            depth: -2000.0,
            depth_step_x: 0.5,
            ..card(0, 0.0, 0.0, 0, 16, 16)
        };
        let atlas = vec![1u8; 1];
        let mut placed = Vec::new();
        for (card, narrow) in [(big, false), (small, true)] {
            let scene = Scene {
                atlas: &atlas,
                atlas_changed: 0..0,
                cards: &[card],
                remaps: &[],
                view_per_pixel: zoomed.view_per_pixel,
                sprite_scale: 1,
            };
            place(&scene, &zoomed.view, zoomed.eye, &mut placed);
            assert_eq!(placed[0].narrow, narrow);
        }
    }

    #[test]
    fn bands_cover_every_row() {
        let mut tall = view();
        tall.view.height = 97;
        let sprite = [3u8; 1];
        let rows = draw(&tall, &[(0, &sprite, 97)], &[card(0, 0.0, 0.0, 0, 1, 97)], &[]);
        assert_eq!(rows.len(), 97);
        assert!(rows.iter().all(|row| row.starts_with('3')));
    }
}

/// Random scenes in the game's range, for comparing renderers
#[cfg(test)]
pub(crate) mod random {
    use super::*;

    pub struct Rng(u64);

    impl Rng {
        pub fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }
        pub fn next(&mut self) -> u64 {
            // xorshift64*
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        pub fn below(&mut self, n: u32) -> u32 {
            (self.next() >> 32) as u32 % n.max(1)
        }
        pub fn range(&mut self, from: f32, to: f32) -> f32 {
            from + (to - from) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
        }
    }

    pub struct Owned {
        pub atlas: Vec<u8>,
        pub cards: Vec<Card>,
        pub remaps: Vec<u8>,
        pub view_width: u32,
        pub sprite_scale: u32,
        pub view: Target,
        pub eye: Eye,
    }

    impl Owned {
        pub fn scene(&self) -> Scene<'_> {
            Scene {
                atlas: &self.atlas,
                atlas_changed: 0..ATLAS_SIZE,
                cards: &self.cards,
                remaps: &self.remaps,
                view_per_pixel: f64::from(self.view_width) / f64::from(self.view.width),
                sprite_scale: self.sprite_scale,
            }
        }
    }

    /// `count` cards in a `width`×`height` viewport, in columns in the game's order, some blended
    /// The same with its folded cards and every third other on sloped ground, which take the margin past their edges,
    /// and every other of those an overlay on the ground of the card before it, a few sprite pixels apart
    pub fn ground_scene(seed: u64, width: u32, height: u32, count: usize) -> Owned {
        let mut owned = scene(seed, width, height, count);
        let mut rng = Rng::new(seed ^ 0x5eed);
        let scale = owned.sprite_scale as i32;
        for n in 0..owned.cards.len() {
            let card = owned.cards[n];
            if card.fold != [0; 3] || n % 3 == 0 {
                owned.cards[n].flags |= CARD_GROUND;
                if n > 0 && rng.below(2) == 0 {
                    let ground = owned.cards[n - 1];
                    owned.cards[n].flags |= CARD_SURFACE | CARD_OVERLAY;
                    owned.cards[n].under = crate::geometry::Under {
                        atlas_x: ground.atlas_x,
                        atlas_y: ground.atlas_y,
                        width: ground.width,
                        height: ground.height,
                        view_x: (rng.below(9) as i32 - 4) * scale,
                        view_y: (rng.below(9) as i32 - 4) * scale,
                    };
                }
            }
        }
        owned
    }

    pub fn scene(seed: u64, width: u32, height: u32, count: usize) -> Owned {
        let mut rng = Rng::new(seed);
        let zoom = 1 << rng.below(4);
        scene_at(rng, zoom, width, height, count)
    }

    /// As `scene`, at full zoom with full-size sprites, as the game is most often seen
    pub fn full_zoom(seed: u64, width: u32, height: u32, count: usize) -> Owned {
        scene_at(Rng::new(seed), 1, width, height, count)
    }

    fn scene_at(mut rng: Rng, zoom: u32, width: u32, height: u32, count: usize) -> Owned {
        let view_width = width * zoom;
        // Sprites drawn at full size, or zoomed out as the frame draws them
        let sprite_scale = if rng.below(2) == 0 { 1 } else { zoom };
        // Sprites side by side along the atlas's first rows, mostly opaque with holes
        let mut atlas = vec![0u8; ATLAS_SIZE as usize * ATLAS_SIZE as usize];
        let mut sprites = Vec::new();
        let mut x = 0u32;
        while sprites.len() < 64 {
            let (w, h) = (1 + rng.below(48), 1 + rng.below(64));
            for row in 0..h {
                for column in 0..w {
                    let index = if rng.below(6) == 0 { 0 } else { 1 + rng.below(255) as u8 };
                    atlas[(row * ATLAS_SIZE + x + column) as usize] = index;
                }
            }
            sprites.push((x as u16, w as u16, h as u16));
            x += w;
        }
        // Map 0 at 0; a source's maps (one per index) after it
        let mut remaps: Vec<u8> = (0..256 * 257).map(|_| rng.below(256) as u8).collect();
        remaps[0] = 0;
        let mut cards = Vec::new();
        let mut column = 0;
        for _ in 0..count {
            if rng.below(4) == 0 {
                column += 1 + rng.below(3);
            }
            let (atlas_x, w, h) = sprites[rng.below(sprites.len() as u32) as usize];
            let mut card = Card {
                view_x: rng.range(-40.0, view_width as f32),
                view_y: rng.range(-60.0, (height * zoom) as f32),
                depth: rng.range(-3000.0, 50.0),
                depth_step_x: rng.range(-0.6, 0.6),
                depth_step_y: rng.range(-0.6, 0.6),
                atlas_x,
                atlas_y: 0,
                width: w,
                height: h,
                flags: column << CARD_COLUMN_SHIFT,
                remap: 0,
                remap_size: 0,
                fold: [0; 3],
                under: Default::default(),
                anchor: [0.0; 2],
                padding: [0; 4],
            };
            card.anchor = [
                card.view_x + f32::from(w) * sprite_scale as f32 / 2.0,
                card.view_y + f32::from(h) * sprite_scale as f32 / 2.0,
            ];
            // Some halves of folded ground tiles, with the fold across the sprite
            if rng.below(4) == 0 {
                let (a, b) = (rng.below(257) as i32 - 128, rng.below(257) as i32 - 128);
                let (x, y) = (rng.below(2 * w as u32) as i32, rng.below(2 * h as u32) as i32);
                card.fold = [a, b, -(a * x + b * y) * sprite_scale as i32];
            }
            match rng.below(8) {
                0 => {
                    card.flags |= CARD_BLENDED;
                    card.remap_size = 256;
                }
                1 => {
                    card.flags |= CARD_BLENDED | CARD_BLEND_SOURCE;
                    card.remap = 256;
                    card.remap_size = 256 * rng.below(257);
                }
                _ => {}
            }
            // Half the ground's, which veils tint within their column too
            if cards.len() % 2 == 0 {
                card.flags |= CARD_SURFACE;
            }
            cards.push(card);
        }
        let view = Target {
            viewport_x: rng.below(200) as i32,
            viewport_y: rng.below(200) as i32,
            width,
            height,
            frame_width: width + 400,
            frame_height: height + 300,
            backing: rng.below(256) as u8,
        };
        let eye = Eye {
            x: rng.range(-1.0, 1.0),
            y: rng.range(-0.4, 0.4),
            z: rng.range(-0.5, 0.5),
        };
        Owned {
            atlas,
            cards,
            remaps,
            view_width,
            sprite_scale,
            view,
            eye,
        }
    }
}
