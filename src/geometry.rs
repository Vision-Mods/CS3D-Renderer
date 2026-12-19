//! Places a scene's images in 3D: each becomes a card lying on a plane, whose depth says how far it is from the
//! game's camera. A port of the depth half of OpenLoco's `SceneRecorder` (MIT).
//!
//! The game's view is an orthographic camera 30° above the ground, so a sprite can lie on any plane along its
//! pixels' view rays and still look the same from there. Each card takes the plane that suits it: the ground lies on
//! its tile's slope (two cards folded along a diagonal where the tile isn't flat, each clipped to its half, so
//! neighbouring tiles meet at their edges from any eye), flat things lie flat, walls stand along their side and
//! everything else faces the game's camera through the middle of its bounding box. Planes nearly edge-on to the camera
//! are not used, as their depth across a sprite has no bound. A point's depth is how far it is towards the camera, in
//! game units across.
//!
//! The screen's surface (depth 0) is the ground under the middle of the view, which follows the land smoothly from
//! scene to scene: what is nearer comes out of the screen and what is further sinks behind it, so the middle is the
//! axis the eye's moves turn the view about.

use std::ops::{Add, Mul, Sub};

/// Card and image flags: blending (as the game's blend maps), the paint column from `COLUMN_SHIFT` up, and the ground's
/// images (on cards: what a blended card in front tints even when drawn later in its own column, `reference::VEIL`)
pub const BLENDED: u32 = 0x1;
pub const BLEND_SOURCE: u32 = 0x2;
pub const SURFACE: u32 = 0x4;
/// A card's flag: it is a sloped ground tile, which meets its neighbours on other planes, so takes the margin
/// (`reference::EDGE_SHIFT`)
pub const GROUND: u32 = 0x8;
/// An image's flag: SURFACE, but drawn over its tile's ground (an edge blend, snow, grid lines). It lies on the ground's
/// planes, and on a sloped tile takes the margin only off its tile's ground (`Card::under`): within it the margin would
/// fill in its holes (the edge blends' dithering) as the eye moves, but past it the overlays of neighbouring tiles part
/// as the ground does, and the ground under them showed through as seams (in the snow). Moved whole pixels
/// (`reference::Placed::snap`), its ground says where its holes are, on level tiles too.
pub const OVERLAY: u32 = 0x10;
/// A deck with its own corner heights, independent of the terrain underneath it.
pub const DECK: u32 = 0x20;
pub const COLUMN_SHIFT: u32 = 8;

/// An image as the game painted it, cropped to its paint column, with its sprite in the atlas
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Image {
    pub view_x: i32, // its top-left in view coordinates
    pub view_y: i32,
    pub atlas_x: u16,
    pub atlas_y: u16,
    pub width: u16,
    pub height: u16,
    pub bounds_min: [i32; 3], // the world box the game sorted it by
    pub bounds_max: [i32; 3],
    pub flags: u32,
    pub remap: u32, // blended: its maps in the remaps
    pub remap_size: u32,
    pub tile_x: i32, // SURFACE: the tile's corner, the land's height at its corners, and its base height
    pub tile_y: i32,
    pub corner_heights: [i32; 4],
    pub base_height: i32,
    /// Original sprite outside the painted slice: left, right, top and bottom.
    pub padding: [u16; 4],
    pub zoom: u32,
}

/// Where the game's viewport looks
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ViewRect {
    pub rotation: u32,
    pub view_x: i32,
    pub view_y: i32,
    pub view_height: u32,
}

/// Where a surface's corner heights are asked for, from its tile's corner: inside the tile, whose far corners are the
/// next tiles'. The heights are snapped to land steps (`LAND_STEP`), so they are the tile's corners' own.
pub const TILE_CORNERS: [[i32; 2]; 4] = [[0, 0], [31, 0], [31, 31], [0, 31]];
/// The tile's corners themselves, which neighbouring tiles share
const TILE_EDGES: [[i32; 2]; 4] = [[0, 0], [32, 0], [32, 32], [0, 32]];
/// The heights a tile's corners stand off its base by come in steps of this (both games)
pub const LAND_STEP: i32 = 16;

/// A land height asked for at `TILE_CORNERS`, as its tile's corner's: the nearest whole step off the tile's base
pub fn snap_to_step(height: i32, base_height: i32) -> i32 {
    base_height + (height - base_height + LAND_STEP / 2).div_euclid(LAND_STEP) * LAND_STEP
}

/// A card for the reference renderer: an image's sprite on its plane
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Card {
    pub view_x: f32, // the sprite's top-left, in view units from the viewport's view position
    pub view_y: f32,
    pub depth: f32,        // its plane's depth at the view position, from the screen's surface
    pub depth_step_x: f32, // how much nearer one view unit right and one down
    pub depth_step_y: f32,
    pub atlas_x: u16,
    pub atlas_y: u16,
    pub width: u16,
    pub height: u16,
    pub flags: u32, // the image's: blending and column
    pub remap: u32,
    pub remap_size: u32,
    /// The half of a folded ground tile it keeps: view points (in half view units from its top-left) where
    /// fold[0] X + fold[1] Y + fold[2] >= 0. All zero keeps everything.
    pub fold: [i32; 3],
    /// An overlay on a sloped tile (GROUND): its tile's ground sprite, which says where the tile is
    pub under: Under,
    /// Tile centre in view units. All paint columns and overlays use the same point, on the
    /// shared diagonal for folded tiles, to round lateral motion (`reference::Placed::snap`).
    pub anchor: [f32; 2],
    pub padding: [u16; 4],
}

/// An overlay's tile's ground sprite (`Card::under`): where it is in the atlas and how far right and down of the
/// overlay's top-left, in view units. No width for none.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Under {
    pub atlas_x: u16,
    pub atlas_y: u16,
    pub width: u16,
    pub height: u16,
    pub view_x: i32,
    pub view_y: i32,
}

/// The ground image an overlay at `at` is drawn over (`OVERLAY`): the last before it that isn't one, the same tile's in
/// the same box
fn ground_under(images: &[Image], at: usize) -> Under {
    let image = &images[at];
    // A cropped-out attachment has a default (unflagged) Image in the list.
    // It mustn't stop the search for the ground beneath subsequent attachments.
    let Some(ground) = images[..at]
        .iter()
        .rev()
        .find(|image| image.width != 0 && image.flags & OVERLAY == 0)
    else {
        return Under::default();
    };
    let place = |image: &Image| (image.tile_x, image.tile_y, image.bounds_min, image.bounds_max);
    if ground.flags & SURFACE == 0
        || ground.flags >> COLUMN_SHIFT != image.flags >> COLUMN_SHIFT
        || place(ground) != place(image)
    {
        return Under::default();
    }
    Under {
        atlas_x: ground.atlas_x - ground.padding[0],
        atlas_y: ground.atlas_y - ground.padding[2],
        width: ground.width + ground.padding[0] + ground.padding[1],
        height: ground.height + ground.padding[2] + ground.padding[3],
        view_x: ground.view_x - image.view_x - (i32::from(ground.padding[0]) << ground.zoom),
        view_y: ground.view_y - image.view_y - (i32::from(ground.padding[2]) << ground.zoom),
    }
}

/// The least a card's plane may face the camera (the cosine between them); 1-unit slopes rising towards the camera
/// face it by 0.23, steep ones by 0
const MIN_FACING: f64 = 0.2;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Vec3 {
            x: self.x + b.x,
            y: self.y + b.y,
            z: self.z + b.z,
        }
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Vec3 {
            x: self.x - b.x,
            y: self.y - b.y,
            z: self.z - b.z,
        }
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    fn mul(self, s: f64) -> Self {
        Vec3 {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3 {
        x: a.y * b.z - a.z * b.y,
        y: a.z * b.x - a.x * b.z,
        z: a.x * b.y - a.y * b.x,
    }
}

// Screen x = rotated y - x and screen y = (rotated x + y) / 2 - z (World::gameToScreen) is an orthographic camera 30°
// above the ground, where a unit of height is sqrt(2/3) of a unit across. x right, y up, z towards the game's camera.
const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const COS30: f64 = 0.866_025_403_784_438_6;
const SIN30: f64 = 0.5;
const HEIGHT_SCALE: f64 = 0.816_496_580_927_726;
const TOWARDS_CAMERA: Vec3 = Vec3 {
    x: 0.0,
    y: SIN30,
    z: COS30,
};

// As the game rotates coordinates for its view
fn rotate(x: f64, y: f64, rotation: u32) -> (f64, f64) {
    match rotation & 3 {
        1 => (y, -x),
        2 => (-x, -y),
        3 => (-y, x),
        _ => (x, y),
    }
}

fn world_to_3d(x: f64, y: f64, z: f64, rotation: u32) -> Vec3 {
    let (x, y) = rotate(x, y, rotation);
    Vec3 {
        x: (y - x) * INV_SQRT2,
        y: z * HEIGHT_SCALE,
        z: (x + y) * INV_SQRT2,
    }
}

// The point a view position's ray passes through in the plane of the screen
fn ray_base(sx: f64, sy: f64) -> Vec3 {
    Vec3 {
        x: sx * INV_SQRT2,
        y: -sy * INV_SQRT2 * COS30,
        z: sy * INV_SQRT2 * SIN30,
    }
}

#[derive(Debug, Clone, Copy)]
struct Plane {
    normal: Vec3,
    distance: f64,
}

// The depth where a view position's ray meets the plane (its base has depth 0)
fn depth_on(plane: &Plane, sx: f64, sy: f64) -> f64 {
    let base = ray_base(sx, sy);
    (plane.distance - dot(plane.normal, base)) / dot(plane.normal, TOWARDS_CAMERA)
}

// The depth of the ground at a height (game z units) under a view y
fn ground_depth(ground_height: f64, view_y: f64) -> f64 {
    depth_on(
        &Plane {
            normal: Vec3 { x: 0.0, y: 1.0, z: 0.0 },
            distance: ground_height * HEIGHT_SCALE,
        },
        0.0,
        view_y,
    )
}

/// Turns each submitted scene's images into cards, following the ground from scene to scene
#[derive(Debug, Default)]
pub struct Placer {
    ground_height: f64, // game z units: the land under the view, followed smoothly
    have_ground_height: bool,
    terrain_heights: Vec<i32>,
    grounds: usize,
}

impl Placer {
    /// How many ground tiles the last scene had
    pub fn grounds(&self) -> usize {
        self.grounds
    }

    /// The scene's images as cards, into `cards`
    pub fn place(&mut self, scene: &ViewRect, images: &[Image], cards: &mut Vec<Card>) {
        let rotation = scene.rotation;
        let view_x = f64::from(scene.view_x);
        let view_y = f64::from(scene.view_y);
        // The screen's surface: the ground under the middle of the view, as it was followed until now
        let depth_origin = ground_depth(self.ground_height, view_y + f64::from(scene.view_height) / 2.0);
        let card = |image: &Image, under: Under, plane: Plane, fold: [i32; 3]| {
            // The plane from the view position, the same for every column's card of an image, so that they meet
            let origin = depth_on(&plane, view_x, view_y);
            Card {
                view_x: (f64::from(image.view_x) - view_x) as f32,
                view_y: (f64::from(image.view_y) - view_y) as f32,
                depth: (origin - depth_origin) as f32,
                depth_step_x: (depth_on(&plane, view_x + 1.0, view_y) - origin) as f32,
                depth_step_y: (depth_on(&plane, view_x, view_y + 1.0) - origin) as f32,
                atlas_x: image.atlas_x,
                atlas_y: image.atlas_y,
                width: image.width,
                height: image.height,
                padding: image.padding,
                flags: image.flags
                    | if sloped(image) && (image.flags & OVERLAY == 0 || under.width > 0) {
                        GROUND
                    } else {
                        0
                    },
                remap: image.remap,
                remap_size: image.remap_size,
                fold,
                under,
                anchor: if on_tile_slope(image) {
                    let (x, y) = rotate(f64::from(image.tile_x) + 16.0, f64::from(image.tile_y) + 16.0, rotation);
                    let h = image.corner_heights;
                    let i = diagonal(h);
                    let z = (f64::from(h[i]) + f64::from(h[i + 2])) / 2.0;
                    [(y - x - view_x) as f32, ((x + y) / 2.0 - z - view_y) as f32]
                } else {
                    [0.0; 2]
                },
            }
        };
        // Across threads, each image's cards in their places, with the ground's heights, which the ground follows.
        // Empty images hold the places of those that show nothing.
        let size = |image: &Image| match image.width {
            0 => 0,
            _ if folded(image) => 2,
            _ => 1,
        };
        let stride = (self.grounds / MEDIAN_SAMPLES).max(1) as i32;
        // Safety: each image's cards' places are written, as many as `size` says
        let all = images;
        let heights = unsafe {
            crate::parallel::runs_into(images, cards, PLACE_RUN, size, |first, images, _, places| {
                let mut places = places.iter_mut();
                for (n, image) in images.iter().enumerate().filter(|(_, image)| image.width > 0) {
                    let mut put = |card| {
                        places.next().expect("a place for each card").write(card);
                    };
                    let under = if image.flags & OVERLAY != 0 && on_tile_slope(image) {
                        ground_under(all, first + n)
                    } else {
                        Under::default()
                    };
                    match planes(image, rotation) {
                        Planes::One(plane) => put(card(image, under, plane, [0; 3])),
                        Planes::Folded(first, second, fold) => {
                            let [a, b, c] = fold;
                            put(card(image, under, first, fold));
                            // The rest: a X + b Y + c < 0
                            put(card(image, under, second, [-a, -b, -c - 1]));
                        }
                    }
                }
                // Zoomed out, one in so many tiles, the same tiles as the view pans
                let mut grounds = 0;
                let heights = images
                    .iter()
                    .filter(|image| on_tile_slope(image))
                    .inspect(|_| grounds += 1)
                    .filter(|image| (image.tile_x / 32 + image.tile_y / 32 * 7).rem_euclid(stride) == 0)
                    .map(|image| image.base_height)
                    .collect::<Vec<i32>>();
                (grounds, heights)
            })
        };

        // The ground follows the land under the view, smoothly
        self.terrain_heights.clear();
        self.grounds = 0;
        for (grounds, heights) in heights {
            self.grounds += grounds;
            self.terrain_heights.extend(heights);
        }
        if !self.terrain_heights.is_empty() {
            let middle = self.terrain_heights.len() / 2;
            let (_, &mut median, _) = self.terrain_heights.select_nth_unstable(middle);
            let median = f64::from(median);
            self.ground_height = if self.have_ground_height {
                self.ground_height + (median - self.ground_height) * 0.1
            } else {
                median
            };
            self.have_ground_height = true;
        }
    }
}

/// About the most ground tiles the land under the view is followed by, enough for its median
const MEDIAN_SAMPLES: usize = 8192;

/// The fewest images a thread places
const PLACE_RUN: usize = 4096;

/// Whether an image lies on its tile's slope, so its card needs the land's heights at the tile's corners: the ground
/// (water on the tile lies flat instead), not its cliff edges
pub fn on_tile_slope(image: &Image) -> bool {
    image.flags & SURFACE != 0 && tile_top(image.bounds_min, image.bounds_max)
}

pub fn tile_top(min: [i32; 3], max: [i32; 3]) -> bool {
    let span = |axis: usize| min[axis].abs_diff(max[axis]);
    span(2) <= 2 && span(0) >= 28 && span(1) >= 28
}

fn follows_corners(image: &Image) -> bool {
    image.flags & DECK != 0 || on_tile_slope(image)
}

/// Whether an image's ground tile isn't level: it meets level neighbours on another plane
fn sloped(image: &Image) -> bool {
    let h = image.corner_heights;
    follows_corners(image) && h.iter().any(|&height| height != h[0])
}

/// Whether an image's ground tile is folded (`Planes::Folded`): two cards
fn folded(image: &Image) -> bool {
    let h = image.corner_heights;
    follows_corners(image) && h[0] + h[2] != h[1] + h[3]
}

enum Planes {
    One(Plane),
    /// A ground tile that isn't flat: two triangles' planes meeting along a diagonal, and the line on the screen
    /// that parts them (`Card::fold`), the first's side
    Folded(Plane, Plane, [i32; 3]),
}

// Fold along the diagonal whose ends are level (lower ones for a valley), as the game draws it.
fn diagonal(h: [i32; 4]) -> usize {
    let key = |d: usize| ((h[d] - h[d + 2]).abs(), h[d] + h[d + 2]);
    usize::from(key(1) < key(0))
}

// The plane or planes an image lies on
fn planes(image: &Image, rotation: u32) -> Planes {
    if !follows_corners(image) {
        let (plane, centre) = plane_on(image, rotation);
        return Planes::One(facing_camera(plane, centre));
    }
    let h = image.corner_heights;
    let corners: [Vec3; 4] = std::array::from_fn(|i| {
        world_to_3d(
            f64::from(image.tile_x + TILE_EDGES[i][0]),
            f64::from(image.tile_y + TILE_EDGES[i][1]),
            f64::from(h[i]),
            rotation,
        )
    });
    let through = |points: &[usize]| {
        let normal = if points.len() == 4 {
            cross(corners[2] - corners[0], corners[3] - corners[1])
        } else {
            cross(
                corners[points[1]] - corners[points[0]],
                corners[points[2]] - corners[points[0]],
            )
        };
        let normal = if normal.y < 0.0 { normal * -1.0 } else { normal };
        let centre = points
            .iter()
            .fold(Vec3 { x: 0.0, y: 0.0, z: 0.0 }, |sum, &i| sum + corners[i])
            * (1.0 / points.len() as f64);
        (
            Plane {
                normal,
                distance: dot(normal, centre),
            },
            centre,
        )
    };
    // Flat: on one plane
    if h[0] + h[2] == h[1] + h[3] {
        let (plane, centre) = through(&[0, 1, 2, 3]);
        return Planes::One(facing_camera(plane, centre));
    }
    // Otherwise folded along the diagonal whose ends are level (lower ones, for a valley), as the game draws it
    let d = diagonal(h);
    let (p, q, r, s) = (d, d + 2, d + 1, (d + 3) % 4);

    // Where the corners are on the screen, in half view units from the image's top-left
    let screen = |i: usize| {
        let (x, y) = rotate(
            f64::from(image.tile_x + TILE_EDGES[i][0]),
            f64::from(image.tile_y + TILE_EDGES[i][1]),
            rotation,
        );
        let (x, y) = (x as i64, y as i64);
        (
            2 * (y - x) - 2 * i64::from(image.view_x),
            x + y - 2 * i64::from(h[i]) - 2 * i64::from(image.view_y),
        )
    };
    let ((px, py), (qx, qy)) = (screen(p), screen(q));
    let (a, b) = (py - qy, qx - px);
    let c = -(a * px + b * py);
    let side = |i: usize| {
        let (x, y) = screen(i);
        a * x + b * y + c
    };
    // The first triangle's side of the line is where its third corner is (or isn't the other's, seen edge-on)
    let sign = if side(r) != 0 {
        side(r).signum()
    } else {
        -side(s).signum()
    };
    let sign = if sign == 0 { 1 } else { sign };
    let fold = [a * sign, b * sign, c * sign].map(|v| v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32);
    // A half seen edge-on shows as no more than the fold, so it takes the other half's plane, which meets it there
    let (first, second) = (through(&[p, r, q]), through(&[p, q, s]));
    let (first, second) = match (faces(&first.0), faces(&second.0)) {
        (true, true) => (first.0, second.0),
        (true, false) => (first.0, first.0),
        (false, true) => (second.0, second.0),
        (false, false) => (facing_camera(first.0, first.1), facing_camera(second.0, second.1)),
    };
    Planes::Folded(first, second, fold)
}

// A plane, unless it is nearly edge-on to the camera: then the depth along a view ray through it runs off without
// bound (a steep slope rising towards the camera is exactly edge-on), and the sprite faces the camera through the
// middle of the plane instead
fn facing_camera(plane: Plane, centre: Vec3) -> Plane {
    if faces(&plane) {
        return plane;
    }
    Plane {
        normal: TOWARDS_CAMERA,
        distance: dot(TOWARDS_CAMERA, centre),
    }
}

// Whether a plane faces the camera enough to hold a sprite (false for a NaN normal, a degenerate tile)
fn faces(plane: &Plane) -> bool {
    let length = dot(plane.normal, plane.normal).sqrt();
    dot(plane.normal, TOWARDS_CAMERA).abs() >= MIN_FACING * length
}

fn plane_on(image: &Image, rotation: u32) -> (Plane, Vec3) {
    let (min, max) = (image.bounds_min, image.bounds_max);
    let span = |axis: usize| (f64::from(min[axis].min(max[axis])), f64::from(min[axis].max(max[axis])));
    let ((x0, x1), (y0, y1), (z0, z1)) = (span(0), span(1), span(2));
    let centre = world_to_3d((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0, rotation);
    let flat = z1 - z0 <= 2.0;
    let facing = |normal: Vec3, centre: Vec3| {
        (
            Plane {
                normal,
                distance: dot(normal, centre),
            },
            centre,
        )
    };

    // Flat things lie flat
    if flat && (x1 - x0 >= 8.0 || y1 - y0 >= 8.0) {
        let up = Vec3 { x: 0.0, y: 1.0, z: 0.0 };
        return (
            Plane {
                normal: up,
                distance: z1 * HEIGHT_SCALE,
            },
            centre,
        );
    }

    // Walls stand along their side
    if x1 - x0 <= 2.0 && y1 - y0 >= 8.0 {
        return facing(world_to_3d(1.0, 0.0, 0.0, rotation), centre);
    }
    if y1 - y0 <= 2.0 && x1 - x0 >= 8.0 {
        return facing(world_to_3d(0.0, 1.0, 0.0, rotation), centre);
    }

    // Everything else: by the middle of its bounding box
    facing(TOWARDS_CAMERA, centre)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cropped_attachment_does_not_orphan_snow() {
        let ground = Image {
            flags: SURFACE | (3 << COLUMN_SHIFT),
            width: 30,
            height: 32,
            atlas_x: 12,
            padding: [2, 32, 0, 0],
            ..Default::default()
        };
        let overlay = Image {
            flags: ground.flags | OVERLAY,
            ..ground
        };
        let mut images = [ground, Image::default(), overlay, overlay];
        let under = ground_under(&images, 3);
        assert_eq!((under.atlas_x, under.width, under.view_x), (10, 64, -2));
        images[0].flags = SURFACE | (2 << COLUMN_SHIFT);
        assert_eq!(
            ground_under(&images, 3).width,
            0,
            "never borrow another column's ground"
        );
    }

    fn scene(rotation: u32) -> ViewRect {
        ViewRect {
            rotation,
            view_x: 100,
            view_y: 200,
            view_height: 480,
        }
    }

    fn image(min: [i32; 3], max: [i32; 3]) -> Image {
        Image {
            view_x: 110,
            view_y: 230,
            width: 8,
            height: 4,
            bounds_min: min,
            bounds_max: max,
            ..Default::default()
        }
    }

    fn place(placer: &mut Placer, scene: &ViewRect, images: &[Image]) -> Vec<Card> {
        let mut cards = Vec::new();
        placer.place(scene, images, &mut cards);
        cards
    }

    #[test]
    fn view_positions_are_from_the_viewport() {
        let cards = place(&mut Placer::default(), &scene(0), &[image([0, 0, 0], [4, 4, 4])]);
        assert_eq!((cards[0].view_x, cards[0].view_y), (10.0, 30.0));
        assert_eq!((cards[0].width, cards[0].height), (8, 4));
    }

    #[test]
    fn higher_things_are_nearer() {
        let low = image([0, 0, 0], [4, 4, 4]);
        let high = image([0, 0, 40], [4, 4, 44]);
        let cards = place(&mut Placer::default(), &scene(0), &[low, high]);
        assert!(cards[1].depth > cards[0].depth);
        // Facing the camera: depth doesn't change across the card
        assert_eq!((cards[0].depth_step_x, cards[0].depth_step_y), (0.0, 0.0));
    }

    #[test]
    fn flat_things_lie_flat() {
        // Flat ground recedes as the view goes up the screen: nearer one view unit down
        let cards = place(&mut Placer::default(), &scene(0), &[image([0, 0, 8], [31, 31, 8])]);
        assert_eq!(cards[0].depth_step_x, 0.0);
        assert!(cards[0].depth_step_y > 0.0);
    }

    #[test]
    fn walls_turn_with_the_view() {
        let wall = image([0, 0, 0], [1, 16, 16]);
        let a = place(&mut Placer::default(), &scene(0), &[wall]);
        let b = place(&mut Placer::default(), &scene(1), &[wall]);
        assert!(a[0].depth_step_x != 0.0 && b[0].depth_step_x != 0.0);
        assert_ne!(a[0].depth_step_x.signum(), b[0].depth_step_x.signum());
    }

    #[test]
    fn the_ground_follows_the_land() {
        let surface = |height| Image {
            flags: SURFACE,
            corner_heights: [height; 4],
            base_height: height,
            ..image([0, 0, height], [31, 31, height])
        };
        let mut placer = Placer::default();
        place(&mut placer, &scene(0), &[surface(64)]);
        assert_eq!(placer.ground_height, 64.0, "the first scene takes the land's height");
        place(&mut placer, &scene(0), &[surface(164)]);
        assert_eq!(placer.ground_height, 74.0, "then follows a tenth of the way a scene");
        // The surface at the ground's height sits on the screen's surface under the middle of the view
        let at_ground = place(&mut placer, &scene(0), &[surface(74)]);
        let depth_at_middle = at_ground[0].depth + at_ground[0].depth_step_y * 240.0;
        assert!(depth_at_middle.abs() < 1e-3, "{depth_at_middle}");
    }

    // A ground tile's image, with its land heights at its corners
    fn tile(tile_x: i32, tile_y: i32, corner_heights: [i32; 4]) -> Image {
        Image {
            view_x: -90,
            view_y: -40,
            flags: SURFACE,
            tile_x,
            tile_y,
            corner_heights,
            ..image([tile_x, tile_y, 0], [tile_x + 31, tile_y + 31, 0])
        }
    }

    // The depth of the one card of an image that keeps a view point (whole view units), and how many keep it
    fn depth_at(cards: &[Card], image: &Image, view: &ViewRect, x: i32, y: i32) -> (f32, usize) {
        let keeping: Vec<&Card> = cards
            .iter()
            .filter(|card| {
                let [a, b, c] = card.fold.map(i64::from);
                a * i64::from(2 * (x - image.view_x)) + b * i64::from(2 * (y - image.view_y)) + c >= 0
            })
            .collect();
        let card = keeping[0];
        let (x, y) = ((x - view.view_x) as f32, (y - view.view_y) as f32);
        (
            card.depth + card.depth_step_x * x + card.depth_step_y * y,
            keeping.len(),
        )
    }

    // Where a world point is in the view
    fn on_screen(x: i32, y: i32, z: i32, rotation: u32) -> (i32, i32) {
        let (x, y) = rotate(f64::from(x), f64::from(y), rotation);
        ((y - x) as i32, ((x + y) / 2.0) as i32 - z)
    }

    #[test]
    fn tiles_meet_their_neighbours() {
        for rotation in 0..4 {
            let view = scene(rotation);
            // One corner up, folded, beside a flat tile and a slope
            let folded = tile(0, 0, [16, 0, 0, 0]);
            let flat = tile(32, 0, [0; 4]);
            let slope = tile(0, 32, [0, 0, 16, 16]);
            let cards = |image: &Image| place(&mut Placer::default(), &view, &[*image]);
            let (folded_cards, flat_cards, slope_cards) = (cards(&folded), cards(&flat), cards(&slope));
            assert_eq!((folded_cards.len(), flat_cards.len(), slope_cards.len()), (2, 1, 1));
            for along in [2, 10, 16, 22, 30] {
                // The folded tile's edge with the flat one, and the flat one's with the slope
                let (x, y) = on_screen(32, along, 0, rotation);
                let (a, keeping) = depth_at(&folded_cards, &folded, &view, x, y);
                let (b, _) = depth_at(&flat_cards, &flat, &view, x, y);
                assert_eq!(keeping, 1, "one half of the tile keeps each point");
                assert!((a - b).abs() < 1e-3, "rotation {rotation}, {along}: {a} {b}");
                let (x, y) = on_screen(along, 32, 0, rotation);
                let (a, _) = depth_at(&folded_cards, &folded, &view, x, y);
                let (b, _) = depth_at(&slope_cards, &slope, &view, x, y);
                assert!((a - b).abs() < 1e-3, "rotation {rotation}, {along}: {a} {b}");
                // Along the fold (corners 1 to 3) both halves agree
                let (x, y) = on_screen(32 - along, along, 0, rotation);
                let depths: Vec<f32> = folded_cards
                    .iter()
                    .map(|card| {
                        let (x, y) = ((x - view.view_x) as f32, (y - view.view_y) as f32);
                        card.depth + card.depth_step_x * x + card.depth_step_y * y
                    })
                    .collect();
                assert!((depths[0] - depths[1]).abs() < 1e-3, "{depths:?}");
            }
        }
    }

    #[test]
    fn corner_heights_snap_to_land_steps() {
        // Asked for inside the tile, the game's heights fall a little short of its corners'
        assert_eq!(snap_to_step(64 + 15, 64), 80);
        assert_eq!(snap_to_step(64 + 1, 64), 64);
        assert_eq!(snap_to_step(64 + 33, 64), 96);
    }

    #[test]
    fn steep_planes_face_the_camera_instead() {
        // A surface rising one unit across each unit towards the camera is edge-on
        let steep = Image {
            flags: SURFACE,
            corner_heights: [0, 0, 31, 31],
            ..image([0, 0, 0], [31, 31, 0])
        };
        let cards = place(&mut Placer::default(), &scene(0), &[steep]);
        assert!(cards[0].depth_step_x.is_finite() && cards[0].depth_step_y.is_finite());
    }
}
