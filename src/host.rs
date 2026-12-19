//! What every game's adapter shares: the game's painted images to sprites in the atlas (drawn through the game's
//! calls), to cards in 3D, drawn with the camera's eye. Each game's module (`openloco`, `openrct2`) mirrors its own
//! plugin API and hands its frames over through `Game` and `Painted`.

use crate::atlas::{ATLAS_SIZE, Atlas};
use crate::camera::{Camera, Pose};
use crate::demo::Demo;
use crate::geometry::{
    BLEND_SOURCE, BLENDED, COLUMN_SHIFT, Card, Image, OVERLAY, Placer, SURFACE, TILE_CORNERS, ViewRect, on_tile_slope,
    snap_to_step,
};
use crate::reference::{MAX_PUSH, SCREEN_DISTANCE, SCREEN_WIDTH, Scene, Target};
use crate::renderers::Renderers;
use std::collections::HashMap;
use std::ffi::CString;
use std::hash::{BuildHasherDefault, Hasher};
use std::slice;

/// How far a point of the view moves on the screen as the eye moves, as a share of the eye's move: the most is for
/// what comes furthest out of the screen, `MAX_PUSH` in front of it
const MOST_SHIFT: f64 = MAX_PUSH as f64 / (SCREEN_DISTANCE - MAX_PUSH as f64);
/// Pixels past the view's edges the game paints beyond what the eye can reveal, for rounding
const OVERSCAN_SPARE: f64 = 8.0;
/// The fewest paint columns a thread emits
const EMIT_RUN: usize = 16;
/// One in so many ground tiles a frame has its heights from the game, to check those kept for its image, and at most
/// about so many a frame (zoomed out there are hundreds of thousands, each asking the game four times)
const CHECK_SLOPES: i32 = 61;
const MOST_SLOPE_CHECKS: usize = 1024;

/// An image as the game describes it (both APIs' `ImageInfo`)
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpriteInfo {
    pub width: i32,
    pub height: i32,
    pub x_offset: i32,
    pub y_offset: i32,
    pub flags: u32, // IMAGE_BLENDED, IMAGE_BLEND_SOURCE, IMAGE_CHANGES
    pub blend_maps: *const u8,
    pub blend_maps_size: u32,
}

/// The image flags, the same in every game's API
pub(crate) const IMAGE_BLENDED: u32 = 0x1;
pub(crate) const IMAGE_BLEND_SOURCE: u32 = 0x2;
pub(crate) const IMAGE_CHANGES: u32 = 0x4;

/// An image with its mask, at a zoom (0 at full size; zoomed out, for an image at x, y, which only matter within a
/// zoomed pixel)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SpriteAt {
    pub image: u64,
    pub mask: u64,
    pub zoom: u32,
    pub x: i32,
    pub y: i32,
}

// Hashed in two words, not five: zoomed out there are near a million lookups a frame
impl std::hash::Hash for SpriteAt {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.image ^ self.mask.rotate_left(29));
        state.write_u64(
            u64::from(self.zoom) | (u64::from(self.x as u32 & 0xFFFF) << 8) | (u64::from(self.y as u32) << 32),
        );
    }
}

/// The game's calls for sprites and the land
pub(crate) trait Game {
    /// An image as drawn, if it has pixels there
    fn image(&self, at: &SpriteAt) -> Option<SpriteInfo>;
    /// Draws it into zeroed pixels at its top-left
    fn draw(&self, at: &SpriteAt, pixels: *mut u8, pitch: u32);
    fn land_height(&self, x: i32, y: i32) -> i32;
    /// The palette as shown now: 256 RGBA colours
    fn palette(&self) -> Option<[u8; 1024]>;
}

/// An image the game painted
pub(crate) trait Painted {
    /// The image and its mask, as the game's calls take them
    fn image(&self) -> (u64, u64);
    fn position(&self) -> (i32, i32);
    fn bounds(&self) -> ([i32; 3], [i32; 3]);
    /// The ground: its tile and base height
    fn surface(&self) -> Option<(i32, i32, i32)>;
    /// Masked snow attached to a ground sprite
    fn is_snow(&self) -> bool {
        false
    }
}

/// A paint column, in view coordinates, with its images in the order drawn
pub(crate) struct Column<'a, P> {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
    pub images: &'a [P],
}

/// A frame, as every game's API describes it
#[derive(Debug, Clone, Copy)]
pub(crate) struct Frame {
    pub rotation: u32,
    pub zoom: i32,   // a pixel spans 2^zoom view units
    pub view_x: i32, // the top-left pixel's view coordinates
    pub view_y: i32,
    pub viewport_x: i32,
    pub viewport_y: i32,
    pub width: u32,
    pub height: u32,
    pub frame_width: u32,
    pub frame_height: u32,
    pub image_generation: u32,
    pub backing: u8,
    pub time: f64,
}

/// A sprite in the atlas, as the game drew it: at full size, its offsets in view units from the image's position;
/// zoomed out, in that zoom's pixels from the position's
#[derive(Debug, Clone, Copy)]
struct Sprite {
    atlas_x: u16,
    atlas_y: u16,
    width: i32,
    height: i32,
    x_offset: i32,
    y_offset: i32,
    flags: u32, // BLENDED, BLEND_SOURCE
    remap: u32,
    remap_size: u32,
    /// Its pixels change: the frame it was last drawn in
    drawn: Option<u64>,
    /// Where its columns' pixels are in `Renderer::extents` (`width` of them)
    extents: u32,
}

/// The rows a sprite's column of pixels shows anything on: from its first to past its last (`EMPTY` for none)
type Extent = [u16; 2];
const EMPTY: Extent = [u16::MAX, 0];

/// A renderer for one game: everything but the game's API
pub(crate) struct Renderer {
    atlas: Atlas,
    sprites: HashMap<SpriteAt, Option<Sprite>, BuildHasherDefault<FastHasher>>, // None: no pixels there, or no room
    /// Ground through snow, in paint order, keyed by the full sprites' atlas origins
    baked: HashMap<Box<[u32]>, Sprite, BuildHasherDefault<FastHasher>>,
    full: bool, // a sprite found no room: start over next frame
    remaps: Vec<u8>,
    remap_places: HashMap<usize, (u32, u32)>, // the game's maps (by address) → offset and size in remaps
    /// Each sprite's columns' extents, so images are cropped to what shows: zoomed out, most of a sprite is clear
    extents: Vec<Extent>,
    image_generation: Option<u32>,
    frame: u64,
    pub camera: Camera,
    placer: Placer,
    renderers: Renderers,
    images: Vec<Image>,
    /// A ground image's corners' heights from its base (by image and mask), at the rotation: None where the game's
    /// heights differed for it once
    slopes: HashMap<(u64, u64), Option<[i32; 4]>, BuildHasherDefault<FastHasher>>,
    rotation: Option<u32>,
    /// The width of the game's frame (as `Frame`), which the window spans, when it last drew
    frame_width: Option<u32>,
    cards: Vec<Card>,
    /// One in so many ground tiles a frame is checked (`CHECK_SLOPES`, or more for many)
    check_slopes: i32,
    /// How long a frame takes to draw, from the game's update to the plugin's draw done (seconds, smoothed), by zoom
    /// and viewport size; when the game last updated, since the last draw; and when the plugin last drew
    draw_times: HashMap<DrawKey, f64>,
    observed: Option<std::time::Instant>,
    last_drawn: Option<f64>,
    /// Demo capture (`demo`), when the environment asks for it
    demo: Option<Demo>,
    pub error: CString,
}

/// A view's zoom and its viewport's size, which set how long a frame takes to draw
type DrawKey = (i32, u32, u32);

/// The longest a leaned frame may take (seconds, smoothed), the game's painting and the plugin's drawing together, for
/// panning to lean the eye: 60 frames a second. Zoomed fully out the game's painting alone takes longer, and leaning
/// there, slower still, would stutter. And how quickly the smoothing follows.
const LEAN_BUDGET: f64 = 1.0 / 60.0;
const DRAW_SMOOTHING: f64 = 0.25;
/// Drawing again after longer than this (seconds) starts a run of frames, whose first fills the atlas and isn't timed
const DRAW_RUN_GAP: f64 = 0.1;

impl Renderer {
    pub fn new() -> Self {
        Self {
            atlas: Atlas::default(),
            sprites: HashMap::default(),
            baked: HashMap::default(),
            full: false,
            remaps: Vec::new(),
            remap_places: HashMap::new(),
            extents: Vec::new(),
            image_generation: None,
            frame: 0,
            camera: Camera::default(),
            placer: Placer::default(),
            renderers: Renderers::new(),
            images: Vec::new(),
            slopes: HashMap::default(),
            rotation: None,
            frame_width: None,
            cards: Vec::new(),
            check_slopes: CHECK_SLOPES,
            draw_times: HashMap::new(),
            observed: None,
            last_drawn: None,
            demo: Demo::from_env(),
            error: CString::default(),
        }
    }

    /// A draw's outcome for the game: 1 when drawn, else 0 with the reason kept for `error`
    pub fn report(&mut self, result: Result<(), String>) -> u32 {
        match result {
            Ok(()) => {
                self.error = CString::default();
                1
            }
            Err(reason) => {
                self.error = CString::new(reason.replace('\0', " ")).unwrap_or_default();
                0
            }
        }
    }

    /// The main view as it is this frame (None without one), once a frame, before input: pans lean the eye, where the
    /// view at its zoom and size draws fast enough. Returns a rotation held back to make now, or 0.
    pub fn update(&mut self, mut pose: Option<Pose>, mut now: f64) -> i32 {
        if let Some(demo) = &mut self.demo {
            let (seen, rotates) = demo.update(pose, now);
            if demo.playing() {
                (pose, now) = (seen, demo.now());
                if rotates {
                    self.camera.begin_rotation(1, now);
                }
            }
        }
        let key = pose.map(|pose| (pose.zoom, pose.width, pose.height));
        let draws = key.and_then(|key| self.draw_times.get(&key));
        let demo = self.demo.as_ref().is_some_and(Demo::playing);
        self.camera
            .afford_lean(demo || draws.is_none_or(|&seconds| seconds <= LEAN_BUDGET));
        self.camera.observe(pose, now);
        self.observed = Some(std::time::Instant::now());
        self.camera.rotation_due(now)
    }

    /// The player rotates the main view: whether it's held back for `update` (always, while it swings into it; a
    /// demo under way keeps it from ever being made)
    pub fn begin_rotation(&mut self, direction: i32, now: f64) -> bool {
        if direction == 0 || !now.is_finite() {
            return false;
        }
        if !self.demo.as_ref().is_some_and(Demo::playing) {
            self.camera.begin_rotation(direction, now);
        }
        true
    }

    /// Whether to draw the main view: while the eye is away from rest, where the 3D view differs from the 2D frame,
    /// or a demo plays
    pub fn wants_viewport(&self) -> bool {
        !self.camera.at_rest() || self.demo.as_ref().is_some_and(Demo::playing)
    }

    /// How far past a viewport's edges the game should paint, in pixels: as far as anything there can come into view
    /// while the eye is where it can be this frame and the next. Zoomed out, painting is much of a frame, and panning
    /// needs under half of what swinging into a rotation does.
    pub fn overscan(&self, width: u32, height: u32) -> (i32, i32) {
        let frame_width = self.frame_width.unwrap_or(width).max(width);
        let pixels_per_metre = f64::from(frame_width) / SCREEN_WIDTH;
        let (across, up) = self.camera.reach();
        let past = |reach: f64, extent: u32| {
            ((reach * pixels_per_metre * MOST_SHIFT + OVERSCAN_SPARE).ceil()).min(f64::from(extent)) as i32
        };
        (past(across, width), past(up, height))
    }

    // Starts the atlas over, and every sprite with it
    fn start_over(&mut self) {
        self.atlas.clear();
        self.sprites.clear();
        self.baked.clear();
        self.remaps.clear();
        self.remap_places.clear();
        self.extents.clear();
        self.slopes.clear();
        self.full = false;
    }

    // The game's blend maps, kept once each (an identity map when the game has none)
    fn place_maps(&mut self, info: &SpriteInfo) -> (u32, u32) {
        let key = info.blend_maps as usize;
        if let Some(&place) = self.remap_places.get(&key) {
            return place;
        }
        let offset = self.remaps.len() as u32;
        let maps = if info.blend_maps.is_null() || info.blend_maps_size < 256 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(info.blend_maps, info.blend_maps_size as usize / 256 * 256) }
        };
        if maps.is_empty() {
            self.remaps.extend(0..=255u8);
        } else {
            self.remaps.extend_from_slice(maps);
        }
        let place = (offset, self.remaps.len() as u32 - offset);
        self.remap_places.insert(key, place);
        place
    }

    // The sprite for an image at a zoom (0 at full size), drawn by the game the first time, and again each frame
    // for images whose pixels change
    fn sprite(&mut self, game: &impl Game, image: u64, mask: u64, zoom: u32, x: i32, y: i32) -> Option<Sprite> {
        let phase = (1 << zoom) - 1;
        let key = SpriteAt {
            image,
            mask,
            zoom,
            x: x & phase,
            y: y & phase,
        };
        if let Some(&cached) = self.sprites.get(&key) {
            let mut sprite = cached?;
            if sprite.drawn.is_some_and(|drawn| drawn != self.frame) {
                let pixels = self
                    .atlas
                    .redraw(sprite.atlas_x, sprite.atlas_y, sprite.width, sprite.height);
                game.draw(&key, pixels.as_mut_ptr(), ATLAS_SIZE);
                self.measure(&sprite);
                sprite.drawn = Some(self.frame);
                self.sprites.insert(key, Some(sprite));
            }
            return Some(sprite);
        }
        let mut sprite = None;
        if let Some(info) = game.image(&key).filter(|info| {
            info.width > 0 && info.height > 0 && info.width <= i32::from(u16::MAX) && info.height <= i32::from(u16::MAX)
        }) {
            match self.atlas.place(info.width as u16, info.height as u16) {
                Some((atlas_x, atlas_y)) => {
                    let pixels = self.atlas.pixels_at(atlas_x, atlas_y).as_mut_ptr();
                    game.draw(&key, pixels, ATLAS_SIZE);
                    let (flags, (remap, remap_size)) = if info.flags & IMAGE_BLENDED != 0 {
                        let source = if info.flags & IMAGE_BLEND_SOURCE != 0 {
                            BLEND_SOURCE
                        } else {
                            0
                        };
                        (BLENDED | source, self.place_maps(&info))
                    } else {
                        (0, (0, 0))
                    };
                    sprite = Some(Sprite {
                        atlas_x,
                        atlas_y,
                        width: info.width,
                        height: info.height,
                        x_offset: info.x_offset,
                        y_offset: info.y_offset,
                        flags,
                        remap,
                        remap_size,
                        drawn: (info.flags & IMAGE_CHANGES != 0).then_some(self.frame),
                        extents: self.extents.len() as u32,
                    });
                    self.extents.resize(self.extents.len() + info.width as usize, EMPTY);
                    self.measure(sprite.as_ref().unwrap());
                }
                // No room: this frame goes without it, and the next starts over
                None => self.full = true,
            }
        }
        self.sprites.insert(key, sprite);
        sprite
    }

    // Bake whole sprites, never the separately cropped pieces of ground and snow. Every column
    // then samples the same texture, including through the snow mask's transparent pixels.
    fn bake(&mut self, layers: &[Sprite]) -> Option<Sprite> {
        let ground = layers[0];
        let left = layers.iter().map(|s| s.x_offset).min()?;
        let top = layers.iter().map(|s| s.y_offset).min()?;
        let width = layers.iter().map(|s| s.x_offset + s.width).max()? - left;
        let height = layers.iter().map(|s| s.y_offset + s.height).max()? - top;
        let (atlas_x, atlas_y) = self.atlas.place(width.try_into().ok()?, height.try_into().ok()?)?;
        for layer in layers {
            let x = atlas_x + (layer.x_offset - left) as u16;
            let y = atlas_y + (layer.y_offset - top) as u16;
            self.atlas
                .overlay((layer.atlas_x, layer.atlas_y), (x, y), layer.width, layer.height);
        }
        let sprite = Sprite {
            atlas_x,
            atlas_y,
            width,
            height,
            x_offset: left,
            y_offset: top,
            extents: self.extents.len() as u32,
            ..ground
        };
        self.extents.resize(self.extents.len() + width as usize, EMPTY);
        self.measure(&sprite);
        Some(sprite)
    }

    // Snow may have edge blends underneath it. Flatten those too, but never cross a tile,
    // a different sort box or a blend that needs the framebuffer. Leave later attachments alone.
    fn bake_snow<P: Painted>(
        &mut self,
        painted: &[P],
        zoom: u32,
        layers: &mut Vec<Sprite>,
        key: &mut Vec<u32>,
    ) -> Option<Sprite> {
        layers.clear();
        key.clear();
        for p in painted {
            if p.position() != painted[0].position() {
                return None;
            }
            let s = self.sprites.get(&Self::sprite_key(p, zoom))?.as_ref()?;
            if s.flags & BLENDED != 0 || s.drawn.is_some() {
                return None;
            }
            layers.push(*s);
            key.push(u32::from(s.atlas_y) * ATLAS_SIZE + u32::from(s.atlas_x));
        }
        if let Some(sprite) = self.baked.get(key.as_slice()) {
            return Some(*sprite);
        }
        let sprite = self.bake(layers)?;
        self.baked.insert(key.as_slice().into(), sprite);
        Some(sprite)
    }

    // Finds the rows each of a drawn sprite's columns shows anything on
    fn measure(&mut self, sprite: &Sprite) {
        let pixels = self.atlas.pixels();
        let extents = &mut self.extents[sprite.extents as usize..][..sprite.width as usize];
        extents.fill(EMPTY);
        for y in 0..sprite.height as usize {
            let start = (usize::from(sprite.atlas_y) + y) * ATLAS_SIZE as usize + usize::from(sprite.atlas_x);
            for (extent, &index) in extents.iter_mut().zip(&pixels[start..start + sprite.width as usize]) {
                if index != 0 {
                    extent[0] = extent[0].min(y as u16);
                    extent[1] = y as u16 + 1;
                }
            }
        }
    }

    // The key a painted image's sprite is kept by: zoomed out, its position only matters within a zoomed pixel
    fn sprite_key<P: Painted>(painted: &P, zoom: u32) -> SpriteAt {
        let (image, mask) = painted.image();
        let (x, y) = painted.position();
        let phase = (1 << zoom) - 1;
        SpriteAt {
            image,
            mask,
            zoom,
            x: x & phase,
            y: y & phase,
        }
    }

    // What the parallel pass reads
    fn kept(&self) -> Kept<'_> {
        Kept {
            sprites: &self.sprites,
            slopes: &self.slopes,
            extents: &self.extents,
            check_slopes: self.check_slopes,
            frame: self.frame,
        }
    }

    // A painted image, calling the game for its sprite and the land as needed
    fn emit<P: Painted>(
        &mut self,
        game: &impl Game,
        painted: &P,
        column: u32,
        bounds: &Column<P>,
        zoom: u32,
    ) -> Option<Image> {
        let (image_id, mask) = painted.image();
        let (x, y) = painted.position();
        let sprite = self.sprite(game, image_id, mask, zoom, x, y)?;
        let mut image = crop(painted, &sprite, &self.extents, column, bounds, zoom)?;
        if on_tile_slope(&image) {
            for (height, corner) in image.corner_heights.iter_mut().zip(TILE_CORNERS) {
                let asked = game.land_height(image.tile_x + corner[0], image.tile_y + corner[1]);
                *height = snap_to_step(asked, image.base_height);
            }
            // A ground image's corners stand off its base by its slope, which the image shows: kept for the next
            // tiles with it, unless the game's heights ever differ from what was kept
            let offsets = image.corner_heights.map(|height| height - image.base_height);
            let kept = self.slopes.entry(painted.image()).or_insert(Some(offsets));
            if *kept != Some(offsets) {
                *kept = None;
            }
        }
        Some(image)
    }

    /// Draws a frame into pixels (height rows of width, pitch bytes apart). The pointers must be valid; the frame is
    /// checked here.
    pub fn draw<P: Painted + Sync>(
        &mut self,
        game: &impl Game,
        frame: &Frame,
        columns: &[Column<P>],
        pixels: *mut u8,
        pitch: u32,
    ) -> Result<(), String> {
        let Some(demo) = self.demo.as_ref().filter(|demo| demo.playing()) else {
            return self.draw_frame(game, frame, columns, pixels, pitch);
        };
        let frame = Frame {
            time: demo.now(),
            ..*frame
        };
        let in_vr = demo.in_vr();
        self.draw_frame(game, &frame, columns, pixels, pitch)?;
        if in_vr {
            // The frame's scene again, for the headset renderer, every sprite in it
            let scene = Scene {
                atlas: self.atlas.pixels(),
                atlas_changed: 0..crate::atlas::ATLAS_SIZE,
                cards: &self.cards,
                remaps: &self.remaps,
                view_per_pixel: 2f64.powi(frame.zoom),
                sprite_scale: 1 << frame.zoom.max(0),
            };
            if let Some(demo) = &mut self.demo {
                demo.capture_vr(&scene, &target(&frame), game.palette());
            }
            return Ok(());
        }
        let len = (frame.height as usize - 1) * pitch as usize + frame.width as usize;
        let drawn = unsafe { slice::from_raw_parts(pixels, len) };
        if let Some(demo) = &mut self.demo {
            demo.capture(drawn, pitch as usize, frame.width, frame.height, game.palette());
        }
        Ok(())
    }

    fn draw_frame<P: Painted + Sync>(
        &mut self,
        game: &impl Game,
        frame: &Frame,
        columns: &[Column<P>],
        pixels: *mut u8,
        pitch: u32,
    ) -> Result<(), String> {
        if frame.width == 0 || frame.height == 0 || !(-3..=3).contains(&frame.zoom) {
            return Err("an empty viewport".into());
        }
        if frame.frame_width == 0 || frame.frame_height == 0 || !frame.time.is_finite() {
            return Err("an empty frame".into());
        }
        if pixels.is_null() || pitch < frame.width {
            return Err(format!(
                "pixels {pixels:?} with pitch {pitch} for a width of {}",
                frame.width
            ));
        }

        if self.image_generation != Some(frame.image_generation) || self.full || self.atlas.nearly_full() {
            self.start_over();
            self.image_generation = Some(frame.image_generation);
        }
        let started = std::time::Instant::now();
        self.frame += 1;
        self.frame_width = Some(frame.frame_width);

        // Zoomed out, the sprites as the frame draws them at its zoom; zoomed in, full-size ones
        let zoom = frame.zoom.max(0) as u32;
        let view_per_pixel = 2f64.powi(frame.zoom);
        let view_height = (f64::from(frame.height) * view_per_pixel).ceil() as u32;

        // Column by column, each in its own order: the columns never overlap, so this is the frame's own order at
        // every pixel. Zoomed out there are hundreds of thousands, so across threads from what is kept, then on the
        // game's thread whatever needs the game: an empty image holds their place.
        if self.rotation != Some(frame.rotation) {
            self.slopes.clear();
            self.rotation = Some(frame.rotation);
        }
        // Each painted image in its own place (an empty image where it shows nothing): moving them together after
        // was much of the time. Only what can come into sight from where the eye is now: the game paints past the
        // view's edges for wherever it can go.
        let eye = self.camera.eye(frame.time);
        let sight = in_sight(frame, eye);
        let mut images = std::mem::take(&mut self.images);
        let kept = self.kept();
        // Safety: each painted image's place is written
        let pendings = unsafe {
            crate::parallel::runs_into(
                columns,
                &mut images,
                EMIT_RUN,
                |column| column.images.len(),
                |first, columns, at, images| {
                    let (mut pending, mut snow, mut slot) = (Vec::new(), Vec::new(), 0);
                    for (index, column) in columns.iter().enumerate() {
                        let index = (first + index) as u32;
                        let column = &sight.clip(column);
                        if column.left >= column.right || column.top >= column.bottom {
                            for _ in column.images {
                                images[slot].write(Image::default());
                                slot += 1;
                            }
                            continue;
                        }
                        for (n, painted) in column.images.iter().enumerate() {
                            if painted.is_snow() {
                                snow.push(((at + slot) as u32, index, n as u32));
                            }
                            let image = match kept.emit(painted, index, column, zoom) {
                                Ok(Some(image)) => over_ground(column.images, n, image),
                                Ok(None) => Image::default(),
                                Err(()) => {
                                    pending.push(((at + slot) as u32, index, n as u32));
                                    Image::default()
                                }
                            };
                            images[slot].write(image);
                            slot += 1;
                        }
                    }
                    (pending, snow)
                },
            )
        };
        for &(at, column, n) in pendings.iter().flat_map(|(pending, _)| pending) {
            let bounds = &sight.clip(&columns[column as usize]);
            if let Some(image) = self.emit(game, &bounds.images[n as usize], column, bounds, zoom) {
                images[at as usize] = over_ground(bounds.images, n as usize, image);
            }
        }
        let (mut layers, mut key) = (Vec::new(), Vec::new());
        for (at, column, n) in pendings.into_iter().flat_map(|(_, snow)| snow) {
            let bounds = sight.clip(&columns[column as usize]);
            let (at, n) = (at as usize, n as usize);
            let mut first = n;
            while first > 0 && same_surface(&bounds.images[first - 1], &bounds.images[n]) {
                first -= 1;
            }
            let start = at - (n - first);
            let ground = &images[start];
            if first == n || !on_tile_slope(ground) {
                continue;
            }
            if let Some(sprite) = self.bake_snow(&bounds.images[first..=n], zoom, &mut layers, &mut key)
                && let Some(mut image) = crop(&bounds.images[first], &sprite, &self.extents, column, &bounds, zoom)
            {
                image.corner_heights = ground.corner_heights;
                images[start..at].fill(Image::default());
                images[at] = image;
            }
        }
        self.images = images;

        let view = ViewRect {
            rotation: frame.rotation & 3,
            view_x: frame.view_x,
            view_y: frame.view_y,
            view_height,
        };
        self.placer.place(&view, &self.images, &mut self.cards);
        self.check_slopes = CHECK_SLOPES.max((self.placer.grounds() / MOST_SLOPE_CHECKS) as i32);

        let target = target(frame);
        let len = (frame.height as usize - 1) * pitch as usize + frame.width as usize;
        let out = unsafe { slice::from_raw_parts_mut(pixels, len) };
        let atlas_changed = self.atlas.take_changed();
        let scene = Scene {
            atlas: self.atlas.pixels(),
            atlas_changed,
            cards: &self.cards,
            remaps: &self.remaps,
            view_per_pixel,
            sprite_scale: 1 << zoom,
        };
        let representative = self.renderers.draw(&scene, &target, eye, out, pitch as usize);

        // How long it took, past the first frame of a run
        let in_run = self
            .last_drawn
            .is_some_and(|last| (0.0..=DRAW_RUN_GAP).contains(&(frame.time - last)));
        self.last_drawn = Some(frame.time);
        // The whole frame from the game's update, or only the plugin's part without one since the last draw. Timing
        // the renderer not kept (`Renderers`) would say nothing of the frames to come.
        let since = self.observed.take().unwrap_or(started);
        if in_run && representative {
            let seconds = since.elapsed().as_secs_f64();
            let key = (frame.zoom, frame.width, frame.height);
            let smoothed = self.draw_times.entry(key).or_insert(seconds);
            *smoothed += (seconds - *smoothed) * DRAW_SMOOTHING;
        }
        Ok(())
    }
}

/// Where a frame draws
fn target(frame: &Frame) -> Target {
    Target {
        viewport_x: frame.viewport_x,
        viewport_y: frame.viewport_y,
        width: frame.width,
        height: frame.height,
        frame_width: frame.frame_width,
        frame_height: frame.frame_height,
        backing: frame.backing,
    }
}

/// A column's nth image, flagged OVERLAY if drawn over its tile's ground: the games draw what they attach to the ground
/// right after it, as the same tile's in the same box (a tile's other images, as its cliffs, sort before or after it in
/// their own boxes)
fn over_ground<P: Painted>(images: &[P], n: usize, mut image: Image) -> Image {
    if n > 0 && same_surface(&images[n], &images[n - 1]) {
        image.flags |= OVERLAY;
    }
    image
}

fn same_surface<P: Painted>(a: &P, b: &P) -> bool {
    let tile = |p: &P| p.surface().map(|(x, y, _)| (x, y, p.bounds()));
    tile(a).is_some() && tile(a) == tile(b)
}

/// The view units whose images can show on the viewport, seen from an eye: the most a point of the view moves on the
/// screen is for what is pushed the most in or out (`MAX_PUSH`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Sight {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

/// Pixels past the viewport's edges kept in sight, for rounding
const SIGHT_SPARE: f64 = 4.0;

fn in_sight(frame: &Frame, eye: crate::camera::Eye) -> Sight {
    let pixels_per_metre = f64::from(frame.frame_width) / SCREEN_WIDTH;
    let eye_distance = SCREEN_DISTANCE + f64::from(eye.z);
    let view_per_pixel = 2f64.powi(frame.zoom);
    // Along an axis: the viewport's pixels from its edge, the frame's middle and the eye, in pixels. A point at rest
    // at p, pushed by push, is at (p - middle) scale + eye (1 - towards) + middle (`reference::place`), which moves
    // one way as the push grows: the most is at either end.
    let span = |size: u32, middle: f64, eye: f64, view: i32| {
        let rest = |to: f64| {
            [-f64::from(MAX_PUSH), f64::from(MAX_PUSH)].map(|push| {
                let scale = ((SCREEN_DISTANCE + push) * eye_distance) / (SCREEN_DISTANCE * (eye_distance + push));
                let towards = eye_distance / (eye_distance + push);
                (to - middle - eye * (1.0 - towards)) / scale + middle
            })
        };
        let [a, b] = rest(-SIGHT_SPARE);
        let [c, d] = rest(f64::from(size) + SIGHT_SPARE);
        let (from, to) = (a.min(b), c.max(d));
        // In view units, on the zoom's pixels
        let unit = 1i64 << frame.zoom.max(0);
        let from = ((from * view_per_pixel).floor() as i64).div_euclid(unit) * unit;
        let to = ((to * view_per_pixel).ceil() as i64 + unit - 1).div_euclid(unit) * unit;
        let clamp = |v: i64| (v + i64::from(view)).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        (clamp(from), clamp(to))
    };
    let (left, right) = span(
        frame.width,
        f64::from(frame.frame_width) / 2.0 - f64::from(frame.viewport_x),
        f64::from(eye.x) * pixels_per_metre,
        frame.view_x,
    );
    let (top, bottom) = span(
        frame.height,
        f64::from(frame.frame_height) / 2.0 - f64::from(frame.viewport_y),
        f64::from(-eye.y) * pixels_per_metre,
        frame.view_y,
    );
    Sight {
        left,
        top,
        right,
        bottom,
    }
}

impl Sight {
    /// A paint column's part in sight (empty where none is)
    fn clip<'a, P>(&self, column: &Column<'a, P>) -> Column<'a, P> {
        Column {
            left: column.left.max(self.left),
            top: column.top.max(self.top),
            right: column.right.min(self.right),
            bottom: column.bottom.min(self.bottom),
            images: column.images,
        }
    }
}

/// The sprites and slopes kept so far, which the parallel pass reads
struct Kept<'a> {
    sprites: &'a HashMap<SpriteAt, Option<Sprite>, BuildHasherDefault<FastHasher>>,
    slopes: &'a HashMap<(u64, u64), Option<[i32; 4]>, BuildHasherDefault<FastHasher>>,
    extents: &'a [Extent],
    check_slopes: i32,
    frame: u64,
}

impl Kept<'_> {
    // A painted image as the parallel pass makes it, without calling the game: Ok(None) where it shows nothing,
    // Err(()) where its sprite must be drawn first or its land heights asked for, on the game's thread (`emit`)
    fn emit<P: Painted>(&self, painted: &P, column: u32, bounds: &Column<P>, zoom: u32) -> Result<Option<Image>, ()> {
        let Some(&cached) = self.sprites.get(&Renderer::sprite_key(painted, zoom)) else {
            return Err(());
        };
        let Some(sprite) = cached else { return Ok(None) };
        if sprite.drawn.is_some_and(|drawn| drawn != self.frame) {
            return Err(());
        }
        let Some(mut image) = crop(painted, &sprite, self.extents, column, bounds, zoom) else {
            return Ok(None);
        };
        if on_tile_slope(&image) {
            let (tile_x, tile_y) = (image.tile_x, image.tile_y);
            // A few tiles a frame check the heights kept for their image against the game's
            let checked = (tile_x / 32)
                .wrapping_mul(7)
                .wrapping_add(tile_y / 32)
                .wrapping_add(self.frame as i32);
            match self.slopes.get(&painted.image()) {
                Some(Some(offsets)) if checked.rem_euclid(self.check_slopes) != 0 => {
                    for (height, offset) in image.corner_heights.iter_mut().zip(offsets) {
                        *height = image.base_height + offset;
                    }
                }
                _ => return Err(()),
            }
        }
        Ok(Some(image))
    }
}

/// The part of a painted image's sprite in its column that shows anything, which is all the column drew of it,
/// without the land's heights. Zoomed out, in that zoom's pixels, which the columns' bounds fall on.
fn crop<P: Painted>(
    painted: &P,
    sprite: &Sprite,
    extents: &[Extent],
    column: u32,
    bounds: &Column<P>,
    zoom: u32,
) -> Option<Image> {
    let (x, y) = painted.position();
    let (left, top) = ((x >> zoom) + sprite.x_offset, (y >> zoom) + sprite.y_offset);
    let (from, to) = (
        left.max(bounds.left >> zoom),
        (left + sprite.width).min(bounds.right >> zoom),
    );
    if from >= to {
        return None;
    }
    // Only the columns, and rows, with something on them
    let extents = &extents[sprite.extents as usize..][(from - left) as usize..(to - left) as usize];
    let first = extents.iter().position(|e| e[0] < e[1])?;
    let last = extents.iter().rposition(|e| e[0] < e[1])?;
    let (from, to) = (from + first as i32, from + last as i32 + 1);
    let (shows_from, shows_to) = extents[first..=last]
        .iter()
        .fold((u16::MAX, 0), |(a, b), e| (a.min(e[0]), b.max(e[1])));
    let (from_y, to_y) = (
        (top + i32::from(shows_from)).max(bounds.top >> zoom),
        (top + i32::from(shows_to)).min(bounds.bottom >> zoom),
    );
    if from_y >= to_y {
        return None;
    }
    let (bounds_min, bounds_max) = painted.bounds();
    let mut image = Image {
        view_x: from << zoom,
        view_y: from_y << zoom,
        atlas_x: (i32::from(sprite.atlas_x) + from - left) as u16,
        atlas_y: (i32::from(sprite.atlas_y) + from_y - top) as u16,
        width: (to - from) as u16,
        height: (to_y - from_y) as u16,
        bounds_min,
        bounds_max,
        flags: (column << COLUMN_SHIFT) | sprite.flags,
        remap: sprite.remap,
        remap_size: sprite.remap_size,
        ..Image::default()
    };
    if let Some((tile_x, tile_y, base_height)) = painted.surface() {
        image.flags |= SURFACE;
        image.tile_x = tile_x;
        image.tile_y = tile_y;
        image.base_height = base_height;
    }
    Some(image)
}

/// A hasher for the sprites' keys, many thousands of lookups a frame zoomed out: a multiply and rotate a word (as
/// rustc's FxHasher), where the standard one guards against keys chosen to collide, which the game's never are
#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    fn write_u64(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0xF135_7AEA_2E62_A9C5);
    }

    fn write_u32(&mut self, word: u32) {
        self.write_u64(u64::from(word));
    }

    fn write_i32(&mut self, word: i32) {
        self.write_u64(u64::from(word as u32));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Eye;
    use crate::geometry::LAND_STEP;
    use crate::reference::place;

    struct At(i32, i32);

    impl Painted for At {
        fn image(&self) -> (u64, u64) {
            (1, 0)
        }
        fn position(&self) -> (i32, i32) {
            (self.0, self.1)
        }
        fn bounds(&self) -> ([i32; 3], [i32; 3]) {
            ([0; 3], [0; 3])
        }
        fn surface(&self) -> Option<(i32, i32, i32)> {
            None
        }
    }

    #[test]
    fn images_are_cropped_to_what_shows() {
        // A 6×5 sprite showing only columns 2 and 3, on rows 1 to 3 and 2 to 4
        let sprite = Sprite {
            atlas_x: 100,
            atlas_y: 50,
            width: 6,
            height: 5,
            x_offset: -1,
            y_offset: 0,
            flags: 0,
            remap: 0,
            remap_size: 0,
            drawn: None,
            extents: 1,
        };
        let extents = [EMPTY, EMPTY, EMPTY, [1, 3], [2, 5], EMPTY, EMPTY];
        let column = |left, right| Column {
            left,
            top: -100,
            right,
            bottom: 100,
            images: &[] as &[At],
        };
        let image = crop(&At(10, 20), &sprite, &extents, 0, &column(-100, 100), 0).unwrap();
        assert_eq!((image.view_x, image.view_y, image.width, image.height), (11, 21, 2, 4));
        assert_eq!((image.atlas_x, image.atlas_y), (102, 51));
        // Its column takes one of the two
        let image = crop(&At(10, 20), &sprite, &extents, 0, &column(12, 100), 0).unwrap();
        assert_eq!((image.view_x, image.view_y, image.width, image.height), (12, 22, 1, 3));
        assert!(
            crop(&At(10, 20), &sprite, &extents, 0, &column(-100, 11), 0).is_none(),
            "nothing shows there"
        );
    }

    #[test]
    fn whatever_shows_is_in_sight() {
        let frame = Frame {
            rotation: 0,
            zoom: 1,
            view_x: 1000,
            view_y: -400,
            viewport_x: 50,
            viewport_y: 30,
            width: 200,
            height: 100,
            frame_width: 400,
            frame_height: 300,
            image_generation: 0,
            backing: 0,
            time: 0.0,
        };
        for eye in [
            Eye::default(),
            Eye {
                x: 0.3,
                y: -0.2,
                z: 0.0,
            },
            Eye {
                x: -0.75,
                y: 0.2,
                z: 0.0,
            },
        ] {
            let sight = in_sight(&frame, eye);
            let (w, h) = (frame.width as i32 * 2, frame.height as i32 * 2);
            assert!(
                sight.right - sight.left < w + 600 && sight.bottom - sight.top < h + 400,
                "{sight:?}"
            );
            // One-pixel cards across and past the view, sunk, at the surface and come forward as far as they go
            let mut cards = Vec::new();
            for x in (-400..w + 400).step_by(2) {
                for y in [-300, 37, h + 300] {
                    for depth in [-1e7, 0.0, 1e7] {
                        cards.push(Card {
                            view_x: x as f32,
                            view_y: y as f32,
                            depth,
                            width: 1,
                            height: 1,
                            ..Card::default()
                        });
                        cards.push(Card {
                            view_x: y as f32 * 2.0,
                            view_y: x as f32 / 2.0,
                            depth,
                            width: 1,
                            height: 1,
                            ..Card::default()
                        });
                    }
                }
            }
            let atlas = [1u8];
            let scene = Scene {
                atlas: &atlas,
                atlas_changed: 0..0,
                cards: &cards,
                remaps: &[],
                view_per_pixel: 2.0,
                sprite_scale: 2,
            };
            let target = Target {
                viewport_x: frame.viewport_x,
                viewport_y: frame.viewport_y,
                width: frame.width,
                height: frame.height,
                frame_width: frame.frame_width,
                frame_height: frame.frame_height,
                backing: 0,
            };
            let mut placed = Vec::new();
            place(&scene, &target, eye, &mut placed);
            let mut shown = 0;
            for p in placed.iter().filter(|p| p.shows()) {
                let card = &cards[p.card];
                let (x, y) = (card.view_x as i32 + frame.view_x, card.view_y as i32 + frame.view_y);
                assert!(
                    (sight.left..sight.right).contains(&x) && (sight.top..sight.bottom).contains(&y),
                    "{eye:?} {x} {y} {sight:?}"
                );
                shown += 1;
            }
            assert!(shown > 100);
        }
    }

    /// Hilly ground, as the games paint it: tiles' corners are land steps apart, at most one step along an edge
    struct Land;

    const EDGES: [[i32; 2]; 4] = [[0, 0], [32, 0], [32, 32], [0, 32]];

    impl Land {
        /// The height of a corner of the tile grid
        fn height(cx: i32, cy: i32) -> i32 {
            let hill = |hx: i32, hy: i32, r: i32| (r - (cx - hx).abs() - (cy - hy).abs()).max(0);
            let peaks = (-3..3).flat_map(|i| (-3..3).map(move |j| (i, j)));
            LAND_STEP
                * peaks
                    .map(|(i, j)| hill(i * 9 + j * 2, j * 8 + i, 3 + (i + j).rem_euclid(3)))
                    .max()
                    .unwrap()
        }

        /// A tile's ground image: its corners' heights off its base, a byte each
        fn tile(tx: i32, ty: i32) -> Tile {
            let heights = EDGES.map(|e| Self::height(tx + e[0] / 32, ty + e[1] / 32));
            let base = *heights.iter().min().unwrap();
            let offsets = heights.map(|h| h - base);
            let image = offsets
                .iter()
                .enumerate()
                .map(|(i, &o)| (o as u64) << (8 * i))
                .sum::<u64>()
                | 1 << 40;
            Tile {
                x: tx * 32,
                y: ty * 32,
                base,
                image,
            }
        }
    }

    // A tile's corners on the screen (doubled, so whole), from its top corner at its base, and whether a doubled point
    // is on it: each of its two triangles (folded where the game folds it) takes the points on its edges on one side
    // only, so neighbouring tiles' pixels never overlap or leave gaps
    fn on_tile(image: u64, x: i64, y: i64) -> bool {
        let offsets: [i64; 4] = std::array::from_fn(|i| ((image >> (8 * i)) & 0xFF) as i64);
        let c: [(i64, i64); 4] = std::array::from_fn(|i| {
            let [ex, ey] = EDGES[i].map(i64::from);
            (2 * (ey - ex), ex + ey - 2 * offsets[i])
        });
        let level = |d: usize| ((offsets[d] - offsets[d + 2]).abs(), offsets[d] + offsets[d + 2]);
        let d = if level(1) < level(0) { 1 } else { 0 };
        let triangle = |a: usize, b: usize, e: usize| {
            let (mut a, mut b, e) = (c[a], c[b], c[e]);
            let area = (b.0 - a.0) * (e.1 - a.1) - (b.1 - a.1) * (e.0 - a.0);
            if area < 0 {
                std::mem::swap(&mut a, &mut b);
            }
            area != 0
                && [(a, b), (b, e), (e, a)].iter().all(|&(p, q)| {
                    let side = (q.0 - p.0) * (y - p.1) - (q.1 - p.1) * (x - p.0);
                    side > 0 || (side == 0 && (q.1 > p.1 || (q.1 == p.1 && q.0 < p.0)))
                })
        };
        triangle(d, d + 1, d + 2) || triangle(d, d + 2, (d + 3) % 4)
    }

    // The sprite's box from its position: its top and height
    fn tile_box(image: u64) -> (i32, i32) {
        let ys = (0..4).map(|i| {
            let [ex, ey] = EDGES[i];
            (ex + ey) / 2 - ((image >> (8 * i)) & 0xFF) as i32
        });
        let (top, bottom) = ys.fold((i32::MAX, i32::MIN), |(a, b), y| (a.min(y), b.max(y)));
        (top, bottom - top)
    }

    impl Game for Land {
        fn image(&self, at: &SpriteAt) -> Option<SpriteInfo> {
            let (top, height) = tile_box(at.image & !OVERLAYS);
            Some(SpriteInfo {
                width: 64 >> at.zoom,
                height: (height + (1 << at.zoom) - 1) >> at.zoom,
                x_offset: -32 >> at.zoom,
                y_offset: top >> at.zoom,
                flags: 0,
                blend_maps: std::ptr::null(),
                blend_maps_size: 0,
            })
        }
        fn draw(&self, at: &SpriteAt, pixels: *mut u8, pitch: u32) {
            let info = self.image(at).unwrap();
            let (top, _) = tile_box(at.image & !OVERLAYS);
            for row in 0..info.height {
                for column in 0..info.width {
                    // Zoomed out, every so many pixels of the full-size sprite
                    let (x, y) = (-32 + (column << at.zoom), top + (row << at.zoom));
                    if on_tile(at.image & !OVERLAYS, 2 * i64::from(x) + 1, 2 * i64::from(y) + 1) {
                        // Overlays: a checkerboard, or snow over all the tile, or a checkerboard on its right
                        let dusted = (3 * x + y).rem_euclid(7) < 3;
                        let index = match at.image & OVERLAYS {
                            0 => 5,
                            SNOW_IMAGE => 8,
                            DUSTING | PREBAKED if dusted => 8,
                            DUSTING => continue,
                            PREBAKED if (x + y).rem_euclid(2) != 0 => 5,
                            CLIFF_IMAGE if y < top + 2 => 3,
                            CLIFF_IMAGE => continue,
                            PATCHY_IMAGE if x < 0 || (x + y).rem_euclid(2) != 0 => continue,
                            _ if (x + y).rem_euclid(2) == 0 => 7,
                            _ => continue,
                        };
                        unsafe { *pixels.add((row as u32 * pitch + column as u32) as usize) = index };
                    }
                }
            }
        }
        fn land_height(&self, x: i32, y: i32) -> i32 {
            Self::height((x + 16).div_euclid(32), (y + 16).div_euclid(32))
        }
        fn palette(&self) -> Option<[u8; 1024]> {
            None
        }
    }

    /// A tile's image with this is an overlay drawn over its ground (`Land::draw`)
    const OVERLAY_IMAGE: u64 = 1 << 41;
    /// A tile's image with this is snow over all its ground
    const SNOW_IMAGE: u64 = 1 << 42;
    /// A tile's image with this is a checkerboard on its right only, a sprite cropped apart from its ground's
    const PATCHY_IMAGE: u64 = 1 << 43;
    /// A tile's image with this is another of its images in its own box, sorted before its ground (as a cliff): a sliver
    /// of the tile's top
    const CLIFF_IMAGE: u64 = 1 << 44;
    const DUSTING: u64 = 1 << 45;
    // Ground, a checkerboard edge blend and irregular snow, drawn as a single sprite by the game
    const PREBAKED: u64 = 1 << 46;
    const OVERLAYS: u64 = OVERLAY_IMAGE | SNOW_IMAGE | PATCHY_IMAGE | CLIFF_IMAGE | DUSTING | PREBAKED;

    #[derive(Clone, Copy)]
    struct Tile {
        x: i32,
        y: i32,
        base: i32,
        image: u64,
    }

    impl Painted for &Tile {
        fn image(&self) -> (u64, u64) {
            (self.image, 0)
        }
        fn position(&self) -> (i32, i32) {
            (self.y - self.x, (self.x + self.y) / 2 - self.base)
        }
        fn bounds(&self) -> ([i32; 3], [i32; 3]) {
            if self.image & CLIFF_IMAGE != 0 {
                return (
                    [self.x, self.y + 31, self.base - 16],
                    [self.x + 31, self.y + 31, self.base],
                );
            }
            ([self.x, self.y, self.base], [self.x + 31, self.y + 31, self.base])
        }
        fn surface(&self) -> Option<(i32, i32, i32)> {
            Some((self.x, self.y, self.base))
        }
        fn is_snow(&self) -> bool {
            self.image & (SNOW_IMAGE | DUSTING) != 0
        }
    }

    /// Paint columns of hilly ground tiles past every edge of a 320×200 view at a zoom, cut as the games cut them, back
    /// to front (each tile's overlay, if any, right after it), drawn through a rotation's swing
    fn swing(tiles: &[Tile], zoom: i32, mut check: impl FnMut(&[u8], f64)) {
        let unit = 1 << zoom;
        let (width, height) = (320u32, 200u32);
        let (view_x, view_y) = (-160 * unit, -100 * unit);
        let lists: Vec<(i32, Vec<&Tile>)> = (-12..22)
            .map(|n| {
                let left = view_x + n * 32 * unit;
                let on = |tile: &&Tile| {
                    (tile.y - tile.x - 32..tile.y - tile.x + 32).contains(&left)
                        || (left..left + 32 * unit).contains(&(tile.y - tile.x - 32))
                };
                (left, tiles.iter().filter(on).collect())
            })
            .collect();
        let columns: Vec<Column<&Tile>> = lists
            .iter()
            .map(|(left, images)| Column {
                left: *left,
                top: view_y - 300 * unit,
                right: left + 32 * unit,
                bottom: view_y + 500 * unit,
                images,
            })
            .collect();
        let mut renderer = Renderer::new();
        renderer.camera.begin_rotation(1, 0.0);
        for step in 0..24 {
            let time = f64::from(step) * 0.016;
            renderer.camera.rotation_due(time);
            let frame = Frame {
                rotation: 0,
                zoom,
                view_x,
                view_y,
                viewport_x: 0,
                viewport_y: 0,
                width,
                height,
                frame_width: width,
                frame_height: height,
                image_generation: 0,
                backing: 9,
                time,
            };
            let mut pixels = vec![0u8; (width * height) as usize];
            renderer
                .draw(&Land, &frame, &columns, pixels.as_mut_ptr(), width)
                .unwrap();
            check(&pixels, time);
        }
    }

    /// Hilly ground tiles, each with these overlays drawn over it in turn (a cliff before it)
    fn hills(overlays: &[u64]) -> Vec<Tile> {
        let mut tiles: Vec<Tile> = (-40..40)
            .flat_map(|tx| (-40..40).map(move |ty| Land::tile(tx, ty)))
            .flat_map(|tile| {
                let with = move |overlay: u64| Tile {
                    image: tile.image | overlay,
                    ..tile
                };
                let (before, after): (Vec<u64>, Vec<u64>) =
                    overlays.iter().partition(|&&overlay| overlay == CLIFF_IMAGE);
                before
                    .into_iter()
                    .map(with)
                    .chain(std::iter::once(tile))
                    .chain(after.into_iter().map(with))
            })
            .collect();
        tiles.sort_by_key(|tile| tile.x + tile.y);
        tiles
    }

    #[test]
    fn swinging_leaves_no_seams_in_the_ground() {
        let tiles = hills(&[]);
        for zoom in [0, 2] {
            // Through a rotation's swing, the ground covers every pixel of the view
            swing(&tiles, zoom, |pixels, time| {
                let seams = pixels.iter().filter(|&&index| index != 5).count();
                assert_eq!(seams, 0, "zoom {zoom}, {time} s into the swing");
            });
        }
    }

    #[test]
    fn swinging_leaves_no_seams_in_snow() {
        // Snow over every tile (as the game draws it over the ground) and a checkerboard over that: through a
        // rotation's swing the snow covers the ground everywhere the checkerboard doesn't
        let tiles = hills(&[SNOW_IMAGE, OVERLAY_IMAGE]);
        for zoom in [0, 2] {
            swing(&tiles, zoom, |pixels, time| {
                let seams = pixels.iter().filter(|&&index| index != 7 && index != 8).count();
                assert_eq!(seams, 0, "zoom {zoom}, {time} s into the swing");
            });
        }
    }

    #[test]
    fn masked_snow_moves_exactly_like_a_single_ground_sprite() {
        let layers = hills(&[OVERLAY_IMAGE, DUSTING]);
        let mut single = hills(&[]);
        for tile in &mut single {
            tile.image |= PREBAKED;
        }
        for zoom in [0, 1, 2] {
            let mut expected = Vec::new();
            swing(&single, zoom, |pixels, _| expected.push(pixels.to_vec()));
            let mut frames = expected.into_iter();
            swing(&layers, zoom, |pixels, time| {
                let ground = frames.next().unwrap();
                let differences = pixels.iter().zip(ground).filter(|(a, b)| **a != *b).count();
                assert_eq!(differences, 0, "zoom {zoom}, {time} s into the swing");
            });
        }
    }

    #[test]
    fn dithering_holds_where_tiles_meet() {
        // A checkerboard over every tile, as half-snow tiles: through the swing, where tiles and columns meet too, no
        // pixel of the checkerboard's holes at rest shows it (which crawled along the tiles' edges) and hardly any of
        // the rest misses it (single pixels where tiles' corners and columns meet)
        let tiles = hills(&[OVERLAY_IMAGE]);
        let mut parity = None;
        swing(&tiles, 0, |pixels, time| {
            let on = |i: usize| (i % 320 + i / 320) % 2;
            let parity = *parity.get_or_insert_with(|| on(pixels.iter().position(|&index| index == 7).unwrap()));
            let (mut doubled, mut missed) = (0, 0);
            for (i, &index) in pixels.iter().enumerate() {
                match (on(i) == parity, index == 7) {
                    (false, true) => doubled += 1,
                    (true, false) => missed += 1,
                    _ => {}
                }
            }
            assert_eq!(doubled, 0, "{time} s into the swing");
            assert!(missed < 100, "{time} s into the swing: {missed} missed");
        });
    }

    #[test]
    fn patchy_dithering_holds_through_a_swing() {
        // As the game's part-snow: a dithered overlay over part of its tile, so cropped apart from its ground, which
        // the tile's cliff before it isn't
        let tiles = hills(&[CLIFF_IMAGE, PATCHY_IMAGE]);
        for zoom in [0, 1] {
            let mut shares = Vec::new();
            swing(&tiles, zoom, |pixels, _| {
                let dithered = pixels.iter().filter(|&&index| index == 7).count();
                shares.push(dithered as f64 / pixels.len() as f64);
            });
            for (step, share) in shares.iter().enumerate() {
                assert!(
                    (share - shares[0]).abs() < 0.02,
                    "zoom {zoom} step {step}: {share} at rest {}",
                    shares[0]
                );
            }
        }
    }

    #[test]
    fn dithering_over_sloped_ground_holds_through_a_swing() {
        // A checkerboard over every tile, as the game's masked edge blends dither: about half its pixels show, at rest
        // and through the swing, not filled in where pixel centres pass near its holes' edges
        let tiles = hills(&[OVERLAY_IMAGE]);
        let mut shares = Vec::new();
        swing(&tiles, 0, |pixels, time| {
            let dithered = pixels.iter().filter(|&&index| index == 7).count();
            shares.push(dithered as f64 / pixels.len() as f64);
            // Nor does it shimmer: it stays a checkerboard (where it isn't kept to the pixels' own, a few percent of it
            // clumped, across tiles and columns as they shifted apart)
            let clumped = pixels.windows(2).filter(|pair| pair == &[7, 7]).count();
            let clumped = clumped as f64 / pixels.len() as f64;
            assert!(
                clumped < 0.003,
                "{time} s into the swing: {clumped} of the pixels clumped"
            );
        });
        assert!((shares[0] - 0.5).abs() < 0.02, "at rest {}", shares[0]);
        for (step, share) in shares.iter().enumerate() {
            assert!((share - 0.5).abs() < 0.02, "step {step}: {share}");
        }
    }
}
