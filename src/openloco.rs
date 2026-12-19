//! CS3D Renderer as an OpenLoco renderer plugin (`vendor/openloco/RendererPluginApi.h`, OpenLoco's API). The game
//! hands over what it painted; this draws the sprites into the atlas through the game's calls, places the images in
//! 3D, swings the camera through rotations and draws the view.

use crate::camera::Pose;
use crate::host::{self, Game, IMAGE_BLEND_SOURCE, IMAGE_BLENDED, Painted, Renderer, SpriteAt, SpriteInfo};
use std::ffi::{c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;

// ---------- The API, mirrored: keep identical to RendererPluginApi.h ----------

pub const API_VERSION: u32 = 1;
const PAINTED_SURFACE: u32 = 0x1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ImageInfo {
    pub width: i16,
    pub height: i16,
    pub x_offset: i16,
    pub y_offset: i16,
    pub flags: u32,
    pub blend_maps: *const u8,
    pub blend_maps_size: u32,
}

impl Default for ImageInfo {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            x_offset: 0,
            y_offset: 0,
            flags: 0,
            blend_maps: std::ptr::null(),
            blend_maps_size: 0,
        }
    }
}

// Calls the game may not have are None
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Host {
    pub struct_size: u32,
    pub get_image: Option<unsafe extern "C" fn(u32, u32, u32, i32, i32, *mut ImageInfo) -> u32>,
    pub draw_image: Option<unsafe extern "C" fn(u32, u32, u32, i32, i32, *mut u8, u32)>,
    pub get_land_height: Option<unsafe extern "C" fn(i32, i32) -> i32>,
    pub get_option_choice: Option<crate::options::Source>,
    pub get_palette: Option<unsafe extern "C" fn(*mut u8)>,
}

/// The host, or None when the game's struct is short or lacks the calls every frame needs
fn read_host(host: &Host) -> Option<Host> {
    let host = ((host.struct_size as usize) >= size_of::<Host>()).then_some(*host)?;
    (host.get_image.is_some() && host.draw_image.is_some() && host.get_land_height.is_some()).then_some(host)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PaintedImage {
    pub image: u32,
    pub mask: u32,
    pub x: i32,
    pub y: i32,
    pub bounds_min: [i32; 3],
    pub bounds_max: [i32; 3],
    pub flags: u32,
    pub tile_x: i32,
    pub tile_y: i32,
    pub base_height: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Column {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
    pub images: *const PaintedImage,
    pub image_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct View {
    pub struct_size: u32,
    pub rotation: u32,
    pub zoom: i32,
    pub view_x: i32,
    pub view_y: i32,
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    pub struct_size: u32,
    pub view: *const View,
    pub columns: *const Column,
    pub column_count: u32,
    pub viewport_x: i32,
    pub viewport_y: i32,
    pub frame_width: u32,
    pub frame_height: u32,
    pub image_generation: u32,
    pub backing: u32,
}

#[repr(C)]
pub struct Plugin {
    pub struct_size: u32,
    pub id: *const c_char,
    pub name: *const c_char,
    pub options: *const crate::options::Option,
    pub option_count: u32,
    pub create: unsafe extern "C" fn(*const Host) -> *mut c_void,
    pub destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    pub update: unsafe extern "C" fn(*mut c_void, *const View, f64) -> i32,
    pub begin_rotation: unsafe extern "C" fn(*mut c_void, i32, f64) -> u32,
    pub wants_viewport: unsafe extern "C" fn(*mut c_void) -> u32,
    pub get_overscan: unsafe extern "C" fn(*mut c_void, u32, u32, *mut i32, *mut i32),
    pub draw_viewport: unsafe extern "C" fn(*mut c_void, *const Frame, *mut u8, u32, f64) -> u32,
    pub last_error: unsafe extern "C" fn(*mut c_void) -> *const c_char,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<ImageInfo>() == 32);
    assert!(size_of::<Host>() == 48);
    assert!(size_of::<PaintedImage>() == 56);
    assert!(size_of::<Column>() == 32);
    assert!(size_of::<Frame>() == 56);
    assert!(size_of::<View>() == 28);
    assert!(size_of::<Plugin>() == 104);
};

// The struct only points at static, immutable data
unsafe impl Sync for Plugin {}

static PLUGIN: Plugin = Plugin {
    struct_size: size_of::<Plugin>() as u32,
    id: crate::PLUGIN_ID.as_ptr(),
    name: crate::PLUGIN_NAME.as_ptr(),
    options: crate::options::OPTIONS.as_ptr(),
    option_count: crate::options::OPTIONS.len() as u32,
    create,
    destroy,
    update,
    begin_rotation,
    wants_viewport,
    get_overscan,
    draw_viewport,
    last_error,
};

/// The one symbol OpenLoco looks for
#[unsafe(no_mangle)]
pub extern "C" fn openloco_renderer_plugin(api_version: u32) -> *const Plugin {
    if api_version != API_VERSION {
        return std::ptr::null();
    }
    &PLUGIN
}

// ---------- The game, as the shared renderer sees it ----------

impl Game for Host {
    fn image(&self, at: &SpriteAt) -> Option<SpriteInfo> {
        let SpriteAt { zoom, x, y, .. } = *at;
        let (image, mask) = (at.image as u32, at.mask as u32);
        let mut info = ImageInfo::default();
        let found = self
            .get_image
            .map_or(0, |get| unsafe { get(image, mask, zoom, x, y, &mut info) });
        (found != 0).then_some(SpriteInfo {
            width: i32::from(info.width),
            height: i32::from(info.height),
            x_offset: i32::from(info.x_offset),
            y_offset: i32::from(info.y_offset),
            flags: info.flags & (IMAGE_BLENDED | IMAGE_BLEND_SOURCE),
            blend_maps: info.blend_maps,
            blend_maps_size: info.blend_maps_size,
        })
    }

    fn draw(&self, at: &SpriteAt, pixels: *mut u8, pitch: u32) {
        let SpriteAt { zoom, x, y, .. } = *at;
        let (image, mask) = (at.image as u32, at.mask as u32);
        if let Some(draw) = self.draw_image {
            unsafe { draw(image, mask, zoom, x, y, pixels, pitch) }
        }
    }

    fn land_height(&self, x: i32, y: i32) -> i32 {
        self.get_land_height.map_or(0, |height| unsafe { height(x, y) })
    }

    fn palette(&self) -> Option<[u8; 1024]> {
        let get = self.get_palette?;
        let mut palette = [0; 1024];
        unsafe { get(palette.as_mut_ptr()) };
        Some(palette)
    }
}

impl Painted for PaintedImage {
    fn image(&self) -> (u64, u64) {
        (u64::from(self.image), u64::from(self.mask))
    }
    fn position(&self) -> (i32, i32) {
        (self.x, self.y)
    }
    fn bounds(&self) -> ([i32; 3], [i32; 3]) {
        (self.bounds_min, self.bounds_max)
    }
    fn surface(&self) -> Option<(i32, i32, i32)> {
        (self.flags & PAINTED_SURFACE != 0).then_some((self.tile_x, self.tile_y, self.base_height))
    }
    fn is_snow(&self) -> bool {
        // OpenLoco ImageIds::snowMaskCoverage1Slope0 through snowMaskCoverage4Slope18.
        // Full coverage is already a ground sprite. The snow object's own image IDs vary.
        self.flags & PAINTED_SURFACE != 0 && (3822..=3897).contains(&self.mask)
    }
}

struct Instance {
    host: Host,
    renderer: Renderer,
}

impl Instance {
    fn draw(&mut self, frame: &Frame, pixels: *mut u8, pitch: u32, now: f64) -> Result<(), String> {
        if (frame.struct_size as usize) < size_of::<Frame>() {
            return Err(format!("frame struct_size {} is too small", frame.struct_size));
        }
        let Some(view) = (unsafe { frame.view.as_ref() }) else {
            return Err("view is NULL".into());
        };
        if (view.struct_size as usize) < size_of::<View>() {
            return Err(format!("view struct_size {} is too small", view.struct_size));
        }
        let columns = match frame.column_count {
            0 => &[][..],
            _ if frame.columns.is_null() => return Err("columns is NULL".into()),
            count => unsafe { slice::from_raw_parts(frame.columns, count as usize) },
        };
        let mut shared_columns = Vec::with_capacity(columns.len());
        for (index, column) in columns.iter().enumerate() {
            let images = match column.image_count {
                0 => &[],
                _ if column.images.is_null() => return Err(format!("column {index}'s images is NULL")),
                count => unsafe { slice::from_raw_parts(column.images, count as usize) },
            };
            shared_columns.push(host::Column {
                left: column.left,
                top: column.top,
                right: column.right,
                bottom: column.bottom,
                images,
            });
        }
        let shared = host::Frame {
            rotation: view.rotation,
            zoom: view.zoom,
            view_x: view.view_x,
            view_y: view.view_y,
            viewport_x: frame.viewport_x,
            viewport_y: frame.viewport_y,
            width: view.width,
            height: view.height,
            frame_width: frame.frame_width,
            frame_height: frame.frame_height,
            image_generation: frame.image_generation,
            backing: frame.backing.min(255) as u8,
            time: now,
        };
        self.renderer.draw(&self.host, &shared, &shared_columns, pixels, pitch)
    }
}

// ---------- Entry points: never unwind into the game ----------

fn instance<'a>(renderer: *mut c_void) -> Option<&'a mut Instance> {
    unsafe { renderer.cast::<Instance>().as_mut() }
}

unsafe extern "C" fn create(host: *const Host) -> *mut c_void {
    let Some(host) = (unsafe { host.as_ref() }).and_then(read_host) else {
        return std::ptr::null_mut();
    };
    crate::options::set_source(host.get_option_choice);
    let instance = Instance {
        host,
        renderer: Renderer::new(),
    };
    Box::into_raw(Box::new(instance)).cast()
}

unsafe extern "C" fn destroy(renderer: *mut c_void) -> i32 {
    if renderer.is_null() {
        return 0;
    }
    let mut instance = unsafe { Box::from_raw(renderer.cast::<Instance>()) };
    crate::options::set_source(None);
    instance.renderer.camera.flush_rotation()
}

unsafe extern "C" fn update(this: *mut c_void, view: *const View, now: f64) -> i32 {
    let Some(instance) = instance(this) else { return 0 };
    if !now.is_finite() {
        return 0;
    }
    // A view from a game whose struct is too short counts as none
    let pose = unsafe { view.as_ref() }
        .filter(|view| view.struct_size as usize >= size_of::<View>())
        .map(|view| Pose {
            rotation: view.rotation & 3,
            zoom: view.zoom,
            view_x: view.view_x,
            view_y: view.view_y,
            width: view.width,
            height: view.height,
        });
    instance.renderer.update(pose, now)
}

unsafe extern "C" fn begin_rotation(this: *mut c_void, direction: i32, now: f64) -> u32 {
    instance(this).map_or(0, |instance| {
        u32::from(instance.renderer.begin_rotation(direction, now))
    })
}

unsafe extern "C" fn wants_viewport(this: *mut c_void) -> u32 {
    instance(this).map_or(0, |instance| u32::from(instance.renderer.wants_viewport()))
}

unsafe extern "C" fn get_overscan(this: *mut c_void, width: u32, height: u32, x: *mut i32, y: *mut i32) {
    let Some(instance) = instance(this) else { return };
    let (overscan_x, overscan_y) = instance.renderer.overscan(width, height);
    if let Some(x) = unsafe { x.as_mut() } {
        *x = overscan_x;
    }
    if let Some(y) = unsafe { y.as_mut() } {
        *y = overscan_y;
    }
}

unsafe extern "C" fn draw_viewport(
    this: *mut c_void,
    frame: *const Frame,
    pixels: *mut u8,
    pitch: u32,
    now: f64,
) -> u32 {
    let Some(instance) = instance(this) else {
        return 0;
    };
    let result = catch_unwind(AssertUnwindSafe(|| match unsafe { frame.as_ref() } {
        Some(frame) if now.is_finite() => instance.draw(frame, pixels, pitch, now),
        Some(_) => Err("now isn't finite".into()),
        None => Err("frame is NULL".into()),
    }))
    .unwrap_or_else(|_| Err("the renderer panicked".into()));
    instance.renderer.report(result)
}

unsafe extern "C" fn last_error(this: *mut c_void) -> *const c_char {
    instance(this).map_or(c"no renderer".as_ptr(), |instance| instance.renderer.error.as_ptr())
}
