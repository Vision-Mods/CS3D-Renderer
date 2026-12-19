//! Demo capture, for `scripts/demo`. With `CS3D_RENDERER_DEMO` naming a folder, once the main view has been up a few
//! seconds (`CS3D_RENDERER_DEMO_DELAY`, else 4) the plugin plays three scripted camera moves and saves every frame of
//! each, the middle of the view (`CS3D_RENDERER_DEMO_SIZE`, else 960x540), as `rotate/`, `lean/` and `vr/` PPMs, then
//! writes `done`:
//! - rotate: four clockwise rotations, a pause after each, back to where it started
//! - lean: the eye leans as panning would lean it, there and back, with the view held still so only the depth moves
//! - vr: the headset renderer (`headset`) as a headset wearer sees the window, walking around it from its left to its
//!   right and back, looking at the middle of the view: the window as it really is, 2 metres across with the eye 2.5
//!   away, its middle shown (the rest cut away) and magnified so that face on it is the game's pixels
//!
//! It runs on its own clock, a 60th of a second a frame, so however long the game takes to draw them the frames play
//! back smoothly, and all loop seamlessly. Player rotations wait until it's done.

use crate::camera::{Eye, Pose};
use crate::gpu::Gpu;
use crate::headset::{EyeTarget, HeadsetRenderer};
use crate::reference::{SCREEN_DISTANCE, SCREEN_WIDTH, Scene, Target};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

/// Frames a second of the demo's clock
pub const FPS: u32 = 60;
/// Rotate: the first rotation after so many frames, then one every so many, four in all
const FIRST_ROTATION: u64 = 30;
const ROTATION_EVERY: u64 = 75;
const ROTATIONS: u64 = 4;
/// Lean: how fast the view seems to pan (view widths and heights a second), from when to when (seconds), there and
/// back, and the whole (time to spring back)
const LEAN_PAN: [f64; 2] = [0.8, 0.5];
const LEAN_THERE: (f64, f64) = (0.5, 1.5);
const LEAN_BACK: (f64, f64) = (2.8, 3.8);
const LEAN_SECONDS: f64 = 5.4;
/// VR: the most the wearer stands to either side of the window (radians about its middle), and the time from the
/// left to the right and back (seconds)
const VR_ANGLE: f64 = 0.5;
const VR_SECONDS: f64 = 6.0;
/// VR: how much of the shot the window's part fills across face on, the samples a pixel takes on each axis, and the
/// room behind the window (sRGB)
const VR_FILL: f64 = 0.7;
const VR_SAMPLES: u32 = 3;
const VR_ROOM: [u8; 3] = [28, 28, 30];
/// Frames waiting to be written, at most
const QUEUE: usize = 120;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Rotate,
    Lean,
    Vr,
}

impl Phase {
    fn name(self) -> &'static str {
        match self {
            Phase::Rotate => "rotate",
            Phase::Lean => "lean",
            Phase::Vr => "vr",
        }
    }

    fn frames(self) -> u64 {
        match self {
            Phase::Rotate => FIRST_ROTATION + ROTATION_EVERY * ROTATIONS,
            Phase::Lean => (LEAN_SECONDS * f64::from(FPS)).round() as u64,
            Phase::Vr => (VR_SECONDS * f64::from(FPS)).round() as u64,
        }
    }
}

/// A captured frame for the writer: where, its size and its pixels
struct Shot {
    path: PathBuf,
    width: u32,
    height: u32,
    pixels: Pixels,
}

enum Pixels {
    /// Palette indices and the palette (RGBA)
    Indexed(Vec<u8>, Box<[u8; 1024]>),
    Rgb(Vec<u8>),
}

/// Without the game's palette, greys
fn grey_palette() -> [u8; 1024] {
    std::array::from_fn(|i| if i % 4 == 3 { 255 } else { (i / 4) as u8 })
}

pub(crate) struct Demo {
    dir: PathBuf,
    size: (u32, u32),
    delay: f64,
    /// When the main view was first seen (the game's time), the demo's start on it, and the phase under way
    seen: Option<f64>,
    start: f64,
    phase: Option<Phase>,
    /// Frames drawn in the phase, and rotations begun
    drawn: u64,
    rotations: u64,
    writer: Option<SyncSender<Shot>>,
    /// The headset renderer, for the VR move
    vr: Option<Vr>,
    done: bool,
}

impl Demo {
    /// The demo the environment asks for, if any
    pub fn from_env() -> Option<Self> {
        let dir = PathBuf::from(std::env::var_os("CS3D_RENDERER_DEMO")?);
        let size = std::env::var("CS3D_RENDERER_DEMO_SIZE")
            .ok()
            .and_then(|size| {
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?))
            })
            .unwrap_or((960, 540));
        let delay = std::env::var("CS3D_RENDERER_DEMO_DELAY")
            .ok()
            .and_then(|delay| delay.parse().ok())
            .unwrap_or(4.0);
        Some(Self::new(dir, size, delay))
    }

    pub fn new(dir: PathBuf, size: (u32, u32), delay: f64) -> Self {
        Self {
            dir,
            size,
            delay,
            seen: None,
            start: 0.0,
            phase: None,
            drawn: 0,
            rotations: 0,
            writer: None,
            vr: None,
            done: false,
        }
    }

    /// Whether a move is under way: every frame is drawn (and captured), on the demo's clock
    pub fn playing(&self) -> bool {
        self.phase.is_some()
    }

    /// Whether the frame is shot through the headset renderer (`capture_vr`), not as drawn (`capture`)
    pub fn in_vr(&self) -> bool {
        self.phase == Some(Phase::Vr)
    }

    /// Record the eye each frame, and one scene near full lean for replay.
    pub fn keep_lean(&self, scene: &Scene, view: &Target, eye: Eye, palette: impl FnOnce() -> Option<[u8; 1024]>) {
        if self.phase != Some(Phase::Lean) || std::env::var_os("CS3D_RENDERER_DEMO_DUMP").is_none() {
            return;
        }
        let dir = self.dir.join("kept");
        let kept = crate::replay::save_eye(&dir, eye, self.drawn == 0).and_then(|()| {
            if self.drawn == 100 {
                crate::replay::save_scene(&dir, scene, view, &palette().unwrap_or_else(grey_palette))?;
            }
            Ok(())
        });
        if let Err(error) = kept {
            eprintln!("CS3D Renderer demo: can't keep the lean in {}: {error}", dir.display());
        }
    }

    /// The demo's time for this frame
    pub fn now(&self) -> f64 {
        self.start + self.drawn as f64 / f64::from(FPS)
    }

    /// Once a frame, before drawing, with the game's view and time: starts the demo once it's due, and says what the
    /// camera should see. Returns the view as the camera should take it, and whether a rotation begins now.
    pub fn update(&mut self, pose: Option<Pose>, now: f64) -> (Option<Pose>, bool) {
        if self.done {
            return (pose, false);
        }
        let Some(pose) = pose else { return (None, false) };
        if self.phase.is_none() {
            let seen = *self.seen.get_or_insert(now);
            if now - seen < self.delay {
                return (Some(pose), false);
            }
            self.begin(Phase::Rotate, now);
        }
        match self.phase {
            Some(Phase::Rotate) => {
                let due = FIRST_ROTATION + self.rotations * ROTATION_EVERY;
                let begins = self.rotations < ROTATIONS && self.drawn >= due;
                if begins {
                    self.rotations += 1;
                }
                (Some(pose), begins)
            }
            Some(Phase::Lean) => {
                // Where the view would have panned to by now, in view units
                let t = self.drawn as f64 / f64::from(FPS);
                let travelled = |(from, to): (f64, f64)| (t.min(to) - from).max(0.0);
                let widths = travelled(LEAN_THERE) - travelled(LEAN_BACK);
                let unit = 2f64.powi(pose.zoom);
                let offset = |speed: f64, size: u32| (widths * speed * f64::from(size) * unit).round() as i32;
                let panned = Pose {
                    view_x: pose.view_x + offset(LEAN_PAN[0], pose.width),
                    view_y: pose.view_y + offset(LEAN_PAN[1], pose.height),
                    ..pose
                };
                (Some(panned), false)
            }
            Some(Phase::Vr) | None => (Some(pose), false),
        }
    }

    fn begin(&mut self, phase: Phase, now: f64) {
        let dir = self.dir.join(phase.name());
        if let Err(error) = std::fs::create_dir_all(&dir) {
            eprintln!("CS3D Renderer demo: can't create {}: {error}", dir.display());
            self.done = true;
            self.phase = None;
            return;
        }
        if phase == Phase::Vr && self.vr.is_none() {
            match Gpu::new() {
                Ok(gpu) => self.vr = Some(Vr::new(gpu)),
                Err(error) => {
                    eprintln!("CS3D Renderer demo: no VR move without a GPU: {error}");
                    self.finish();
                    return;
                }
            }
        }
        if self.writer.is_none() {
            let (send, receive) = sync_channel(QUEUE);
            let done = self.dir.join("done");
            std::thread::spawn(move || write_shots(receive, &done));
            self.writer = Some(send);
        }
        self.phase = Some(phase);
        self.start = now;
        self.drawn = 0;
        self.rotations = 0;
    }

    /// After drawing a frame of the view (width × height palette indices, pitch bytes a row): saves its middle, and
    /// moves on once the phase has all its frames
    pub fn capture(&mut self, pixels: &[u8], pitch: usize, width: u32, height: u32, palette: Option<[u8; 1024]>) {
        let Some(phase) = self.phase else { return };
        let (w, h) = (self.size.0.min(width), self.size.1.min(height));
        let (left, top) = (((width - w) / 2) as usize, ((height - h) / 2) as usize);
        let mut indices = Vec::with_capacity((w * h) as usize);
        for row in top..top + h as usize {
            indices.extend_from_slice(&pixels[row * pitch + left..][..w as usize]);
        }
        let palette = palette.unwrap_or_else(grey_palette);
        self.shoot(phase, w, h, Pixels::Indexed(indices, Box::new(palette)));
    }

    /// In the VR move, after drawing a frame of the view, with its scene: shoots the window from where the wearer
    /// stands now
    pub fn capture_vr(&mut self, scene: &Scene, view: &Target, palette: Option<[u8; 1024]>) {
        let (Some(phase), Some(vr)) = (self.phase, &mut self.vr) else {
            return;
        };
        let (w, h) = (self.size.0.min(view.width), self.size.1.min(view.height));
        // Along a circle about the window's middle, easing at either side
        let turn = self.drawn as f64 / (VR_SECONDS * f64::from(FPS));
        let angle = -VR_ANGLE * (std::f64::consts::TAU * turn).cos();
        let palette = palette.unwrap_or_else(grey_palette);
        match vr.shoot(scene, view, &palette, (w, h), angle) {
            Ok(rgb) => self.shoot(phase, w, h, Pixels::Rgb(rgb)),
            Err(error) => {
                eprintln!("CS3D Renderer demo: the VR move failed: {error}");
                self.finish();
            }
        }
    }

    /// Hands a frame of the phase to the writer, and moves on once the phase has all its frames
    fn shoot(&mut self, phase: Phase, width: u32, height: u32, pixels: Pixels) {
        let shot = Shot {
            path: self.dir.join(phase.name()).join(format!("{:05}.ppm", self.drawn)),
            width,
            height,
            pixels,
        };
        if let Some(writer) = &self.writer {
            let _ = writer.send(shot);
        }
        self.drawn += 1;
        if self.drawn >= phase.frames() {
            let now = self.now();
            match phase {
                Phase::Rotate => self.begin(Phase::Lean, now),
                Phase::Lean => self.begin(Phase::Vr, now),
                Phase::Vr => self.finish(),
            }
        }
    }

    /// Stops: the writer finishes the queue, then marks the demo done
    fn finish(&mut self) {
        self.phase = None;
        self.done = true;
        self.writer = None;
        self.vr = None;
    }
}

/// The VR move's GPU: the headset renderer drawing into a texture read back to the CPU
struct Vr {
    gpu: Gpu,
    renderer: HeadsetRenderer,
    /// The texture and readback buffer, for a size of shot
    target: Option<((u32, u32), wgpu::Texture, wgpu::Buffer)>,
}

impl Vr {
    fn new(gpu: Gpu) -> Self {
        let renderer = HeadsetRenderer::new(gpu.device(), wgpu::TextureFormat::Rgba8Unorm);
        Self {
            gpu,
            renderer,
            target: None,
        }
    }

    /// A shot (`size`, RGB) of the middle of the view, the wearer `angle` radians to the right of face on
    fn shoot(
        &mut self,
        scene: &Scene,
        view: &Target,
        palette: &[u8; 1024],
        size: (u32, u32),
        angle: f64,
    ) -> Result<Vec<u8>, String> {
        let (device, queue) = (self.gpu.device(), self.gpu.queue());
        // The part of the view shown: face on, a sample a pixel of it fills VR_FILL of the shot
        let even = |n: f64| ((n / 2.0).floor() as u32 * 2).max(2);
        let shown = (even(f64::from(size.0) * VR_FILL), even(f64::from(size.1) * VR_FILL));
        let (left, top) = ((view.width - shown.0) / 2, (view.height - shown.1) / 2);
        self.renderer
            .set_frame_within(device, queue, scene, view, palette, [left, top, shown.0, shown.1]);

        let samples = (size.0 * VR_SAMPLES, size.1 * VR_SAMPLES);
        let bytes_per_row = (samples.0 * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        if self.target.as_ref().is_none_or(|(have, ..)| *have != size) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("demo VR"),
                size: wgpu::Extent3d {
                    width: samples.0,
                    height: samples.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("demo VR readback"),
                size: u64::from(bytes_per_row * samples.1),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.target = Some((size, texture, buffer));
        }
        let (_, texture, buffer) = self.target.as_ref().expect("made above");

        let pixels_per_metre = f64::from(view.frame_width) / SCREEN_WIDTH;
        let middle = |at: u32, extent: u32, frame: u32, viewport: i32| {
            (f64::from(at) + f64::from(extent) / 2.0 - (f64::from(frame) / 2.0 - f64::from(viewport)))
                / pixels_per_metre
        };
        let centre = [
            middle(left, shown.0, view.frame_width, view.viewport_x),
            -middle(top, shown.1, view.frame_height, view.viewport_y),
        ];
        let half = [
            f64::from(shown.0) / 2.0 / pixels_per_metre / VR_FILL,
            f64::from(shown.1) / 2.0 / pixels_per_metre / VR_FILL,
        ];
        let target_view = texture.create_view(&Default::default());
        self.renderer.draw(
            device,
            queue,
            &[EyeTarget {
                view_proj: walking_eye(angle, centre, half),
                view: &target_view,
            }],
            samples,
        );

        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: samples.0,
                height: samples.1,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| error.to_string())?;
        receiver
            .recv()
            .map_err(|error| error.to_string())?
            .map_err(|error| error.to_string())?;
        let rgb = {
            let data = buffer.slice(..).get_mapped_range().map_err(|error| error.to_string())?;
            downsample(&data, bytes_per_row as usize, size)
        };
        buffer.unmap();
        Ok(rgb)
    }
}

/// Window space to clip space (column major) for a headset wearer `angle` radians to the right of face on, standing
/// as far from the window's middle as the desktop eye rests, looking at `centre` (metres on the window) with `half`
/// the shot's half width and height there face on
fn walking_eye(angle: f64, centre: [f64; 2], half: [f64; 2]) -> [[f32; 4]; 4] {
    let (near, far) = (0.5, 10.0);
    let (sin, cos) = angle.sin_cos();
    let eye = [SCREEN_DISTANCE * sin, 0.0, SCREEN_DISTANCE * cos];
    // The eye's axes (right, up, back), turned by the angle about y
    let axes = [[cos, 0.0, -sin], [0.0, 1.0, 0.0], [sin, 0.0, cos]];
    let mut view = [[0.0f64; 4]; 4];
    for (row, axis) in axes.iter().enumerate() {
        for column in 0..3 {
            view[column][row] = axis[column];
        }
        view[3][row] = -(0..3).map(|i| axis[i] * eye[i]).sum::<f64>();
    }
    view[3][3] = 1.0;
    // Through the window's part, off axis as face on it sits off the window's middle
    let scale = near / SCREEN_DISTANCE;
    let (l, r) = ((centre[0] - half[0]) * scale, (centre[0] + half[0]) * scale);
    let (b, t) = ((centre[1] - half[1]) * scale, (centre[1] + half[1]) * scale);
    let frustum = [
        [2.0 * near / (r - l), 0.0, 0.0, 0.0],
        [0.0, 2.0 * near / (t - b), 0.0, 0.0],
        [(r + l) / (r - l), (t + b) / (t - b), far / (near - far), -1.0],
        [0.0, 0.0, near * far / (near - far), 0.0],
    ];
    let mut out = [[0.0f32; 4]; 4];
    for (column, out) in out.iter_mut().enumerate() {
        for (row, out) in out.iter_mut().enumerate() {
            *out = (0..4).map(|k| frustum[k][row] * view[column][k]).sum::<f64>() as f32;
        }
    }
    out
}

/// RGBA samples (`VR_SAMPLES` a pixel each way, rows `pitch` bytes apart) to RGB pixels, over the room
fn downsample(data: &[u8], pitch: usize, size: (u32, u32)) -> Vec<u8> {
    let n = VR_SAMPLES as usize;
    let mut rgb = Vec::with_capacity((size.0 * size.1 * 3) as usize);
    for y in 0..size.1 as usize {
        for x in 0..size.0 as usize {
            let mut sum = [0u32; 3];
            for sy in 0..n {
                for sx in 0..n {
                    let at = (y * n + sy) * pitch + (x * n + sx) * 4;
                    let alpha = u32::from(data[at + 3]);
                    for (c, sum) in sum.iter_mut().enumerate() {
                        *sum += (u32::from(data[at + c]) * alpha + u32::from(VR_ROOM[c]) * (255 - alpha)) / 255;
                    }
                }
            }
            rgb.extend(sum.map(|s| ((s + (n * n) as u32 / 2) / (n * n) as u32) as u8));
        }
    }
    rgb
}

pub(crate) fn rgb_pixels(indices: &[u8], palette: &[u8; 1024]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(indices.len() * 3);
    for &index in indices {
        rgb.extend_from_slice(&palette[usize::from(index) * 4..][..3]);
    }
    rgb
}

pub(crate) fn write_ppm(path: &Path, width: u32, height: u32, rgb: &[u8]) -> std::io::Result<()> {
    let mut file = std::fs::File::create(path)?;
    write!(file, "P6\n{width} {height}\n255\n")?;
    file.write_all(rgb)
}

// Writes shots as they come, then `done` once the demo stops sending
fn write_shots(shots: Receiver<Shot>, done: &Path) {
    for shot in shots {
        let rgb = match shot.pixels {
            Pixels::Indexed(indices, palette) => rgb_pixels(&indices, &palette),
            Pixels::Rgb(rgb) => rgb,
        };
        let written = write_ppm(&shot.path, shot.width, shot.height, &rgb);
        if let Err(error) = written {
            eprintln!("CS3D Renderer demo: can't write {}: {error}", shot.path.display());
        }
    }
    let _ = std::fs::write(done, b"");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose() -> Option<Pose> {
        Some(Pose {
            rotation: 0,
            zoom: 0,
            view_x: 100,
            view_y: 50,
            width: 640,
            height: 360,
        })
    }

    #[test]
    fn plays_its_moves_on_its_own_clock_then_stops() {
        let dir = std::env::temp_dir().join(format!("cs3d-demo-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut demo = Demo::new(dir.clone(), (8, 4), 1.0);
        let pixels = vec![3u8; 640 * 360];
        // Waits for its delay on the game's clock
        assert_eq!(demo.update(pose(), 10.0), (pose(), false));
        assert!(!demo.playing());
        demo.update(pose(), 11.5);
        assert!(demo.playing());

        // The VR move draws an empty scene through the headset renderer, where there's a GPU
        let scene = Scene {
            atlas: &[],
            atlas_changed: 0..0,
            cards: &[],
            remaps: &[],
            view_per_pixel: 1.0,
            sprite_scale: 1,
        };
        let view = Target {
            width: 640,
            height: 360,
            frame_width: 640,
            frame_height: 400,
            viewport_y: 40,
            ..Default::default()
        };
        let (mut rotations, mut furthest, mut frames, mut vr) = (0, 0, 0, 0);
        while demo.playing() {
            let (seen, rotates) = demo.update(pose(), 99.0);
            rotations += i32::from(rotates);
            furthest = furthest.max(seen.unwrap().view_x - 100);
            let before = demo.now();
            if demo.in_vr() {
                assert_eq!(seen, pose(), "the view held still");
                demo.capture_vr(&scene, &view, None);
                vr += 1;
            } else {
                demo.capture(&pixels, 640, 640, 360, None);
            }
            if demo.playing() && demo.drawn > 0 {
                assert!(
                    (demo.now() - before - 1.0 / 60.0).abs() < 1e-9,
                    "a 60th of a second a frame"
                );
            }
            frames += 1;
        }
        assert_eq!(rotations, 4, "around and back");
        assert!(furthest > 300, "pans {furthest} view units");
        assert!(vr == 0 || vr == Phase::Vr.frames(), "{vr} VR frames");
        assert_eq!(frames, Phase::Rotate.frames() + Phase::Lean.frames() + vr);
        // The view ends where it began, and nothing more is captured
        assert_eq!(demo.update(pose(), 200.0), (pose(), false));

        let done = dir.join("done");
        for _ in 0..200 {
            if done.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(done.exists());
        let first = std::fs::read(dir.join("rotate/00000.ppm")).unwrap();
        assert_eq!(first, [b"P6\n8 4\n255\n".as_slice(), &[3; 8 * 4 * 3]].concat());
        let leaned = std::fs::read_dir(dir.join("lean")).unwrap().count() as u64;
        assert_eq!(leaned, Phase::Lean.frames());
        if vr > 0 {
            // Nothing in the window: the room, all round
            let shot = std::fs::read(dir.join("vr/00000.ppm")).unwrap();
            assert_eq!(&shot[..11], b"P6\n8 4\n255\n");
            assert!(shot[11..].chunks(3).all(|rgb| rgb == VR_ROOM));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
