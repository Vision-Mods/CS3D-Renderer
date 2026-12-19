//! What a host draws with: the reference renderer on the CPU, or the scene renderer on the GPU where there is one,
//! whichever has been the faster at the view's size. They come to the same pixels, so the choice never shows.
//!
//! Each is timed over frames in a row, never the first after the other drew or the size changed: that one pays for
//! growing buffers and uploading the atlas, and finds the GPU's clocks low. Timed alternately, or counting that
//! frame, the GPU looked about twice as slow as it is and was never tried again.
//!
//! The GPU opens on a thread of its own (tens of milliseconds), so the first frames never wait for it. Each frame is
//! drawn whole before `draw` returns: the game puts its interface over the indices it gets.

use crate::atlas::ATLAS_SIZE;
use crate::camera::Eye;
use crate::gpu::{Gpu, GpuError, SceneRenderer};
use crate::options::Drawing;
use crate::reference::{ReferenceRenderer, Scene, Target};
use crate::terrain::Output;
use std::ops::Range;
use std::sync::mpsc;
use std::time::Instant;

/// Frames each renderer is timed over at a size before the faster is chosen, and when the slower is tried again
const TRIALS: u32 = 3;
/// Every so many frames, the slower is timed again, in case things changed, unless it is so much slower that its
/// frames would show as a hitch (both are timed again when the view's size or its number of cards changes much)
const RECHECK: u64 = 90;
const RECHECK_WITHIN: f64 = 1.5;
/// The weight of a frame's time in the running average
const WEIGHT: f64 = 0.25;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Which {
    Cpu,
    Gpu,
}

type Opened = Result<Box<(Gpu, SceneRenderer)>, GpuError>;

enum Device {
    Opening(mpsc::Receiver<Opened>, Option<std::thread::JoinHandle<()>>),
    Ready(Box<(Gpu, SceneRenderer)>),
    None,
}

/// A renderer's time at the current size, in seconds
#[derive(Default, Clone, Copy)]
struct Average {
    frames: u32,
    seconds: f64,
}

impl Average {
    fn add(&mut self, seconds: f64) {
        self.seconds = if self.frames == 0 {
            seconds
        } else {
            self.seconds + (seconds - self.seconds) * WEIGHT
        };
        self.frames += 1;
    }
}

pub struct Renderers {
    reference: ReferenceRenderer,
    device: Device,
    /// The atlas rows the GPU's copy lacks
    owed: Range<u32>,
    /// What the averages are for: the view's pixels, and its cards to the nearest power of two
    load: (u64, u32),
    cpu: Average,
    gpu: Average,
    frame: u64,
    /// What drew the last frame at this load: a switch makes the next frame a warm-up, not timed
    last: Option<Which>,
    /// The slower, being timed again until it has this many frames
    recheck: Option<(Which, u32)>,
}

impl Renderers {
    /// Starts opening the GPU
    pub fn new() -> Self {
        let device = {
            let (sender, receiver) = mpsc::channel();
            let spawned = std::thread::Builder::new()
                .name("CS3D Renderer GPU".into())
                .spawn(move || {
                    let opened = Gpu::new().and_then(|gpu| {
                        let scene = SceneRenderer::new(&gpu)?;
                        Ok(Box::new((gpu, scene)))
                    });
                    let _ = sender.send(opened);
                });
            match spawned {
                Ok(thread) => Device::Opening(receiver, Some(thread)),
                Err(_) => Device::None,
            }
        };
        Self::with(device)
    }

    fn with(device: Device) -> Self {
        Self {
            reference: ReferenceRenderer::default(),
            device,
            owed: 0..0,
            load: (0, 0),
            cpu: Average::default(),
            gpu: Average::default(),
            frame: 0,
            last: None,
            recheck: None,
        }
    }

    /// Draws as `ReferenceRenderer::draw`. `scene.atlas_changed` are the rows drawn into since the last call. True
    /// when drawn as frames at this load will be, by the renderer kept: not one being timed or tried again.
    pub fn draw(&mut self, scene: &Scene, view: &Target, eye: Eye, mut output: Output<'_>) -> bool {
        self.owed = union(&self.owed, &scene.atlas_changed);
        if let Device::Opening(receiver, thread) = &mut self.device {
            let opened = match receiver.try_recv() {
                Ok(opened) => opened,
                Err(mpsc::TryRecvError::Empty) => {
                    self.draw_on_cpu(scene, view, eye, output);
                    return true;
                }
                Err(mpsc::TryRecvError::Disconnected) => Err(GpuError::Device("the GPU thread failed".into())),
            };
            // It has sent, so it is as good as done
            if let Some(thread) = thread.take() {
                let _ = thread.join();
            }
            self.device = match opened {
                Ok(ready) => Device::Ready(ready),
                Err(error) => {
                    eprintln!("CS3D Renderer: drawing on the CPU: {error}");
                    Device::None
                }
            };
        }
        let load = (
            u64::from(view.width) * u64::from(view.height),
            usize::BITS - scene.cards.len().leading_zeros(),
        );
        if load != self.load {
            (self.load, self.cpu, self.gpu) = (load, Average::default(), Average::default());
            (self.last, self.recheck) = (None, None);
        }
        self.frame += 1;

        if !matches!(self.device, Device::Ready(_)) {
            self.draw_on_cpu(scene, view, eye, output);
            return true;
        }
        let which = self.choose();
        let kept = self.kept() == Some(which);
        if which == Which::Cpu {
            self.draw_on_cpu(scene, view, eye, output);
            return kept;
        }
        let Device::Ready(ready) = &mut self.device else {
            unreachable!()
        };
        let (gpu, renderer) = &mut **ready;
        let start = Instant::now();
        let owed = Scene {
            atlas: scene.atlas,
            atlas_changed: self.owed.clone(),
            cards: scene.cards,
            remaps: scene.remaps,
            view_per_pixel: scene.view_per_pixel,
            sprite_scale: scene.sprite_scale,
        };
        match renderer.draw_into(gpu, &owed, view, eye, &mut output) {
            Ok(()) => {
                self.record(Which::Gpu, start.elapsed().as_secs_f64());
                self.owed = 0..0;
                kept
            }
            // A bug: draw on the CPU from now on
            Err(error) => {
                eprintln!("CS3D Renderer: drawing on the CPU: {error}");
                self.device = Device::None;
                self.draw_on_cpu(scene, view, eye, output);
                false
            }
        }
    }

    // The renderer drawing at this load once both are timed: the faster, or the one there is
    fn kept(&self) -> Option<Which> {
        match crate::options::drawing() {
            Drawing::Cpu => return Some(Which::Cpu),
            Drawing::Gpu => return Some(Which::Gpu),
            Drawing::Automatic => {}
        }
        if self.cpu.frames < TRIALS || self.gpu.frames < TRIALS || self.recheck.is_some() {
            return None;
        }
        Some(if self.gpu.seconds <= self.cpu.seconds {
            Which::Gpu
        } else {
            Which::Cpu
        })
    }

    fn draw_on_cpu(&mut self, scene: &Scene, view: &Target, eye: Eye, mut output: Output<'_>) {
        let start = Instant::now();
        self.reference.draw_into(scene, view, eye, &mut output);
        self.record(Which::Cpu, start.elapsed().as_secs_f64());
    }

    // A frame's time, unless it was a warm-up
    fn record(&mut self, which: Which, seconds: f64) {
        if self.last.replace(which) == Some(which) {
            match which {
                Which::Cpu => self.cpu.add(seconds),
                Which::Gpu => self.gpu.add(seconds),
            }
        }
    }

    fn average(&self, which: Which) -> Average {
        match which {
            Which::Cpu => self.cpu,
            Which::Gpu => self.gpu,
        }
    }

    // Each a few frames in a row, then the faster, with a few of the slower now and then
    fn choose(&mut self) -> Which {
        match crate::options::drawing() {
            Drawing::Cpu => return Which::Cpu,
            Drawing::Gpu => return Which::Gpu,
            Drawing::Automatic => {}
        }
        // Finish what is being timed first, so its frames stay in a row
        let timing = self.last.filter(|&which| self.average(which).frames < TRIALS);
        if let Some(which) = timing.or_else(|| {
            [Which::Gpu, Which::Cpu]
                .into_iter()
                .find(|&which| self.average(which).frames < TRIALS)
        }) {
            return which;
        }
        if let Some((which, until)) = self.recheck {
            if self.average(which).frames < until {
                return which;
            }
            self.recheck = None;
        }
        let (faster, slower) = if self.gpu.seconds <= self.cpu.seconds {
            (Which::Gpu, Which::Cpu)
        } else {
            (Which::Cpu, Which::Gpu)
        };
        let (fastest, slowest) = (
            self.cpu.seconds.min(self.gpu.seconds),
            self.cpu.seconds.max(self.gpu.seconds),
        );
        if self.frame.is_multiple_of(RECHECK) && slowest <= fastest * RECHECK_WITHIN {
            self.recheck = Some((slower, self.average(slower).frames + TRIALS));
            slower
        } else {
            faster
        }
    }
}

// The game may unload the library once the renderer is gone: its thread must be done by then
impl Drop for Renderers {
    fn drop(&mut self) {
        if let Device::Opening(_, thread) = &mut self.device
            && let Some(thread) = thread.take()
        {
            let _ = thread.join();
        }
    }
}

fn union(a: &Range<u32>, b: &Range<u32>) -> Range<u32> {
    match (a.is_empty(), b.is_empty()) {
        (true, _) => b.clone(),
        (_, true) => a.clone(),
        _ => a.start.min(b.start)..a.end.max(b.end).min(ATLAS_SIZE),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unions_rows() {
        assert_eq!(union(&(0..0), &(3..5)), 3..5);
        assert_eq!(union(&(3..5), &(0..0)), 3..5);
        assert_eq!(union(&(3..5), &(8..9)), 3..9);
    }

    /// Draws 200 frames whose renderers take the given seconds, returning what drew each
    fn run(cpu: f64, gpu: f64) -> Vec<Which> {
        let mut renderers = Renderers::with(Device::None);
        (1..=200)
            .map(|frame| {
                renderers.frame = frame;
                let which = renderers.choose();
                renderers.record(which, if which == Which::Cpu { cpu } else { gpu });
                which
            })
            .collect()
    }

    #[test]
    fn times_each_in_a_row_then_keeps_the_faster() {
        let drawn = run(0.0025, 0.002);
        // A warm-up, then the trials, of each in turn
        assert_eq!(drawn[..8], [[Which::Gpu; 4], [Which::Cpu; 4]].concat());
        let rechecks: Vec<_> = (8..200).filter(|&frame| drawn[frame] == Which::Cpu).collect();
        // Frames 90 and 180 (indices 89, 179) start a warm-up and three timed frames of the slower
        assert_eq!(rechecks, [89, 90, 91, 92, 179, 180, 181, 182]);
    }

    #[test]
    fn only_the_kept_renderer_speaks_for_the_frames_to_come() {
        let mut renderers = Renderers::with(Device::None);
        let mut kept = Vec::new();
        for frame in 1..=100 {
            renderers.frame = frame;
            // As `draw`: chosen, then whether kept, then timed
            let which = renderers.choose();
            kept.push(renderers.kept() == Some(which));
            renderers.record(which, if which == Which::Cpu { 0.010 } else { 0.030 });
        }
        // Not while either is timed, then the faster's
        assert!(kept[..8].iter().all(|&k| !k));
        assert!(kept[8..].iter().all(|&k| k));
        assert_eq!(renderers.kept(), Some(Which::Cpu));
    }

    #[test]
    fn a_much_slower_renderer_is_not_rechecked() {
        let drawn = run(0.010, 0.002);
        assert_eq!(
            drawn.iter().filter(|&&w| w == Which::Cpu).count(),
            4,
            "only its warm-up and trials"
        );
    }

    #[test]
    fn a_slow_first_frame_does_not_count() {
        let mut renderers = Renderers::with(Device::None);
        // The GPU's first frame uploads the atlas: ten times its others
        let mut first = true;
        let drawn: Vec<_> = (1..=20)
            .map(|frame| {
                renderers.frame = frame;
                let which = renderers.choose();
                let seconds = match which {
                    Which::Gpu if std::mem::take(&mut first) => 0.050,
                    Which::Gpu => 0.005,
                    Which::Cpu => 0.008,
                };
                renderers.record(which, seconds);
                which
            })
            .collect();
        assert!(drawn[8..].iter().all(|&w| w == Which::Gpu));
    }
}
