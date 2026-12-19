//! `CS3D_RENDERER_DEMO_DUMP=1 scripts/demo <game> --keep` keeps the lean's eyes and one scene in `kept/`.
//! Replay that scene with the game's clock stopped: set `CS3D_RENDERER_REPLAY` to the kept directory,
//! `CS3D_RENDERER_REPLAY_OUT` to a new directory and `CS3D_RENDERER_REPLAY_GPU=1` to compare with the GPU.
//! Run `cargo test --release --lib replay::tests::replay -- --ignored --exact --nocapture`.

use crate::camera::Eye;
use crate::reference::{Scene, Target};
use std::io::{self, Write};
use std::path::Path;

const CARD_BYTES: usize = 84;

fn bytes(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u64).to_le_bytes());
    out.extend_from_slice(data);
}

/// Saves a scene, its view and palette into `dir/scene`
pub fn save_scene(dir: &Path, scene: &Scene, view: &Target, palette: &[u8; 1024]) -> io::Result<()> {
    let mut out = Vec::with_capacity(scene.atlas.len() + scene.remaps.len() + scene.cards.len() * CARD_BYTES + 2048);
    bytes(&mut out, scene.atlas);
    bytes(&mut out, scene.remaps);
    out.extend_from_slice(&scene.view_per_pixel.to_le_bytes());
    out.extend_from_slice(&scene.sprite_scale.to_le_bytes());
    for n in [view.viewport_x, view.viewport_y] {
        out.extend_from_slice(&n.to_le_bytes());
    }
    for n in [view.width, view.height, view.frame_width, view.frame_height] {
        out.extend_from_slice(&n.to_le_bytes());
    }
    out.push(view.backing);
    out.extend_from_slice(palette);
    out.extend_from_slice(&(scene.cards.len() as u64).to_le_bytes());
    for card in scene.cards {
        for f in [
            card.view_x,
            card.view_y,
            card.depth,
            card.depth_step_x,
            card.depth_step_y,
        ] {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for n in [card.atlas_x, card.atlas_y, card.width, card.height] {
            out.extend_from_slice(&n.to_le_bytes());
        }
        for n in [card.flags, card.remap, card.remap_size] {
            out.extend_from_slice(&n.to_le_bytes());
        }
        for n in card.fold {
            out.extend_from_slice(&n.to_le_bytes());
        }
        let under = &card.under;
        for n in [under.atlas_x, under.atlas_y, under.width, under.height] {
            out.extend_from_slice(&n.to_le_bytes());
        }
        for n in [under.view_x, under.view_y] {
            out.extend_from_slice(&n.to_le_bytes());
        }
        for f in card.anchor {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for n in card.padding {
            out.extend_from_slice(&n.to_le_bytes());
        }
    }
    std::fs::write(dir.join("scene"), out)
}

/// Adds an eye to `dir/eyes`
pub fn save_eye(dir: &Path, eye: Eye, first: bool) -> io::Result<()> {
    let path = dir.join("eyes");
    let mut file = if first {
        std::fs::create_dir_all(dir)?;
        std::fs::File::create(path)?
    } else {
        std::fs::OpenOptions::new().append(true).open(path)?
    };
    writeln!(file, "{} {} {}", eye.x, eye.y, eye.z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Card, Under};
    use crate::reference::ReferenceRenderer;
    use std::fs;
    use std::path::PathBuf;

    struct Reader<'a>(&'a [u8]);

    impl<'a> Reader<'a> {
        fn take<const N: usize>(&mut self) -> [u8; N] {
            let (chunk, rest) = self.0.split_first_chunk().expect("truncated scene");
            self.0 = rest;
            *chunk
        }
        fn bytes(&mut self) -> &'a [u8] {
            let n = u64::from_le_bytes(self.take()) as usize;
            self.0.split_off(..n).expect("truncated scene")
        }
        fn f32(&mut self) -> f32 {
            f32::from_le_bytes(self.take())
        }
        fn u16(&mut self) -> u16 {
            u16::from_le_bytes(self.take())
        }
        fn u32(&mut self) -> u32 {
            u32::from_le_bytes(self.take())
        }
        fn i32(&mut self) -> i32 {
            i32::from_le_bytes(self.take())
        }
    }

    #[test]
    #[ignore = "needs a kept lean"]
    fn replay() -> io::Result<()> {
        let dir = PathBuf::from(std::env::var_os("CS3D_RENDERER_REPLAY").expect("set CS3D_RENDERER_REPLAY"));
        let output = PathBuf::from(std::env::var_os("CS3D_RENDERER_REPLAY_OUT").expect("set CS3D_RENDERER_REPLAY_OUT"));
        let data = fs::read(dir.join("scene"))?;
        let mut r = Reader(&data);
        let atlas = r.bytes();
        let remaps = r.bytes();
        let view_per_pixel = f64::from_le_bytes(r.take());
        let sprite_scale = r.u32();
        let (viewport_x, viewport_y) = (r.i32(), r.i32());
        let (width, height, frame_width, frame_height) = (r.u32(), r.u32(), r.u32(), r.u32());
        let backing = r.take::<1>()[0];
        let palette = r.take::<1024>();
        let count = u64::from_le_bytes(r.take()) as usize;
        assert_eq!(r.0.len(), count * CARD_BYTES, "incompatible card format");
        let cards: Vec<_> = (0..count)
            .map(|_| Card {
                view_x: r.f32(),
                view_y: r.f32(),
                depth: r.f32(),
                depth_step_x: r.f32(),
                depth_step_y: r.f32(),
                atlas_x: r.u16(),
                atlas_y: r.u16(),
                width: r.u16(),
                height: r.u16(),
                flags: r.u32(),
                remap: r.u32(),
                remap_size: r.u32(),
                fold: [r.i32(), r.i32(), r.i32()],
                under: Under {
                    atlas_x: r.u16(),
                    atlas_y: r.u16(),
                    width: r.u16(),
                    height: r.u16(),
                    view_x: r.i32(),
                    view_y: r.i32(),
                },
                anchor: [r.f32(), r.f32()],
                padding: [r.u16(), r.u16(), r.u16(), r.u16()],
            })
            .collect();
        let eyes = fs::read_to_string(dir.join("eyes"))?;
        assert!(!eyes.is_empty(), "empty eye recording");
        let view = Target {
            viewport_x,
            viewport_y,
            width,
            height,
            frame_width,
            frame_height,
            backing,
        };
        let mut scene = Scene {
            atlas,
            atlas_changed: 0..crate::atlas::ATLAS_SIZE,
            cards: &cards,
            remaps,
            view_per_pixel,
            sprite_scale,
        };
        let pitch = width as usize;
        let mut cpu = ReferenceRenderer::default();
        let mut cpu_pixels = vec![0; pitch * height as usize];
        let mut gpu = std::env::var_os("CS3D_RENDERER_REPLAY_GPU").map(|_| {
            let gpu = crate::gpu::Gpu::new().expect("a GPU");
            let renderer = crate::gpu::scene::SceneRenderer::new(&gpu).expect("a scene renderer");
            (gpu, renderer, vec![0; cpu_pixels.len()])
        });
        let cpu_dir = output.join("cpu");
        let gpu_dir = output.join("gpu");
        fs::create_dir(&output)?;
        fs::create_dir(&cpu_dir)?;
        if gpu.is_some() {
            fs::create_dir(&gpu_dir)?;
        }
        let mut differences = 0;
        for (n, line) in eyes.lines().enumerate() {
            let mut values = line.split_whitespace().map(|v| v.parse().expect("eye coordinate"));
            let [Some(x), Some(y), Some(z), None] = std::array::from_fn(|_| values.next()) else {
                panic!("invalid eye at frame {n}");
            };
            let eye = Eye { x, y, z };
            let write = |dir: &Path, pixels: &[u8]| {
                let rgb = crate::demo::rgb_pixels(pixels, &palette);
                crate::demo::write_ppm(&dir.join(format!("{n:05}.ppm")), width, height, &rgb)
            };
            cpu.draw(&scene, &view, eye, &mut cpu_pixels, pitch);
            write(&cpu_dir, &cpu_pixels)?;
            if let Some((gpu, renderer, pixels)) = &mut gpu {
                renderer.draw(gpu, &scene, &view, eye, pixels, pitch).expect("GPU draw");
                scene.atlas_changed = 0..0;
                write(&gpu_dir, pixels)?;
                if let Some(i) = cpu_pixels.iter().zip(pixels.iter()).position(|(a, b)| a != b) {
                    differences += 1;
                    eprintln!(
                        "frame {n}: first mismatch at ({}, {}): CPU {}, GPU {}",
                        i % pitch,
                        i / pitch,
                        cpu_pixels[i],
                        pixels[i]
                    );
                }
            }
        }
        eprintln!("{} frames in {}", eyes.lines().count(), output.display());
        assert_eq!(differences, 0, "frames with different palette indices");
        Ok(())
    }
}
