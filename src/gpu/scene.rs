//! The scene renderer on the GPU (`scene.wgsl`): the reference renderer's output, pixel for pixel. Cards are placed
//! on the CPU as for the reference (`reference::place`), binned into 16×16 tiles in the scene's order, and each
//! pixel resolves its tile's cards in a compute shader.
//!
//! Everything lives on the GPU across frames: the atlas takes only the rows drawn into since the last frame, and the
//! other buffers grow when a frame outgrows them. A frame is read back before `draw` returns, since the game puts
//! its interface over the indices it gets.

use super::{Gpu, GpuError};
use crate::atlas::ATLAS_SIZE;
use crate::camera::Eye;
use crate::geometry::{BLEND_SOURCE, BLENDED, COLUMN_SHIFT, GROUND, SURFACE, TERRAIN};
use crate::reference::{MAX_PUSH_FIXED, Placed, Scene, Target, edge_shift, place};

const TILE: u32 = 16;
/// `Placed` in the shader: nine i64, then twelve 32-bit fields
const PLACED_SIZE: usize = 12 * 8 + 16 * 4;
const ATLAS_BYTES: u64 = ATLAS_SIZE as u64 * ATLAS_SIZE as u64;
const PARAMS_SIZE: u64 = 32;

/// The buffers the shader binds, in binding order after the params and the atlas
#[derive(Clone, Copy)]
enum Slot {
    Remaps,
    Placed,
    TileStarts,
    TileCards,
    Frame,
    Readback,
}

const SLOTS: [(&str, wgpu::BufferUsages); 6] = [
    (
        "remaps",
        wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST),
    ),
    (
        "placed",
        wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST),
    ),
    (
        "tile starts",
        wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST),
    ),
    (
        "tile cards",
        wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST),
    ),
    (
        "scene frame",
        wgpu::BufferUsages::STORAGE
            .union(wgpu::BufferUsages::COPY_SRC)
            .union(wgpu::BufferUsages::COPY_DST),
    ),
    (
        "scene readback",
        wgpu::BufferUsages::MAP_READ.union(wgpu::BufferUsages::COPY_DST),
    ),
];

pub(crate) struct SceneRenderer {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    atlas: wgpu::Buffer,
    buffers: [Option<wgpu::Buffer>; 6],
    /// Over the current buffers; None after one grew
    bind_group: Option<wgpu::BindGroup>,
    placed: Vec<Placed>,
    /// Tests: every card on the 64-bit path (narrow cards' numbers come to the same there)
    #[cfg(test)]
    wide_only: bool,
}

impl SceneRenderer {
    /// Fails where the device has no 64-bit integers in shaders: the host keeps the reference renderer
    pub fn new(gpu: &Gpu) -> Result<Self, GpuError> {
        if !gpu.int64 {
            return Err(GpuError::Device("no 64-bit integers in shaders".into()));
        }
        let device = &gpu.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::include_wgsl!("scene.wgsl"));
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, read),
                entry(2, read),
                entry(3, read),
                entry(4, read),
                entry(5, read),
                entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scene"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("draw"),
            compilation_options: Default::default(),
            cache: None,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene params"),
            size: PARAMS_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let atlas = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atlas"),
            size: ATLAS_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(GpuError::Validation(error.to_string()));
        }
        Ok(Self {
            pipeline,
            layout,
            params,
            atlas,
            buffers: Default::default(),
            bind_group: None,
            placed: Vec::new(),
            #[cfg(test)]
            wide_only: false,
        })
    }

    // The buffer in a slot, at least `size` bytes (and room for a card, which a binding needs): grown by powers of
    // two, which drops the bind group
    fn reserve(&mut self, gpu: &Gpu, slot: Slot, size: u64) -> &wgpu::Buffer {
        let size = size.max(PLACED_SIZE as u64);
        let index = slot as usize;
        if self.buffers[index].as_ref().is_none_or(|buffer| buffer.size() < size) {
            let (label, usage) = SLOTS[index];
            self.buffers[index] = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.next_power_of_two(),
                usage,
                mapped_at_creation: false,
            }));
            self.bind_group = None;
        }
        self.buffers[index].as_ref().unwrap()
    }

    // Fills the start of a slot's buffer straight in wgpu's staging memory: `len` bytes, the last word zero-padded
    fn upload(&mut self, gpu: &Gpu, slot: Slot, len: usize, fill: impl FnOnce(wgpu::WriteOnly<'_, [u8]>)) {
        let size = len.div_ceil(4) * 4;
        let buffer = self.reserve(gpu, slot, size as u64);
        let Some(size) = wgpu::BufferSize::new(size as u64) else {
            return;
        };
        // None only on a validation error, which the frame's error scope reports
        if let Some(mut view) = gpu.queue.write_buffer_with(buffer, 0, size) {
            let (data, mut pad) = view.slice(..).split_at(len);
            pad.fill(0);
            fill(data);
        }
    }

    /// `ReferenceRenderer::draw` on the GPU, with the same arguments and output. Of the atlas it uploads only the rows
    /// `scene.atlas_changed` names: those drawn into since the last frame it drew (its copy holds the rest).
    #[cfg(test)]
    pub fn draw(
        &mut self,
        gpu: &Gpu,
        scene: &Scene,
        view: &Target,
        eye: Eye,
        out: &mut [u8],
        pitch: usize,
    ) -> Result<(), GpuError> {
        self.draw_into(
            gpu,
            scene,
            view,
            eye,
            &mut crate::terrain::Output {
                pixels: out,
                pitch,
                filter: None,
            },
        )
    }

    pub fn draw_into(
        &mut self,
        gpu: &Gpu,
        scene: &Scene,
        view: &Target,
        eye: Eye,
        output: &mut crate::terrain::Output<'_>,
    ) -> Result<(), GpuError> {
        let (width, height) = (view.width, view.height);
        let pixels = u64::from(width) * u64::from(height);
        if pixels == 0 {
            return Ok(());
        }
        // Four pixels per invocation: one word, or two when keeping the terrain tags.
        let pitch_words = width.div_ceil(4);
        let tagged = output.filter.is_some();
        let stride = pitch_words as usize * if tagged { 8 } else { 4 };
        let frame_size = stride as u64 * u64::from(height);
        let (tiles_x, tiles_y) = (width.div_ceil(TILE), height.div_ceil(TILE));

        // Without sprites no card shows (as in the reference)
        if scene.atlas.is_empty() {
            self.placed.clear();
        } else {
            place(scene, view, eye, &mut self.placed);
        }
        #[cfg(test)]
        if self.wide_only {
            self.placed.iter_mut().for_each(|p| p.narrow = false);
        }
        let bins = bin(&self.placed, tiles_x, tiles_y);

        let device = &gpu.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let rows = scene.atlas_changed.start..scene.atlas_changed.end.min(ATLAS_SIZE);
        if !scene.atlas.is_empty() && !rows.is_empty() {
            let (from, to) = (
                rows.start as usize * ATLAS_SIZE as usize,
                rows.end as usize * ATLAS_SIZE as usize,
            );
            gpu.queue.write_buffer(&self.atlas, from as u64, &scene.atlas[from..to]);
        }
        let mut params = [0u8; PARAMS_SIZE as usize];
        let words_of = [
            width,
            height,
            tiles_x,
            u32::from(view.backing),
            MAX_PUSH_FIXED as u32,
            pitch_words,
            edge_shift(scene.view_per_pixel, scene.sprite_scale),
            u32::from(tagged),
        ];
        for (word, value) in params.as_chunks_mut::<4>().0.iter_mut().zip(words_of) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        gpu.queue.write_buffer(&self.params, 0, &params);
        // Remaps only grow until the atlas starts over, but are small: whole each frame
        self.upload(gpu, Slot::Remaps, scene.remaps.len(), |mut data| {
            data.copy_from_slice(scene.remaps)
        });
        let placed = std::mem::take(&mut self.placed);
        self.upload(gpu, Slot::Placed, placed.len() * PLACED_SIZE, |data| {
            encode(scene, &placed, data)
        });
        self.placed = placed;
        self.upload(gpu, Slot::TileStarts, bins.starts.len() * 4, |mut data| {
            data.copy_from_slice(bytes(&bins.starts))
        });
        self.upload(gpu, Slot::TileCards, bins.total * 4, |mut data| {
            for row in &bins.rows {
                let (mut part, rest) = data.split_at(row.len() * 4);
                part.copy_from_slice(bytes(row));
                data = rest;
            }
        });
        self.reserve(gpu, Slot::Frame, frame_size);
        self.reserve(gpu, Slot::Readback, frame_size);
        let buffer = |slot: Slot| self.buffers[slot as usize].as_ref().unwrap();

        let bind_group = self.bind_group.get_or_insert_with(|| {
            let mut entries = vec![self.params.as_entire_binding(), self.atlas.as_entire_binding()];
            entries.extend(
                [
                    Slot::Remaps,
                    Slot::Placed,
                    Slot::TileStarts,
                    Slot::TileCards,
                    Slot::Frame,
                ]
                .map(|slot| buffer(slot).as_entire_binding()),
            );
            let entries: Vec<_> = entries
                .into_iter()
                .enumerate()
                .map(|(binding, resource)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource,
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scene"),
                layout: &self.layout,
                entries: &entries,
            })
        });

        let (frame, readback) = (buffer(Slot::Frame), buffer(Slot::Readback));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("scene") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scene"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &*bind_group, &[]);
            pass.dispatch_workgroups(tiles_x, tiles_y, 1);
        }
        encoder.copy_buffer_to_buffer(frame, 0, readback, 0, frame_size);
        gpu.queue.submit([encoder.finish()]);
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(GpuError::Validation(error.to_string()));
        }

        // Straight from the mapped buffer into the game's rows
        let (width, pitch) = (width as usize, output.pitch);
        gpu.read_with(readback, frame_size, |indices| {
            if let Some(filter) = output.filter {
                filter.apply(indices, stride, width, output.pixels, pitch);
            } else {
                for (row, line) in indices.chunks_exact(stride).take(height as usize).enumerate() {
                    output.pixels[row * pitch..row * pitch + width].copy_from_slice(&line[..width]);
                }
            }
        })?;
        Ok(())
    }
}

/// Each tile's cards, in the scene's order: `cards[starts[tile]..starts[tile + 1]]`, the cards a row of tiles at a
/// time (`rows`, `total` in all)
struct Bins {
    starts: Vec<u32>,
    rows: Vec<Vec<u32>>,
    total: usize,
}

/// Bins on threads: runs of cards onto rows of tiles, then each row's onto its tiles
fn bin(placed: &[Placed], tiles_x: u32, tiles_y: u32) -> Bins {
    let tile = |at: i32| (at as u32 / TILE) as usize;
    let runs = crate::parallel::runs(placed, BIN_RUN, |first, placed| {
        let mut lists = vec![Vec::new(); tiles_y as usize];
        for (index, p) in placed.iter().enumerate().filter(|(_, p)| p.shows()) {
            for list in &mut lists[tile(p.top)..=tile(p.bottom - 1)] {
                list.push((first + index) as u32);
            }
        }
        lists
    });
    let rows: Vec<usize> = (0..tiles_y as usize).collect();
    let binned = crate::parallel::runs(&rows, 1, |_, rows| {
        rows.iter()
            .map(|&row| {
                let cards = || runs.iter().flat_map(|run| &run[row]).map(|&k| (k, &placed[k as usize]));
                let mut starts = vec![0u32; tiles_x as usize + 1];
                for (_, p) in cards() {
                    for x in tile(p.left)..=tile(p.right - 1) {
                        starts[x + 1] += 1;
                    }
                }
                for x in 0..tiles_x as usize {
                    starts[x + 1] += starts[x];
                }
                let mut next = starts.clone();
                let mut list = vec![0u32; starts[tiles_x as usize] as usize];
                for (k, p) in cards() {
                    for x in tile(p.left)..=tile(p.right - 1) {
                        list[next[x] as usize] = k;
                        next[x] += 1;
                    }
                }
                (starts, list)
            })
            .collect::<Vec<_>>()
    });
    let mut bins = Bins {
        starts: Vec::with_capacity((tiles_x * tiles_y) as usize + 1),
        rows: Vec::with_capacity(tiles_y as usize),
        total: 0,
    };
    for (starts, list) in binned.into_iter().flatten() {
        let base = bins.total as u32;
        bins.starts
            .extend(starts[..tiles_x as usize].iter().map(|start| base + start));
        bins.total += list.len();
        bins.rows.push(list);
    }
    bins.starts.push(bins.total as u32);
    bins
}

/// The fewest cards a thread bins or encodes
const BIN_RUN: usize = 2048;

/// The placed cards as the shader's `Placed`, on threads
fn encode(scene: &Scene, placed: &[Placed], mut out: wgpu::WriteOnly<'_, [u8]>) {
    let mut work = Vec::new();
    for run in placed.chunks(BIN_RUN) {
        let (part, rest) = out.split_at(run.len() * PLACED_SIZE);
        work.push((run, part));
        out = rest;
    }
    crate::parallel::for_each(work, |(run, mut part)| {
        let mut bytes = vec![0u8; run.len() * PLACED_SIZE];
        for (p, card) in run.iter().zip(bytes.as_chunks_mut::<PLACED_SIZE>().0) {
            encode_card(scene, p, card);
        }
        part.copy_from_slice(&bytes);
    });
}

fn encode_card(scene: &Scene, p: &Placed, out: &mut [u8; PLACED_SIZE]) {
    let card = &scene.cards[p.card];
    let (wide, narrow) = out.split_at_mut(12 * 8);
    for (word, c) in wide
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(p.to_sprite.iter().chain(&p.fold))
    {
        *word = c.to_le_bytes();
    }
    let column = ((card.flags >> COLUMN_SHIFT) + 1).min(0xFFFF);
    let flags = if card.flags & BLENDED != 0 { 0x10000 } else { 0 }
        | if card.flags & BLEND_SOURCE != 0 { 0x20000 } else { 0 }
        | if p.narrow { 0x40000 } else { 0 }
        | if card.flags & GROUND != 0 { 0x80000 } else { 0 }
        | if card.flags & SURFACE != 0 { 0x100000 } else { 0 }
        | if p.under_size != 0 { 0x200000 } else { 0 }
        | if p.dither != 0 { 0x400000 } else { 0 }
        | if p.dither & 1 != 0 { 0x800000 } else { 0 }
        | if card.flags & TERRAIN != 0 { 0x1000000 } else { 0 };
    let fields = [
        p.left,
        p.top,
        p.right,
        p.bottom,
        p.push,
        p.push_x,
        p.push_y,
        (u32::from(card.atlas_y) * ATLAS_SIZE + u32::from(card.atlas_x)) as i32,
        (u32::from(card.width) | u32::from(card.height) << 16) as i32,
        (column | flags) as i32,
        card.remap as i32,
        card.remap_size as i32,
        p.under_origin as i32,
        p.under_size as i32,
        p.under_offset[0],
        p.under_offset[1],
    ];
    for (word, field) in narrow.as_chunks_mut::<4>().0.iter_mut().zip(fields) {
        *word = field.to_le_bytes();
    }
}

/// Words as the GPU's bytes: the same in memory on little-endian machines, the only ones the plugin runs on
fn bytes(words: &[u32]) -> &[u8] {
    const { assert!(cfg!(target_endian = "little")) };
    // u8 has no alignment, and the bytes are the words' own
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::tests::gpu;
    use crate::reference::{ReferenceRenderer, random};

    // Draws with both renderers and finds no pixel apart
    fn compare(renderer: &mut SceneRenderer, gpu: &Gpu, owned: &random::Owned, what: &str) {
        let view = owned.view;
        let pitch = view.width as usize + 5;
        let len = pitch * view.height as usize;
        let mut expected = vec![0xEE; len];
        let mut actual = vec![0xEE; len];
        ReferenceRenderer::default().draw(&owned.scene(), &view, owned.eye, &mut expected, pitch);
        renderer
            .draw(gpu, &owned.scene(), &view, owned.eye, &mut actual, pitch)
            .unwrap();
        let apart = expected.iter().zip(&actual).filter(|(a, b)| a != b).count();
        assert_eq!(apart, 0, "{what}: {apart} bytes apart");
    }

    // A device without 64-bit shader integers (software adapters) falls back to the reference renderer: skip
    fn renderer(gpu: &Gpu) -> Option<SceneRenderer> {
        match SceneRenderer::new(gpu) {
            Ok(renderer) => Some(renderer),
            Err(error) if std::env::var_os("CS3D_RENDERER_REQUIRE_GPU").is_none() => {
                eprintln!("skipping: {error}");
                None
            }
            Err(error) => panic!("{error}"),
        }
    }

    #[test]
    fn random_scenes_match_the_reference() {
        let Some(gpu) = gpu() else { return };
        let Some(mut renderer) = renderer(&gpu) else { return };
        // Odd sizes leave partial tiles and a partial last word
        for (seed, (width, height, cards)) in [(1, 1, 1), (37, 23, 40), (320, 200, 800), (643, 481, 3000)]
            .into_iter()
            .cycle()
            .take(24)
            .enumerate()
        {
            // Half with sloped ground
            let owned = match seed % 2 {
                0 => random::scene(seed as u64, width, height, cards),
                _ => random::ground_scene(seed as u64, width, height, cards),
            };
            compare(&mut renderer, &gpu, &owned, &format!("seed {seed}, {width}×{height}"));
        }
    }

    #[test]
    fn filtered_terrain_matches_across_columns_and_blends() {
        let Some(gpu) = gpu() else { return };
        let Some(mut renderer) = renderer(&gpu) else { return };
        let mut owned = random::ground_scene(37, 321, 201, 1300);
        for card in &mut owned.cards {
            if card.flags & GROUND != 0 {
                card.flags |= TERRAIN;
            }
        }
        let mut terrain = crate::terrain::Terrain::default();
        let eye = Eye {
            x: 0.08,
            ..Eye::default()
        };
        let filter = terrain.prepare(eye, || Some(std::array::from_fn(|n| (n / 4) as u8)));
        let pitch = 327;
        let mut original = vec![0xEE; pitch * 200 + 321];
        let mut expected = original.clone();
        let mut actual = original.clone();
        let mut cpu = ReferenceRenderer::default();
        cpu.draw(&owned.scene(), &owned.view, eye, &mut original, pitch);
        cpu.draw_into(
            &owned.scene(),
            &owned.view,
            eye,
            &mut crate::terrain::Output {
                pixels: &mut expected,
                pitch,
                filter,
            },
        );
        renderer
            .draw_into(
                &gpu,
                &owned.scene(),
                &owned.view,
                eye,
                &mut crate::terrain::Output {
                    pixels: &mut actual,
                    pitch,
                    filter,
                },
            )
            .unwrap();
        assert!(expected != original, "the filter changed terrain");
        assert!(actual == expected, "GPU tags or output differ");
    }

    #[test]
    fn the_64_bit_path_matches_the_reference() {
        let Some(gpu) = gpu() else { return };
        let Some(mut renderer) = renderer(&gpu) else { return };
        renderer.wide_only = true;
        for seed in 0..8 {
            let owned = random::ground_scene(seed, 643, 481, 3000);
            compare(&mut renderer, &gpu, &owned, &format!("seed {seed}"));
        }
    }

    #[test]
    fn uploads_only_the_rows_drawn_into() {
        let Some(gpu) = gpu() else { return };
        let Some(mut renderer) = renderer(&gpu) else { return };
        let mut owned = random::scene(5, 320, 200, 1000);
        compare(&mut renderer, &gpu, &owned, "first");
        // New sprites further down the atlas, which the cards now show, and old rows changed on the CPU only
        let row = ATLAS_SIZE as usize;
        for y in 0..64 {
            owned.atlas.copy_within(y * row..y * row + 3000, (500 + y) * row);
        }
        owned.atlas[..64 * row].fill(0xFF);
        for card in &mut owned.cards {
            card.atlas_y += 500;
        }
        let matches = |renderer: &mut SceneRenderer, owned: &random::Owned, rows| {
            let view = owned.view;
            let mut expected = vec![0; (view.width * view.height) as usize];
            let mut actual = expected.clone();
            let scene = Scene {
                atlas_changed: rows,
                ..owned.scene()
            };
            ReferenceRenderer::default().draw(&scene, &view, owned.eye, &mut expected, view.width as usize);
            renderer
                .draw(&gpu, &scene, &view, owned.eye, &mut actual, view.width as usize)
                .unwrap();
            expected == actual
        };
        assert!(matches(&mut renderer, &owned, 500..564), "the new rows went up");
        for card in &mut owned.cards {
            card.atlas_y -= 500;
        }
        assert!(!matches(&mut renderer, &owned, 0..0), "the GPU kept the old rows");
    }

    #[test]
    fn at_rest_and_without_sprites_match_the_reference() {
        let Some(gpu) = gpu() else { return };
        let Some(mut renderer) = renderer(&gpu) else { return };
        let mut owned = random::scene(99, 320, 200, 1000);
        owned.eye = Eye::default();
        compare(&mut renderer, &gpu, &owned, "at rest");
        owned.atlas = Vec::new();
        compare(&mut renderer, &gpu, &owned, "no atlas");
        owned.cards.clear();
        compare(&mut renderer, &gpu, &owned, "no cards");
    }

    /// The plugin's choice of renderer (PLAN M8): `cargo test --release measure -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn measure() {
        use std::time::{Duration, Instant};
        let Some(gpu) = gpu() else { return };
        let Some(mut renderer) = renderer(&gpu) else { return };
        let mut reference = ReferenceRenderer::default();
        // About 8,000 images a 1080p frame at full zoom, as in game; more with the area
        for (width, height) in [(1920, 1080), (2560, 1440), (3840, 2160)] {
            let cards = (8000 * u64::from(width * height) / (1920 * 1080)) as usize;
            let owned = random::full_zoom(7, width, height, cards);
            let mut out = vec![0; (width * height) as usize];
            // As in game, no new sprites most frames
            let (scene, view) = (
                Scene {
                    atlas_changed: 0..0,
                    ..owned.scene()
                },
                owned.view,
            );
            renderer
                .draw(&gpu, &owned.scene(), &view, owned.eye, &mut out, width as usize)
                .unwrap();
            let median = |mut times: Vec<Duration>| {
                times.sort();
                times[times.len() / 2]
            };
            let time = |draw: &mut dyn FnMut(&mut [u8])| {
                let mut out = out.clone();
                draw(&mut out);
                median(
                    (0..15)
                        .map(|_| {
                            let start = Instant::now();
                            draw(&mut out);
                            start.elapsed()
                        })
                        .collect(),
                )
            };
            let cpu = time(&mut |out| reference.draw(&scene, &view, owned.eye, out, width as usize));
            let gpu_time = time(&mut |out| {
                renderer
                    .draw(&gpu, &scene, &view, owned.eye, out, width as usize)
                    .unwrap()
            });
            out.fill(0);
            println!("{width}×{height}, {cards} cards: CPU {cpu:.2?}, GPU {gpu_time:.2?}");
        }
    }

    #[test]
    fn bins_keep_the_scenes_order() {
        let at = |left, top, right, bottom| Placed {
            to_sprite: [0; 9],
            push: 0,
            push_x: 0,
            push_y: 0,
            fold: [0; 3],
            left,
            top,
            right,
            bottom,
            card: 0,
            narrow: false,
            edge_shift: 0,
            under_origin: 0,
            under_size: 0,
            under_offset: [0; 2],
            dither: 0,
        };
        // 2×2 tiles: one card over all, one in the last, one on the first's last pixel
        let bins = bin(&[at(0, 0, 32, 32), at(16, 16, 17, 17), at(15, 15, 16, 16)], 2, 2);
        assert_eq!(bins.starts, [0, 2, 3, 4, 6]);
        assert_eq!(bins.rows.concat(), [0, 2, 0, 0, 0, 1]);
        assert_eq!(bins.total, 6);
    }
}
