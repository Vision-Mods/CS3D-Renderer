//! A small screen-space filter for high-contrast ground detail during leans and swings.
//! Both renderers mark visible land in the high byte of the resolved index. Read neighbours
//! from that immutable frame, never from the game's already filtered pixels.

use crate::camera::Eye;

#[derive(Default)]
pub(crate) struct Terrain {
    palette: Vec<u8>,
    luma: Vec<i32>,
    shades: Vec<[u8; 33]>,
    strength: i32,
}

// Stay in the games' ordinary colour ramps, away from reserved and animated colours.
const COLOURS: std::ops::Range<usize> = 10..226;

impl Terrain {
    // Ease back to the game's exact indices as the eye settles. A steady pan holds the
    // eye off centre, so use the lean itself, not its frame-to-frame change.
    pub fn prepare(&mut self, eye: Eye, palette: impl FnOnce() -> Option<[u8; 1024]>) -> Option<&Self> {
        self.strength = (eye.x.hypot(eye.y) * (64.0 / 0.04)).round().min(64.0) as i32;
        if self.strength == 0 {
            return None;
        }
        let palette = palette()?;
        let stable = &palette[4 * COLOURS.start..4 * COLOURS.end];
        if self.palette != stable {
            self.palette = stable.to_vec();
            let rgb = |i: usize| [0, 1, 2].map(|c| i32::from(palette[4 * i + c]));
            self.luma = (0..256)
                .map(|i| {
                    let [r, g, b] = rgb(i);
                    (r + 2 * g + b) / 4
                })
                .collect();
            self.shades = (0..256).map(|i| [i as u8; 33]).collect();
            // Find lighter and darker shades once, not per pixel. Preserve the centre's
            // hue rather than bleeding grass green into the snow (or vice versa).
            crate::parallel::runs_mut(&mut self.shades[COLOURS], 8, |first, rows| {
                for (n, row) in rows.iter_mut().enumerate() {
                    let i = COLOURS.start + first + n;
                    for (step, shade) in row.iter_mut().enumerate() {
                        if step == 16 {
                            continue;
                        }
                        let [r, g, b] = rgb(i).map(|c| (c + 4 * (step as i32 - 16)).clamp(0, 255));
                        let error = |j: usize| {
                            let [x, y, z] = rgb(j);
                            (r - x).pow(2) + 2 * (g - y).pow(2) + (b - z).pow(2)
                        };
                        let mut best = error(i);
                        for j in COLOURS {
                            let distance = error(j);
                            if distance < best {
                                best = distance;
                                *shade = j as u8;
                            }
                        }
                    }
                }
            });
        }
        Some(self)
    }

    pub fn apply(&self, source: &[u8], stride: usize, width: usize, out: &mut [u8], pitch: usize) {
        let height = out.len().div_ceil(pitch);
        let bands = out.chunks_mut(pitch * 16).enumerate().collect();
        crate::parallel::for_each(bands, |(band, rows)| {
            for (offset, row) in rows.chunks_mut(pitch).enumerate() {
                let y = band * 16 + offset;
                let start = y * stride;
                for (x, pixel) in row[..width].iter_mut().enumerate() {
                    let at = start + 2 * x;
                    let index = source[at] as usize;
                    *pixel = index as u8;
                    if source[at + 1] == 0
                        || x == 0
                        || x + 1 == width
                        || y == 0
                        || y + 1 == height
                        || !COLOURS.contains(&index)
                    {
                        continue;
                    }
                    let centre = self.luma[index];
                    let delta = |n: usize| {
                        let other = source[n] as usize;
                        if source[n + 1] == 0 || !COLOURS.contains(&other) {
                            0
                        } else {
                            self.luma[other] - centre
                        }
                    };
                    let sum = delta(at - 2) + delta(at + 2) + delta(at - stride) + delta(at + stride);
                    // Keep fine shading sharp. Soften high-contrast speckles more than continuous edges;
                    // at most 3/32 from each neighbour, capped at 64 luma units (16 shade steps).
                    if sum.abs() < 64 {
                        continue;
                    }
                    let step = ((3 * sum * self.strength + 4096) >> 13).clamp(-16, 16);
                    *pixel = self.shades[index][(16 + step) as usize];
                }
            }
        });
    }
}

pub(crate) struct Output<'a> {
    pub pixels: &'a mut [u8],
    pub pitch: usize,
    pub filter: Option<&'a Terrain>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fades_with_lean_and_never_samples_across_objects() {
        let mut terrain = Terrain::default();
        let palette = || Some(std::array::from_fn(|n| (n / 4) as u8));
        assert!(
            terrain
                .prepare(Eye::default(), || panic!("no palette at rest"))
                .is_none()
        );
        let mut render = |x, adjacent_tag| {
            let eye = Eye { x, ..Eye::default() };
            let filter = terrain.prepare(eye, palette).unwrap();
            // Padded source and destination, last destination row unpadded.
            let mut pixels = [[32, adjacent_tag]; 12];
            pixels[5] = [192, 1];
            let mut out = [99; 13];
            filter.apply(pixels.as_flattened(), 8, 3, &mut out, 5);
            assert_eq!(&out[3..5], &[99, 99]);
            assert_eq!(out[5], 32);
            out[6]
        };
        assert_eq!(render(0.1, 1), 132);
        assert_eq!(render(0.02, 1), 164);
        assert_eq!(render(0.1, 0), 192);
    }
}
