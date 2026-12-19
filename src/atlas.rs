//! The sprites, each drawn once by the game into an atlas of palette indices, packed in shelves: left to right, a
//! new shelf below when a row is full. Memory is only touched where sprites are drawn. It remembers the rows placed
//! since they were last taken, for a copy kept on the GPU.

use std::ops::Range;

pub const ATLAS_SIZE: u32 = 8192;
const ATLAS_LEN: usize = (ATLAS_SIZE as usize) * (ATLAS_SIZE as usize);

#[derive(Default)]
pub struct Atlas {
    pixels: Vec<u8>,
    x: u32,
    y: u32,
    shelf_height: u32,
    changed: Range<u32>,
}

impl Atlas {
    /// Room for a width × height sprite, cleared to transparent, or None when full
    pub fn place(&mut self, width: u16, height: u16) -> Option<(u16, u16)> {
        let (width, height) = (u32::from(width), u32::from(height));
        if width == 0 || height == 0 || width > ATLAS_SIZE {
            return None;
        }
        if self.x + width > ATLAS_SIZE {
            self.y += self.shelf_height;
            self.x = 0;
            self.shelf_height = 0;
        }
        if self.y + height > ATLAS_SIZE {
            return None;
        }
        if self.pixels.is_empty() {
            self.pixels = vec![0; ATLAS_LEN];
        }
        let (x, y) = (self.x, self.y);
        self.x += width;
        self.shelf_height = self.shelf_height.max(height);
        self.changed = if self.changed.is_empty() {
            y..y + height
        } else {
            self.changed.start.min(y)..self.changed.end.max(y + height)
        };
        for row in y..y + height {
            let start = (row * ATLAS_SIZE + x) as usize;
            self.pixels[start..start + width as usize].fill(0);
        }
        Some((x as u16, y as u16))
    }

    /// Where (x, y) is, to draw a placed sprite into (ATLAS_SIZE bytes a row)
    pub fn pixels_at(&mut self, x: u16, y: u16) -> &mut [u8] {
        let start = usize::from(y) * ATLAS_SIZE as usize + usize::from(x);
        &mut self.pixels[start..]
    }

    /// Copy a sprite onto a newly placed one, leaving the earlier layers where transparent.
    pub fn overlay(&mut self, from: (u16, u16), to: (u16, u16), width: i32, height: i32) {
        let start = |(x, y)| usize::from(y) * ATLAS_SIZE as usize + usize::from(x);
        let (src, dst) = (start(from), start(to));
        for row in 0..height as usize {
            let offset = row * ATLAS_SIZE as usize;
            for x in offset..offset + width as usize {
                let index = self.pixels[src + x];
                if index != 0 {
                    self.pixels[dst + x] = index;
                }
            }
        }
    }

    /// A placed sprite's room cleared again, to be drawn anew (its rows count as placed)
    pub fn redraw(&mut self, x: u16, y: u16, width: i32, height: i32) -> &mut [u8] {
        let (x, y) = (u32::from(x), u32::from(y));
        let (width, height) = (width.max(0) as u32, height.max(0) as u32);
        for row in y..(y + height).min(ATLAS_SIZE) {
            let start = (row * ATLAS_SIZE + x) as usize;
            self.pixels[start..start + width as usize].fill(0);
        }
        self.changed = if self.changed.is_empty() {
            y..y + height
        } else {
            self.changed.start.min(y)..self.changed.end.max(y + height)
        };
        self.pixels_at(x as u16, y as u16)
    }

    /// All the indices, row by row (empty before the first sprite)
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// The rows placed since the last call (empty for none)
    pub fn take_changed(&mut self) -> Range<u32> {
        std::mem::take(&mut self.changed)
    }

    /// Past three quarters full, it's time to start over
    pub fn nearly_full(&self) -> bool {
        self.y + self.shelf_height > ATLAS_SIZE * 3 / 4
    }

    /// Starts over, empty (the memory is kept)
    pub fn clear(&mut self) {
        self.x = 0;
        self.y = 0;
        self.shelf_height = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_in_shelves() {
        let mut atlas = Atlas::default();
        assert!(atlas.pixels().is_empty());
        assert_eq!(atlas.place(8000, 10), Some((0, 0)));
        assert_eq!(atlas.place(100, 4), Some((8000, 0)));
        assert_eq!(atlas.place(200, 4), Some((0, 10)), "a new shelf below the tallest");
        assert_eq!(atlas.place(0, 4), None);
    }

    #[test]
    fn remembers_the_rows_placed() {
        let mut atlas = Atlas::default();
        assert!(atlas.take_changed().is_empty());
        atlas.place(8000, 10);
        atlas.place(300, 4);
        assert_eq!(atlas.take_changed(), 0..14, "the second on a shelf of its own");
        assert!(atlas.take_changed().is_empty());
        let (x, y) = atlas.place(2, 2).unwrap();
        atlas.pixels_at(x, y)[0] = 9;
        atlas.take_changed();
        assert_eq!(atlas.redraw(x, y, 2, 2)[0], 0, "cleared to draw again");
        assert_eq!(atlas.take_changed(), y as u32..y as u32 + 2);
        atlas.clear();
        atlas.place(2, 3);
        assert_eq!(atlas.take_changed(), 0..3, "started over, rows are placed again");
    }

    #[test]
    fn clears_what_it_places_and_fills_up() {
        let mut atlas = Atlas::default();
        let (x, y) = atlas.place(2, 2).unwrap();
        atlas.pixels_at(x, y)[..2].fill(7);
        atlas.clear();
        assert_eq!(atlas.place(2, 2), Some((0, 0)));
        assert_eq!(&atlas.pixels()[..2], &[0, 0], "cleared again");
        assert!(!atlas.nearly_full());
        assert!(atlas.place(8192, 7000).is_some());
        assert!(atlas.nearly_full());
        assert_eq!(atlas.place(1, 2000), None);
    }
}
