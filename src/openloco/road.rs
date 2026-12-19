//! OpenLoco sorts even steep roads in a one-unit-high box. Its API gives no road type,
//! and object image IDs vary by save. Match the straight road paint box, tile origin and
//! sprite extent together. Unlike the terrain underneath, this works on bridges too.

use super::PaintedImage;

pub(super) fn deck(
    image: &PaintedImage,
    rotation: u32,
    zoom: u32,
    offset: [i32; 2],
    size: [i32; 2],
) -> Option<(i32, i32, [i32; 4])> {
    let [x, y, z] = image.bounds_min;
    let [end_x, end_y, end_z] = image.bounds_max;
    if image.flags != 0 || image.mask != 0 || zoom > 3 || !(0..=1).contains(&(end_z - z)) {
        return None;
    }
    // PaintTile starts from the rear corner. In the rotated axes Paint.cpp's
    // rotateBoundBoxSize subtracts one from each dimension pointing along a positive world axis.
    let (tx, ty) = (x & !31, y & !31);
    let (u, v) = match rotation {
        0 => (tx, ty),
        1 => (ty, -tx - 32),
        2 => (-tx - 32, -ty - 32),
        3 => (-ty - 32, tx),
        _ => return None,
    };
    let local = |x: i32, y: i32| match rotation {
        0 => (x - u, y - v),
        1 => (y - u, -x - v),
        2 => (-x - u, -y - v),
        _ => (-y - u, x - v),
    };
    let (a, b) = local(x, y);
    let (c, d) = local(end_x, end_y);
    if c + a + i32::from(rotation <= 1) != 32 || d + b + i32::from(rotation == 0 || rotation == 3) != 32 {
        return None;
    }
    // PaintRoadCommonData: straight roads are 28×22 at the deck height; ramps
    // are 28×20, two units above the low end. Merged level roads have zero thickness.
    let ramp = match (a, b) {
        (2, 5) | (5, 2) => false,
        (2, 6) | (6, 2) if end_z == z + 1 => true,
        _ => return None,
    };
    let base = z - if ramp { 2 } else { 0 };
    if image.x != v - u || image.y != (u + v) / 2 - base {
        return None;
    }
    // Compare the original sprite's bounds as reported by RendererPlugins::zoomedBox
    // (at zoom zero the game passes the bounds directly).
    let matches = |[left, top, w, h]: [i32; 4]| {
        if zoom == 0 {
            return offset == [left, top] && size == [w, h];
        }
        let axis = |pos: i32, start, length| {
            let relative = (pos & ((1 << zoom) - 1)) + start;
            let round = (1 << zoom) - 1;
            let first = ((relative - round) >> zoom) - 2;
            (first, ((relative + length + round) >> zoom) + 2 - first)
        };
        axis(image.x, left, w) == (offset[0], size[0]) && axis(image.y, top, h) == (offset[1], size[1])
    };
    if !ramp {
        return matches([-30, 1, 60, 29]).then_some((tx, ty, [base; 4]));
    }
    // Stock road sprite bounds (left, top, width, height). A climb away from
    // the viewer is taller, one towards the viewer foreshortened. Gentle slopes
    // have two halves, both drawn from the same base height (TrackData.cpp).
    let profiles: &[(i32, i32, &[[i32; 4]])] = &[
        (16, 0, &[[-30, -15, 60, 45]]),
        (
            0,
            16,
            &[
                [-30, 1, 58, 14],
                [-28, 1, 58, 14],
                [-28, 1, 56, 14],
                [-29, 1, 57, 14],
                [-28, 1, 57, 14],
            ],
        ),
        (8, 0, &[[-30, -7, 60, 37]]),
        (16, 8, &[[-30, -15, 59, 37], [-29, -15, 59, 37], [-30, -15, 60, 37]]),
        (
            0,
            8,
            &[[-30, 1, 59, 22], [-29, 1, 59, 22], [-29, 1, 58, 22], [-30, 1, 60, 21]],
        ),
        (
            8,
            16,
            &[
                [-30, -7, 59, 22],
                [-29, -7, 59, 22],
                [-30, -7, 60, 21],
                [-29, -7, 59, 21],
            ],
        ),
    ];
    let mut candidates = profiles
        .iter()
        .filter(|(_, _, bounds)| bounds.iter().copied().any(matches));
    let &(rear, front, _) = candidates.next()?;
    if candidates.next().is_some() {
        return None; // Indistinguishable after zooming out.
    }
    let mut heights = if a == 2 {
        [rear, front, front, rear]
    } else {
        [rear, rear, front, front]
    };
    heights.rotate_right(rotation as usize);
    Some((tx, ty, heights.map(|h| base + h)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAMP: PaintedImage = PaintedImage {
        x: 32,
        y: 96,
        bounds_min: [130, 166, 50],
        bounds_max: [157, 185, 51],
        image: 1,
        mask: 0,
        flags: 0,
        tile_x: 0,
        tile_y: 0,
        base_height: 0,
    };

    #[test]
    fn rear_climb_meets_both_flats_and_gentle_halves_meet_each_other() {
        let heights = |top, h| deck(&RAMP, 0, 0, [-30, top], [60, h]).unwrap().2;
        assert_eq!(heights(-15, 45), [64, 48, 48, 64]);
        assert_eq!(heights(-7, 37), [56, 48, 48, 56]);
        assert_eq!(heights(-15, 37), [64, 56, 56, 64]);
        let flat = PaintedImage {
            bounds_min: [130, 165, 48],
            bounds_max: [157, 186, 48],
            ..RAMP
        };
        assert_eq!(deck(&flat, 0, 0, [-30, 1], [60, 29]), Some((128, 160, [48; 4])));
    }

    #[test]
    fn rotated_road_keeps_its_world_corners() {
        let rotated = PaintedImage {
            x: -320,
            y: -48,
            bounds_min: [158, 166, 50],
            bounds_max: [130, 185, 51],
            ..RAMP
        };
        assert_eq!(
            deck(&rotated, 1, 0, [-28, 1], [58, 14]),
            Some((128, 160, [64, 48, 48, 64]))
        );
        assert_eq!(
            deck(&RAMP, 0, 1, [-18, -10], [35, 27]),
            Some((128, 160, [64, 48, 48, 64]))
        );
    }

    #[test]
    fn ignores_other_sprites_boxes_and_origins() {
        let detects = |image| deck(&image, 0, 0, [-30, -15], [60, 45]).is_some();
        assert!(!detects(PaintedImage { x: 33, ..RAMP }));
        assert!(!detects(PaintedImage {
            bounds_max: [158, 185, 51],
            ..RAMP
        }));
        assert!(!detects(PaintedImage { mask: 42, ..RAMP }));
        assert!(deck(&RAMP, 0, 0, [-30, -15], [60, 43]).is_none());
    }
}
