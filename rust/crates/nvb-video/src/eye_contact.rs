//! Eye Contact: iris gaze redirection toward the socket centre.
//!
//! Port of `nv_broadcast/video_effects.py::_apply_eye_contact_np`: a Gaussian
//! displacement field around the destination iris, constrained to the eye
//! aperture ellipse, applied with a bilinear backward warp. Blinks (EAR < 0.16)
//! and, with `look_away`, far-off gaze (offset > 0.42) are left untouched.

use crate::effects::RgbFrame;
use crate::face::FaceLandmarks;

/// `(outer, inner, top, bottom, iris centre, iris ring)` per eye (MediaPipe indices).
const EYES: [(usize, usize, usize, usize, usize, [usize; 4]); 2] = [
    (33, 133, 159, 145, 468, [469, 470, 471, 472]),
    (362, 263, 386, 374, 473, [474, 475, 476, 477]),
];

fn sample(src: &[u8], w: usize, h: usize, x: f32, y: f32, c: usize) -> f32 {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let p = |xx: usize, yy: usize| f32::from(src[(yy * w + xx) * 3 + c]);
    (p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx) * (1.0 - fy)
        + (p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx) * fy
}

pub fn apply_eye_contact(frame: &mut RgbFrame, lm: &FaceLandmarks, strength: f32, look_away: bool) {
    if strength <= 0.02 || lm.pts.len() < 478 {
        return;
    }
    let (w, h) = (frame.width, frame.height);
    if w < 8 || h < 8 {
        return;
    }
    let s = strength.clamp(0.0, 1.0);
    let src = frame.data.clone();
    let pt = |i: usize| (lm.pts[i][0] * w as f32, lm.pts[i][1] * h as f32);

    for (p_l, p_r, p_t, p_b, p_iris, ring) in EYES {
        let (lx, ly) = pt(p_l);
        let (rx, ry) = pt(p_r);
        let (tx, ty) = pt(p_t);
        let (bx, by) = pt(p_b);
        let (ix, iy) = pt(p_iris);
        let eye_w = (rx - lx).hypot(ry - ly);
        let eye_h = (bx - tx).hypot(by - ty);
        if eye_w < 10.0 || eye_h < 3.0 || eye_h / eye_w.max(1.0) < 0.16 {
            continue;
        }
        let cx = (lx + rx) * 0.5;
        let cy = (ty + by) * 0.5;
        let (dx, dy) = (cx - ix, cy - iy);
        let norm = (dx / eye_w).hypot(dy / eye_h.max(1.0));
        if (look_away && norm > 0.42) || norm < 0.03 {
            continue;
        }
        let rad = ring
            .iter()
            .map(|&r| {
                let (qx, qy) = pt(r);
                (qx - ix).hypot(qy - iy)
            })
            .sum::<f32>()
            / 4.0;
        let rad = (rad * 1.15).clamp(3.5, (eye_w * 0.32).max(3.5));
        let shift_x = (dx * 0.65 * s).clamp(-eye_w * 0.18, eye_w * 0.18);
        let shift_y = (dy * 0.65 * s).clamp(-eye_h * 0.25, eye_h * 0.25);

        let x0 = ((cx - eye_w * 0.65) as i64).max(0) as usize;
        let y0 = ((cy - eye_h * 0.9 - 2.0) as i64).max(0) as usize;
        let x1 = ((cx + eye_w * 0.65) as i64).clamp(0, w as i64) as usize;
        let y1 = ((cy + eye_h * 0.9 + 2.0) as i64).clamp(0, h as i64) as usize;
        if x1 < x0 + 8 || y1 < y0 + 6 {
            continue;
        }
        let (dest_x, dest_y) = (ix - x0 as f32 + shift_x, iy - y0 as f32 + shift_y);
        let denom = (rad * 1.35).powi(2).max(4.0);
        for y in y0..y1 {
            for x in x0..x1 {
                let (lxp, lyp) = ((x - x0) as f32, (y - y0) as f32);
                let d2 = ((lxp - dest_x).powi(2) + (lyp - dest_y).powi(2)) / denom;
                let weight = (-d2).exp();
                let ex = (lxp - (cx - x0 as f32)) / (eye_w * 0.46).max(2.0);
                let ey = (lyp - (cy - y0 as f32)) / (eye_h * 0.62).max(2.0);
                let mask = (1.0 - (ex * ex + ey * ey)).clamp(0.0, 1.0);
                let w_eff = weight * mask.sqrt();
                if w_eff <= 1e-4 {
                    continue;
                }
                // Backward warp, sampling the ROI-local source with border replicate.
                let sx = (lxp - shift_x * w_eff).clamp(0.0, (x1 - x0 - 1) as f32) + x0 as f32;
                let sy = (lyp - shift_y * w_eff).clamp(0.0, (y1 - y0 - 1) as f32) + y0 as f32;
                let o = (y * w + x) * 3;
                for c in 0..3 {
                    frame.data[o + c] = sample(&src, w, h, sx, sy, c).round() as u8;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::FaceBox;

    const W: usize = 200;
    const H: usize = 120;

    /// Left eye socket centred at (80, 60), 40x16 px; iris `off` px right of centre.
    fn scene(iris_off: f32) -> (RgbFrame, FaceLandmarks) {
        let mut f = RgbFrame::new(W, H);
        f.data.fill(150); // skin-ish grey
        let iris_x = 80.0 + iris_off;
        for y in 0..H {
            for x in 0..W {
                let ex = (x as f32 - 80.0) / 18.0;
                let ey = (y as f32 - 60.0) / 7.5;
                let p = (y * W + x) * 3;
                if ex * ex + ey * ey <= 1.0 {
                    let d = ((x as f32 - iris_x).powi(2) + (y as f32 - 60.0).powi(2)).sqrt();
                    let v = if d <= 5.0 { 20 } else { 240 };
                    f.data[p..p + 3].fill(v);
                }
            }
        }
        let mut pts = vec![[0.5f32; 2]; 478];
        let n = |x: f32, y: f32| [x / W as f32, y / H as f32];
        pts[33] = n(60.0, 60.0);
        pts[133] = n(100.0, 60.0);
        pts[159] = n(80.0, 52.0);
        pts[145] = n(80.0, 68.0);
        pts[468] = n(iris_x, 60.0);
        for (k, (ox, oy)) in [(5.0, 0.0), (0.0, 5.0), (-5.0, 0.0), (0.0, -5.0)]
            .into_iter()
            .enumerate()
        {
            pts[469 + k] = n(iris_x + ox, 60.0 + oy);
        }
        // Right eye far away from the scene content, gaze centred => skipped.
        pts[362] = n(140.0, 100.0);
        pts[263] = n(180.0, 100.0);
        pts[386] = n(160.0, 92.0);
        pts[374] = n(160.0, 108.0);
        pts[473] = n(160.0, 100.0);
        for (k, (ox, oy)) in [(5.0, 0.0), (0.0, 5.0), (-5.0, 0.0), (0.0, -5.0)]
            .into_iter()
            .enumerate()
        {
            pts[474 + k] = n(160.0 + ox, 100.0 + oy);
        }
        let lm = FaceLandmarks {
            pts,
            bbox: FaceBox {
                cx: 0.5,
                cy: 0.5,
                w: 0.5,
                h: 0.5,
            },
            score: 1.0,
        };
        (f, lm)
    }

    fn iris_centroid(f: &RgbFrame) -> f32 {
        let (mut sx, mut n) = (0.0, 0.0);
        for y in 52..69 {
            for x in 62..99 {
                if f.data[(y * W + x) * 3] < 100 {
                    sx += x as f32;
                    n += 1.0;
                }
            }
        }
        sx / n
    }

    #[test]
    fn iris_moves_toward_socket_centre_and_outside_is_bit_exact() {
        let (orig, lm) = scene(6.0);
        let before = iris_centroid(&orig);
        let mut out = orig.clone();
        apply_eye_contact(&mut out, &lm, 1.0, true);
        let after = iris_centroid(&out);
        assert!(
            before - after > 1.5 && before - after < 5.5,
            "{before} -> {after}"
        );
        // ROI is x 54..106, y 43..77; everything outside must be untouched.
        for y in 0..H {
            for x in 0..W {
                if !(54..106).contains(&x) || !(43..77).contains(&y) {
                    let p = (y * W + x) * 3;
                    assert_eq!(out.data[p..p + 3], orig.data[p..p + 3], "({x},{y})");
                }
            }
        }
    }

    #[test]
    fn centred_gaze_far_gaze_and_zero_strength_are_noops() {
        let (orig, lm) = scene(0.0);
        let mut out = orig.clone();
        apply_eye_contact(&mut out, &lm, 1.0, true);
        assert_eq!(out.data, orig.data);
        let (orig, lm) = scene(18.0); // offset 0.45 > 0.42 with look_away
        let mut out = orig.clone();
        apply_eye_contact(&mut out, &lm, 1.0, true);
        assert_eq!(out.data, orig.data);
        let (orig, lm) = scene(6.0);
        let mut out = orig.clone();
        apply_eye_contact(&mut out, &lm, 0.0, true);
        assert_eq!(out.data, orig.data);
    }

    #[test]
    fn closed_eye_is_never_warped() {
        let (orig, mut lm) = scene(6.0);
        lm.pts[159] = [80.0 / W as f32, 59.0 / H as f32];
        lm.pts[145] = [80.0 / W as f32, 61.0 / H as f32]; // EAR 0.05
        let mut out = orig.clone();
        apply_eye_contact(&mut out, &lm, 1.0, true);
        assert_eq!(out.data, orig.data);
    }
}
