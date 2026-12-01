//! Fast background compositing: quarter-resolution blur fused with a
//! row-parallel bilinear upsample + fixed-point alpha blend.
//!
//! Compared with "blur -> upsample to full-res buffer -> blend" this never
//! materialises the full-resolution blurred frame and uses all cores.

use rayon::prelude::*;

use crate::effects::{fast_blur_rgb, resize_rgb_bilinear, RgbFrame};

/// Row-parallel `fg = fg*a + bg*(1-a)` (u16 fixed point, alpha 1 / 0 are bit-exact).
pub fn alpha_blend_rows(fg: &mut RgbFrame, bg: &RgbFrame, alpha: &[f32]) {
    let w = fg.width;
    fg.data
        .par_chunks_mut(w * 3)
        .zip(bg.data.par_chunks(w * 3))
        .zip(alpha.par_chunks(w))
        .for_each(|((f, b), a)| {
            for (x, &aw) in a.iter().enumerate() {
                let av = (aw.clamp(0.0, 1.0) * 256.0) as u16;
                let inv = 256 - av;
                for c in 0..3 {
                    let i = x * 3 + c;
                    f[i] = ((u16::from(f[i]) * av + u16::from(b[i]) * inv) >> 8) as u8;
                }
            }
        });
}

/// Blur the background of `work` (radius at 1/4 resolution) and composite the
/// subject back through `alpha`.
pub fn blur_composite(work: &mut RgbFrame, alpha: &[f32], radius: usize) {
    let (w, h) = (work.width, work.height);
    if w == 0 || h == 0 || alpha.len() < w * h {
        return;
    }
    let (bw, bh) = ((w / 4).max(160).min(w), (h / 4).max(90).min(h));
    let small = resize_rgb_bilinear(work, bw, bh);
    let blurred = fast_blur_rgb(&small, radius);
    let sx = bw as f32 / w as f32;
    let sy = bh as f32 / h as f32;
    // Per-column source index and 8.8 weight, computed once per frame.
    let cols: Vec<(usize, usize, u32)> = (0..w)
        .map(|x| {
            let s = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (bw - 1) as f32);
            let x0 = s.floor() as usize;
            (
                x0 * 3,
                (x0 + 1).min(bw - 1) * 3,
                ((s - x0 as f32) * 256.0) as u32,
            )
        })
        .collect();
    work.data
        .par_chunks_mut(w * 3)
        .zip(alpha.par_chunks(w))
        .enumerate()
        .for_each(|(y, (row, a))| {
            let s = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (bh - 1) as f32);
            let y0 = s.floor() as usize;
            let y1 = (y0 + 1).min(bh - 1);
            let fy = ((s - y0 as f32) * 256.0) as u32;
            let r0 = &blurred.data[y0 * bw * 3..(y0 + 1) * bw * 3];
            let r1 = &blurred.data[y1 * bw * 3..(y1 + 1) * bw * 3];
            for (x, &aw) in a.iter().enumerate() {
                let av = (aw.clamp(0.0, 1.0) * 256.0) as u16;
                if av == 256 {
                    continue; // fully foreground: bit-exact passthrough
                }
                let inv = 256 - av;
                let (i0, i1, fx) = cols[x];
                for c in 0..3 {
                    let top = u32::from(r0[i0 + c]) * (256 - fx) + u32::from(r0[i1 + c]) * fx;
                    let bot = u32::from(r1[i0 + c]) * (256 - fx) + u32::from(r1[i1 + c]) * fx;
                    let bgv = ((top * (256 - fy) + bot * fy + 32_768) >> 16).min(255) as u16;
                    let i = x * 3 + c;
                    row[i] = ((u16::from(row[i]) * av + bgv * inv) >> 8) as u8;
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn textured(w: usize, h: usize) -> RgbFrame {
        let mut f = RgbFrame::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                f.data[p] = ((x * 255) / w) as u8;
                f.data[p + 1] = ((y * 255) / h) as u8;
                f.data[p + 2] = (((x / 8 + y / 8) % 2) * 200) as u8 + 20;
            }
        }
        f
    }

    fn psnr(a: &RgbFrame, b: &RgbFrame) -> f64 {
        let mse = a
            .data
            .iter()
            .zip(&b.data)
            .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
            .sum::<f64>()
            / a.data.len() as f64;
        if mse == 0.0 {
            return 99.0;
        }
        10.0 * (255.0f64 * 255.0 / mse).log10()
    }

    fn old_path(work: &RgbFrame, alpha: &[f32], radius: usize) -> RgbFrame {
        let mut out = work.clone();
        let small = resize_rgb_bilinear(work, (work.width / 4).max(160), (work.height / 4).max(90));
        let blurred_small = fast_blur_rgb(&small, radius);
        let blurred = resize_rgb_bilinear(&blurred_small, work.width, work.height);
        crate::effects::alpha_blend_in_place(&mut out, &blurred, alpha);
        out
    }

    #[test]
    fn matches_reference_blur_within_psnr_35() {
        let f = textured(640, 360);
        let alpha: Vec<f32> = (0..640 * 360).map(|i| (i % 640) as f32 / 640.0).collect();
        let mut fast = f.clone();
        blur_composite(&mut fast, &alpha, 6);
        let reference = old_path(&f, &alpha, 6);
        let p = psnr(&fast, &reference);
        assert!(p >= 35.0, "psnr {p}");
    }

    #[test]
    fn alpha_one_is_bit_exact_foreground_alpha_zero_is_background() {
        let f = textured(320, 180);
        let mut fg = f.clone();
        blur_composite(&mut fg, &vec![1.0; 320 * 180], 5);
        assert_eq!(fg.data, f.data);

        let mut bgonly = f.clone();
        blur_composite(&mut bgonly, &vec![0.0; 320 * 180], 5);
        let reference = old_path(&f, &vec![0.0; 320 * 180], 5);
        assert!(psnr(&bgonly, &reference) >= 45.0);

        let bg = textured(320, 180);
        let mut a = f.clone();
        alpha_blend_rows(&mut a, &bg, &vec![0.0; 320 * 180]);
        assert_eq!(a.data, bg.data);
        let mut b = f.clone();
        alpha_blend_rows(&mut b, &bg, &vec![1.0; 320 * 180]);
        assert_eq!(b.data, f.data);
    }

    /// `cargo test -p nvb-video --release -- --ignored --nocapture composite_speed`
    #[test]
    #[ignore]
    fn composite_speed() {
        let f = textured(1280, 720);
        let alpha: Vec<f32> = (0..1280 * 720)
            .map(|i| (i % 1280) as f32 / 1280.0)
            .collect();
        let t = std::time::Instant::now();
        for _ in 0..50 {
            let mut w = f.clone();
            blur_composite(&mut w, &alpha, 6);
        }
        let new_ms = t.elapsed().as_secs_f64() * 20.0;
        let t = std::time::Instant::now();
        for _ in 0..50 {
            let _ = old_path(&f, &alpha, 6);
        }
        let old_ms = t.elapsed().as_secs_f64() * 20.0;
        println!("720p blur+composite: old {old_ms:.2} ms, new {new_ms:.2} ms");
        assert!(new_ms < old_ms);
    }
}
