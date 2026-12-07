//! Framed JPEG preview protocol between `nvb-camera-worker` (writer) and `nvb-daemon` (reader).
//!
//! Wire format lives in `nvb_core::preview` (shared with the daemon reader). The worker
//! writes frames to its stdout (stream mode uses stdout for nothing else) from a
//! dedicated thread fed by a 1-slot channel, so a slow reader never stalls the
//! v4l2loopback path: frames are dropped instead.

use std::io::Write;
use std::sync::mpsc::{sync_channel, SyncSender, TrySendError};
use std::time::{Duration, Instant};

use image::codecs::jpeg::JpegEncoder;
use image::ExtendedColorType;
pub use nvb_core::preview::write_frame;
use rayon::prelude::*;

const PREVIEW_MIN_INTERVAL: Duration = Duration::from_millis(1000 / 30);
const PREVIEW_JPEG_QUALITY: u8 = 70;
/// Preview frames are downscaled to at most this width (the app stage is
/// ~640 px wide); 720p -> 640x360 cuts JPEG encode cost ~4x.
pub const PREVIEW_MAX_WIDTH: usize = 640;

/// Box-downscale packed RGB24 so the width is at most `PREVIEW_MAX_WIDTH`
/// (integer factor, each output pixel averages its source block). Frames
/// already within the cap are returned (cloned) unchanged.
pub fn downscale_for_preview(rgb: &[u8], width: usize, height: usize) -> (Vec<u8>, usize, usize) {
    if width <= PREVIEW_MAX_WIDTH || width == 0 || height == 0 {
        return (rgb.to_vec(), width, height);
    }
    let factor = width.div_ceil(PREVIEW_MAX_WIDTH).max(1);
    let sw = width / factor;
    let sh = height / factor;
    let mut out = vec![0u8; sw * sh * 3];
    out.par_chunks_mut(sw * 3)
        .enumerate()
        .for_each(|(oy, out_row)| {
            for ox in 0..sw {
                let mut acc = [0u32; 3];
                let mut n = 0u32;
                for dy in 0..factor {
                    let sy = oy * factor + dy;
                    if sy >= height {
                        break;
                    }
                    for dx in 0..factor {
                        let sx = ox * factor + dx;
                        if sx >= width {
                            break;
                        }
                        let si = (sy * width + sx) * 3;
                        for c in 0..3 {
                            acc[c] += u32::from(rgb[si + c]);
                        }
                        n += 1;
                    }
                }
                let di = ox * 3;
                let n = n.max(1);
                for c in 0..3 {
                    out_row[di + c] = (acc[c] / n) as u8;
                }
            }
        });
    (out, sw, sh)
}

/// Encode packed RGB24 as JPEG.
pub fn encode_jpeg(rgb: &[u8], width: usize, height: usize, quality: u8) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    JpegEncoder::new_with_quality(&mut out, quality)
        .encode(rgb, width as u32, height as u32, ExtendedColorType::Rgb8)
        .ok()?;
    Some(out)
}

/// Non-blocking, rate-limited (<= 30 fps) preview publisher.
pub struct PreviewSender {
    tx: SyncSender<Vec<u8>>,
    last: Instant,
}

impl PreviewSender {
    /// Spawn a writer thread emitting framed JPEGs to `sink`.
    pub fn spawn<W: Write + Send + 'static>(mut sink: W, width: usize, height: usize) -> Self {
        let (tx, rx) = sync_channel::<Vec<u8>>(1);
        std::thread::spawn(move || {
            while let Ok(rgb) = rx.recv() {
                let (small, sw, sh) = downscale_for_preview(&rgb, width, height);
                let Some(jpeg) = encode_jpeg(&small, sw, sh, PREVIEW_JPEG_QUALITY) else {
                    continue;
                };
                if write_frame(&mut sink, &jpeg)
                    .and_then(|()| sink.flush())
                    .is_err()
                {
                    break;
                }
            }
        });
        Self {
            tx,
            last: Instant::now() - PREVIEW_MIN_INTERVAL,
        }
    }

    /// Offer a frame; drops it if rate-limited or the writer is busy. Never blocks.
    pub fn offer(&mut self, rgb: &[u8]) {
        if self.last.elapsed() < PREVIEW_MIN_INTERVAL {
            return;
        }
        match self.tx.try_send(rgb.to_vec()) {
            Ok(()) => self.last = Instant::now(),
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nvb_core::preview::read_frame;

    #[test]
    fn preview_frame_roundtrip_and_limit() {
        let mut buf = Vec::new();
        write_frame(&mut buf, b"\xff\xd8jpeg\xff\xd9").unwrap();
        let mut r = &buf[..];
        assert_eq!(
            read_frame(&mut r).unwrap().unwrap(),
            b"\xff\xd8jpeg\xff\xd9"
        );
        assert!(read_frame(&mut r).unwrap().is_none()); // clean EOF
        let bad = (9u32 * 1024 * 1024).to_le_bytes().to_vec();
        assert!(read_frame(&mut &bad[..]).is_err());
    }

    #[test]
    fn downscale_for_preview_caps_width_at_640_with_box_average() {
        // 4x4 -> 2x2 (factor 2 via the generic path uses max width 640, so
        // drive the helper with a 1280x720 frame instead).
        let (w, h) = (1280usize, 720usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                rgb[p] = (x % 256) as u8;
                rgb[p + 1] = (y % 256) as u8;
                rgb[p + 2] = 99;
            }
        }
        let (small, sw, sh) = downscale_for_preview(&rgb, w, h);
        assert_eq!((sw, sh), (640, 360));
        // Output pixel (0,0) averages source (0..2, 0..2): r=(0+1+0+1)/4=0 (int div per-term sum/4 = 0), g same.
        assert_eq!(small[0], 0);
        // Output (10,10) averages x=20,21 and y=20,21: r=(20+21+20+21)/4=20 (82/4=20), g=20.
        let p = (10 * sw + 10) * 3;
        assert_eq!(small[p], 20, "r at (10,10)");
        assert_eq!(small[p + 1], 20, "g at (10,10)");
        assert_eq!(small[p + 2], 99);
        // Already-small frames pass through untouched (cloned).
        let (same, sw2, sh2) = downscale_for_preview(&[7u8; 16 * 16 * 3], 16, 16);
        assert_eq!((sw2, sh2), (16, 16));
        assert!(same.iter().all(|&v| v == 7));
    }

    #[test]
    fn preview_interval_is_30fps() {
        assert_eq!(PREVIEW_MIN_INTERVAL, Duration::from_millis(33));
        const { assert!(PREVIEW_MAX_WIDTH <= 640) }
    }

    /// `cargo test -p nvb-camera-worker --release -- --ignored preview_encode_timing --nocapture`
    #[test]
    #[ignore]
    fn preview_encode_timing() {
        use std::time::Instant;
        if let Ok(path) = std::env::var("NVB_PREVIEW_BENCH_PNG") {
            let img = image::open(&path).unwrap().to_rgb8();
            let (w, h) = (img.width() as usize, img.height() as usize);
            let rgb = img.into_raw();
            let mut times = Vec::new();
            for _ in 0..30 {
                let t = Instant::now();
                let (small, sw, sh) = downscale_for_preview(&rgb, w, h);
                let jpeg = encode_jpeg(&small, sw, sh, 80).unwrap();
                times.push((t.elapsed().as_secs_f64() * 1000.0, jpeg.len()));
            }
            times.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut enc_only = Vec::new();
            let (small0, sw0, sh0) = downscale_for_preview(&rgb, w, h);
            for _ in 0..30 {
                let t = Instant::now();
                std::hint::black_box(encode_jpeg(&small0, sw0, sh0, 80).unwrap());
                enc_only.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            enc_only.sort_by(|a, b| a.total_cmp(b));
            println!(
                "encode-only 640x360: p50={:.2}ms p95={:.2}ms",
                enc_only[15], enc_only[28]
            );
            for (label, q) in [("640x360 Q70", 70u8), ("640x360 Q60", 60u8)] {
                let mut ts = Vec::new();
                for _ in 0..30 {
                    let t = Instant::now();
                    std::hint::black_box(encode_jpeg(&small0, sw0, sh0, q).unwrap());
                    ts.push(t.elapsed().as_secs_f64() * 1000.0);
                }
                ts.sort_by(|a, b| a.total_cmp(b));
                println!("{label}: p50={:.2}ms p95={:.2}ms", ts[15], ts[28]);
            }
            println!(
                "real frame downscale+encode {w}x{h}: p50={:.2}ms p95={:.2}ms size={:.1}KB",
                times[15].0,
                times[28].0,
                times[0].1 as f64 / 1024.0
            );
            return;
        }
        let mut rgb = vec![0u8; 1280 * 720 * 3];
        for y in 0..720usize {
            for x in 0..1280usize {
                let p = (y * 1280 + x) * 3;
                rgb[p] = (x % 251) as u8;
                rgb[p + 1] = (y % 241) as u8;
                rgb[p + 2] = ((x / 7 + y / 7) % 2 * 200) as u8;
            }
        }
        let mut times = Vec::new();
        for _ in 0..30 {
            let t = Instant::now();
            let (small, sw, sh) = downscale_for_preview(&rgb, 1280, 720);
            let jpeg = encode_jpeg(&small, sw, sh, 80).unwrap();
            times.push((t.elapsed().as_secs_f64() * 1000.0, jpeg.len()));
            assert_eq!((sw, sh), (640, 360));
        }
        times.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!(
            "downscale+encode 640x360: p50={:.2}ms p95={:.2}ms size={:.1}KB",
            times[15].0,
            times[28].0,
            times[0].1 as f64 / 1024.0
        );
    }

    #[test]
    fn encode_jpeg_produces_jpeg_markers() {
        let jpeg = encode_jpeg(&[128u8; 16 * 16 * 3], 16, 16, 80).unwrap();
        assert_eq!(&jpeg[..2], b"\xff\xd8");
        assert_eq!(&jpeg[jpeg.len() - 2..], b"\xff\xd9");
    }
}
