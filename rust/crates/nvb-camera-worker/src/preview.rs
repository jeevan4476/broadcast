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

const PREVIEW_MIN_INTERVAL: Duration = Duration::from_millis(1000 / 15);
const PREVIEW_JPEG_QUALITY: u8 = 80;

/// Encode packed RGB24 as JPEG.
pub fn encode_jpeg(rgb: &[u8], width: usize, height: usize, quality: u8) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    JpegEncoder::new_with_quality(&mut out, quality)
        .encode(rgb, width as u32, height as u32, ExtendedColorType::Rgb8)
        .ok()?;
    Some(out)
}

/// Non-blocking, rate-limited (<= 15 fps) preview publisher.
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
                let Some(jpeg) = encode_jpeg(&rgb, width, height, PREVIEW_JPEG_QUALITY) else {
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
    fn encode_jpeg_produces_jpeg_markers() {
        let jpeg = encode_jpeg(&[128u8; 16 * 16 * 3], 16, 16, 80).unwrap();
        assert_eq!(&jpeg[..2], b"\xff\xd8");
        assert_eq!(&jpeg[jpeg.len() - 2..], b"\xff\xd9");
    }
}
