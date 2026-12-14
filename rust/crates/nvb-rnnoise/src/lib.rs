//! Safe wrapper around the vendored RNNoise 0.2 C library.
//!
//! This is the *newer* RNNoise (conv2d + GLU/GRU network, ~15 MB of weights) that the
//! retired Python backend used through `pyrnnoise`; the pure-Rust `nnnoiseless`
//! crate only carries the older 2018 model. The API deliberately mirrors
//! `nnnoiseless::DenoiseState::process_frame` so the audio chain can swap them.
//!
//! Input/output samples are `f32` in the **16-bit PCM range** (not normalised to
//! ±1.0), 48 kHz mono, in frames of [`FRAME_SIZE`] samples. The returned value is the
//! voice-activity probability for the frame.

use std::ffi::{c_float, c_int, c_void};
use std::ptr::NonNull;

/// Samples per frame (10 ms at 48 kHz).
pub const FRAME_SIZE: usize = 480;

#[repr(C)]
struct DenoiseState {
    _private: [u8; 0],
}

#[repr(C)]
struct RnnModel {
    _private: [u8; 0],
}

extern "C" {
    fn rnnoise_create(model: *mut RnnModel) -> *mut DenoiseState;
    fn rnnoise_destroy(st: *mut DenoiseState);
    fn rnnoise_process_frame(
        st: *mut DenoiseState,
        out: *mut c_float,
        input: *const c_float,
    ) -> c_float;
    fn rnnoise_model_from_buffer(ptr: *const c_void, len: c_int) -> *mut RnnModel;
    fn rnnoise_model_free(model: *mut RnnModel);
    fn rnnoise_get_frame_size() -> c_int;
}

/// Zero-copy 64-byte-aligned `include_bytes!` (the blob is read as `f32`/`i8` blocks in
/// place, so its start must be aligned; a plain `include_bytes!` is only 1-aligned).
#[repr(C, align(64))]
struct Align64;

#[repr(C)]
struct AlignedAs<A, B: ?Sized> {
    _align: [A; 0],
    bytes: B,
}

static BLOB: &AlignedAs<Align64, [u8]> = &AlignedAs {
    _align: [],
    bytes: *include_bytes!("../vendor/rnnoise/weights_blob.bin"),
};

/// One RNNoise stream (GRU state included). Not `Sync`; `Send` is fine because the C
/// state has no thread affinity.
pub struct Rnnoise {
    st: NonNull<DenoiseState>,
}

// SAFETY: a `DenoiseState` owns all of its buffers and keeps no thread-local or
// global mutable state; the weights it points into are immutable `'static` data.
unsafe impl Send for Rnnoise {}

impl Rnnoise {
    /// Create a stream using the embedded RNNoise 0.2 model. `None` if the C library
    /// rejects the embedded weights (never expected; covered by a unit test).
    pub fn new() -> Option<Self> {
        // SAFETY: `BLOB.bytes` is `'static` and 64-byte aligned; the model handle only stores
        // its pointer. `rnnoise_create` parses the blob and keeps pointers into it
        // (not into the handle), so freeing the handle right after is correct.
        unsafe {
            debug_assert_eq!(rnnoise_get_frame_size() as usize, FRAME_SIZE);
            let model =
                rnnoise_model_from_buffer(BLOB.bytes.as_ptr().cast(), BLOB.bytes.len() as c_int);
            if model.is_null() {
                return None;
            }
            let st = rnnoise_create(model);
            rnnoise_model_free(model);
            NonNull::new(st).map(|st| Self { st })
        }
    }

    /// Denoise one frame. Returns the speech probability in `0.0..=1.0`.
    pub fn process_frame(
        &mut self,
        output: &mut [f32; FRAME_SIZE],
        input: &[f32; FRAME_SIZE],
    ) -> f32 {
        // SAFETY: both buffers are exactly FRAME_SIZE `f32`s as the C function requires
        // and do not alias (distinct `&mut`/`&` borrows); `self.st` is live.
        unsafe { rnnoise_process_frame(self.st.as_ptr(), output.as_mut_ptr(), input.as_ptr()) }
    }
}

impl Drop for Rnnoise {
    fn drop(&mut self) {
        // SAFETY: `st` came from `rnnoise_create` and is destroyed exactly once.
        unsafe { rnnoise_destroy(self.st.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic 200 Hz tone + LCG noise, 16-bit range. The Python twin in
    /// `VENDOR.md` regenerates the golden probabilities with `pyrnnoise`'s library.
    fn test_signal(frames: usize) -> Vec<f32> {
        let mut lcg: u32 = 12_345;
        (0..frames * FRAME_SIZE)
            .map(|i| {
                lcg = lcg.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let noise = f64::from((lcg >> 16) & 0x7fff) - 16_384.0;
                let tone =
                    8000.0 * (2.0 * std::f64::consts::PI * 200.0 * i as f64 / 48_000.0).sin();
                (tone + noise * 0.25) as f32
            })
            .collect()
    }

    #[test]
    fn creates_and_reports_probabilities_in_range() {
        let mut r = Rnnoise::new().expect("embedded model loads");
        let x = test_signal(10);
        let mut out = [0f32; FRAME_SIZE];
        for f in x.as_chunks::<FRAME_SIZE>().0 {
            let p = r.process_frame(&mut out, f);
            assert!((0.0..=1.0).contains(&p), "p={p}");
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn create_and_drop_survive_a_dirty_heap() {
        // Regression: upstream `rnnoise_model_from_buffer` left `file` uninitialised and
        // `rnnoise_model_free` fclose()d it. Recycled malloc chunks full of 0xFF make that
        // reproducible (it segfaulted in release builds, passed by luck in debug).
        for _ in 0..200 {
            let dirty: Vec<Box<[u8; 32]>> = (0..64).map(|_| Box::new([0xFF; 32])).collect();
            drop(dirty);
            drop(Rnnoise::new().expect("model loads"));
        }
    }

    #[test]
    fn silence_is_not_speech_and_stays_silent() {
        let mut r = Rnnoise::new().unwrap();
        let zeros = [0f32; FRAME_SIZE];
        let mut out = [1f32; FRAME_SIZE];
        let mut p = 1.0;
        for _ in 0..20 {
            p = r.process_frame(&mut out, &zeros);
        }
        assert!(p < 0.2, "p={p}");
        assert!(out.iter().all(|v| v.abs() < 50.0));
    }

    #[test]
    fn streams_are_independent_and_deterministic() {
        let x = test_signal(8);
        let run = |r: &mut Rnnoise| {
            let mut out = [0f32; FRAME_SIZE];
            x.as_chunks::<FRAME_SIZE>()
                .0
                .iter()
                .map(|f| r.process_frame(&mut out, f))
                .collect::<Vec<_>>()
        };
        let mut a = Rnnoise::new().unwrap();
        let mut b = Rnnoise::new().unwrap();
        assert_eq!(run(&mut a), run(&mut b));
    }

    #[test]
    fn matches_pyrnnoise_reference_probabilities() {
        // Golden values from pyrnnoise 0.4.6's librnnoise.so (RNNoise main @ 70f1d25,
        // model 0a8755f8) on `test_signal(GOLDEN.len())`; see VENDOR.md to regenerate.
        const GOLDEN: [f32; 30] = [
            0.9003, 0.5617, 0.7319, 0.7054, 0.7148, 0.7321, 0.6894, 0.7503, 0.5871, 0.4687, 0.3725,
            0.3730, 0.3070, 0.2088, 0.2256, 0.2176, 0.1823, 0.1980, 0.1236, 0.1317, 0.1441, 0.1370,
            0.1100, 0.0967, 0.0806, 0.0833, 0.0617, 0.0637, 0.0698, 0.0466,
        ];
        let x = test_signal(GOLDEN.len());
        let mut r = Rnnoise::new().unwrap();
        let mut out = [0f32; FRAME_SIZE];
        for (i, f) in x.as_chunks::<FRAME_SIZE>().0.iter().enumerate() {
            let p = r.process_frame(&mut out, f);
            assert!(
                (p - GOLDEN[i]).abs() < 5e-3,
                "frame {i}: {p} vs {}",
                GOLDEN[i]
            );
        }
    }
}
