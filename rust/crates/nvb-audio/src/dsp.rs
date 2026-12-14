//! Pure-Rust real-time Neural Audio AI (RNNoise via `nnnoiseless`) + STFT DSP engine.
//!
//! Pipeline (48 kHz mono, zero heap allocations per 10 ms frame on the hot path):
//!   1. 2nd-order Butterworth high-pass rumble filter (cuts laptop fan / AC sub-bass)
//!   2. Real neural Noise Removal via pure-Rust RNNoise GRU (`nnnoiseless`, 480 samples)
//!      with neural VAD speech-probability tracking and soft non-speech floor suppression
//!   3. STFT Room Echo Removal (and spectral Wiener fallback) via `realfft` (512/256 OLA)
//!   4. Studio Voice 2-band Butterworth crossover tilt EQ (`warm`/`bright`/`full`/`default`)
//!   5. Smooth attack/release Noise Gate (neural-VAD-aware when RNNoise is active)
//!   6. Neural-VAD-gated Voice Auto-Gain (AGC) + soft-knee `tanh` limiter
//!      (boosts speech cleanly without pumping silence or fan noise)

use std::collections::VecDeque;
use std::f64::consts::{PI, SQRT_2};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::Arc;

use deep_filter_rt::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::Array2;
use nnnoiseless::DenoiseState;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    compute_rms_db, f32_to_pcm16, pcm16_to_f32, AudioMeterReading, RNNOISE_FRAME_SAMPLES,
    SAMPLE_RATE,
};

/// RNNoise speech-probability threshold that (re)arms the VAD hang time for the pure-Rust
/// `nnnoiseless` backend.
///
/// The frozen Python chain used `pyrnnoise` (RNNoise 0.2) with a 0.35 threshold. The
/// pure-Rust `nnnoiseless` port carries the older 2018 model and reports noticeably higher
/// probabilities on keyboard clicks and reverb tails (measured on the bench corpus: with
/// 0.35 the hang time keeps attenuation and the gate open for 46% of `typing` silence
/// frames vs 19% for pyrnnoise). 0.7 restores Python's effective false-trigger rate while
/// still detecting >= 99% of speech frames.
const RNNOISE_VAD_THRESHOLD: f64 = 0.7;

/// Threshold for the vendored RNNoise 0.2 C backend: it is the same model Python used, so
/// the original 0.35 is the parity value.
const RNNOISE_C_VAD_THRESHOLD: f64 = 0.35;

/// RNNoise engine behind the `rnnoise` neural path: pure-Rust `nnnoiseless` (older model)
/// or the vendored C RNNoise 0.2 (`nvb-rnnoise`, same model as the retired Python backend).
enum RnEngine {
    Pure(Box<DenoiseState<'static>>),
    C(Box<nvb_rnnoise::Rnnoise>),
}

impl RnEngine {
    fn new_pure() -> Self {
        Self::Pure(DenoiseState::new())
    }

    fn new_c() -> Option<Self> {
        nvb_rnnoise::Rnnoise::new().map(|r| Self::C(Box::new(r)))
    }

    /// A fresh stream of the same kind (used by `reset`).
    fn fresh(&self) -> Self {
        match self {
            Self::Pure(_) => Self::new_pure(),
            Self::C(_) => Self::new_c().unwrap_or_else(Self::new_pure),
        }
    }

    fn vad_threshold(&self) -> f64 {
        match self {
            Self::Pure(_) => RNNOISE_VAD_THRESHOLD,
            Self::C(_) => RNNOISE_C_VAD_THRESHOLD,
        }
    }

    fn process_frame(
        &mut self,
        out: &mut [f32; RNNOISE_FRAME_SAMPLES],
        input: &[f32; RNNOISE_FRAME_SAMPLES],
    ) -> f32 {
        match self {
            Self::Pure(d) => d.process_frame(out, input),
            Self::C(r) => r.process_frame(out, input),
        }
    }
}

const STFT_FRAME_SIZE: usize = 512;
const STFT_HOP_SIZE: usize = STFT_FRAME_SIZE / 2;
const STFT_BINS: usize = STFT_FRAME_SIZE / 2 + 1;

/// Selectable neural / DSP audio denoiser backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AudioBackend {
    /// Pure-Rust RNNoise GRU (`nnnoiseless`, 10 ms latency, ultra-low CPU/RAM).
    #[default]
    Nnnoiseless,
    /// Pure-Rust DeepFilterNet3 (`deep-filter-rt` via `tract`, 30 ms latency).
    DeepFilterNet,
    /// DeepFilterNet3 with DFN3's official post-filter (`pf_beta = 0.02`).
    DeepFilterNetPostFilter,
    /// Vendored C RNNoise 0.2 (`nvb-rnnoise`): the newer model the retired Python backend
    /// used via `pyrnnoise`. Falls back to `nnnoiseless` if the C model cannot load.
    RnnoiseC,
    /// Pure-STFT spectral Wiener fallback (no neural denoiser).
    Dsp,
}

impl AudioBackend {
    /// Parse an explicit CLI/benchmark backend selector (defaults to `Nnnoiseless` for benchmark parity).
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            // `*_raw` = DFN3 with the post-filter off (pf_beta = 0), same as plain DFN3.
            "deepfilternet" | "deepfilternet3" | "dfn3" | "deep_filter" | "deepfilternet_raw"
            | "dfn3_raw" => Self::DeepFilterNet,
            "deepfilternet_pf" | "dfn3_pf" | "deepfilternet3_pf" => Self::DeepFilterNetPostFilter,
            "rnnoise_c" | "rnnoise2" | "librnnoise" => Self::RnnoiseC,
            "dsp" | "wiener" => Self::Dsp,
            _ => Self::Nnnoiseless,
        }
    }

    /// Resolve runtime `BroadcastConfig.audio_backend`.
    ///
    /// `"auto"` selects clean DeepFilterNet3 (`pf_beta = 0`) so speech stays natural and
    /// unchopped even in noisy rooms; `"deepfilternet_pf"` opts into the stronger post-filter.
    pub fn from_config_str(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "deepfilternet" | "deepfilternet3" | "dfn3" | "deep_filter"
            | "deepfilternet_raw" | "dfn3_raw" => Self::DeepFilterNet,
            "deepfilternet_pf" | "dfn3_pf" | "deepfilternet3_pf" => Self::DeepFilterNetPostFilter,
            "rnnoise_c" | "rnnoise2" | "librnnoise" => Self::RnnoiseC,
            "pyrnnoise" | "nnnoiseless" | "rnnoise" | "rnnoise_ladspa" | "webrtc_aec" => {
                Self::Nnnoiseless
            }
            "dsp" | "wiener" | "ffmpeg_afftdn" => Self::Dsp,
            _ => Self::DeepFilterNet,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nnnoiseless => "nnnoiseless",
            Self::DeepFilterNet => "deepfilternet3",
            Self::DeepFilterNetPostFilter => "deepfilternet3_pf",
            Self::RnnoiseC => "rnnoise_c",
            Self::Dsp => "dsp",
        }
    }
}

/// Flat configuration snapshot consumed by [`AudioProcessor::process_pcm16`] and
/// [`AudioProcessor::process_samples`]. Can be built directly or parsed from
/// Python's `microphone` / `speaker` JSON config dictionary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioProcessConfig {
    pub highpass_enabled: bool,
    pub highpass_hz: f64,
    pub noise_removal_enabled: bool,
    pub noise_removal_strength: f64,
    pub room_echo_removal_enabled: bool,
    pub room_echo_removal_strength: f64,
    pub studio_voice_enabled: bool,
    pub studio_voice_profile: String,
    pub noise_gate_enabled: bool,
    pub noise_gate_db: f64,
    pub auto_gain_enabled: bool,
    pub auto_gain_target_db: f64,
}

impl Default for AudioProcessConfig {
    fn default() -> Self {
        Self {
            highpass_enabled: true,
            highpass_hz: 85.0,
            noise_removal_enabled: true,
            noise_removal_strength: 0.85,
            room_echo_removal_enabled: false,
            room_echo_removal_strength: 0.5,
            studio_voice_enabled: false,
            studio_voice_profile: "default".to_string(),
            noise_gate_enabled: false,
            noise_gate_db: -46.0,
            auto_gain_enabled: false,
            auto_gain_target_db: -16.0,
        }
    }
}

impl AudioProcessConfig {
    /// Parse from the exact JSON shape used by Python `AudioProcessor.process_pcm16(pcm, cfg)`.
    pub fn from_json_value(val: &Value) -> Self {
        let mut cfg = Self::default();
        let Some(obj) = val.as_object() else {
            return cfg;
        };

        if let Some(v) = obj.get("highpass_enabled").and_then(Value::as_bool) {
            cfg.highpass_enabled = v;
        }
        if let Some(v) = obj.get("highpass_hz").and_then(Value::as_f64) {
            cfg.highpass_hz = v.clamp(20.0, 300.0);
        }
        if let Some(v) = obj.get("noise_gate_enabled").and_then(Value::as_bool) {
            cfg.noise_gate_enabled = v;
        }
        if let Some(v) = obj.get("noise_gate_db").and_then(Value::as_f64) {
            cfg.noise_gate_db = v.clamp(-80.0, -10.0);
        }
        if let Some(v) = obj.get("auto_gain_enabled").and_then(Value::as_bool) {
            cfg.auto_gain_enabled = v;
        }
        if let Some(v) = obj.get("auto_gain_target_db").and_then(Value::as_f64) {
            cfg.auto_gain_target_db = v.clamp(-30.0, -3.0);
        }

        cfg.noise_removal_enabled = false;
        if let Some(effects) = obj.get("effects").and_then(Value::as_object) {
            if let Some(nr) = effects
                .get("noise_removal")
                .or_else(|| effects.get("speaker_noise_removal"))
                .and_then(Value::as_object)
            {
                cfg.noise_removal_enabled =
                    nr.get("enabled").and_then(Value::as_bool).unwrap_or(false);
                cfg.noise_removal_strength = nr
                    .get("strength")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.85)
                    .clamp(0.0, 1.0);
            }
            if let Some(echo) = effects
                .get("room_echo_removal")
                .or_else(|| effects.get("speaker_echo_removal"))
                .and_then(Value::as_object)
            {
                cfg.room_echo_removal_enabled = echo
                    .get("enabled")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                cfg.room_echo_removal_strength = echo
                    .get("strength")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.5)
                    .clamp(0.0, 1.0);
            }
            if let Some(sv) = effects.get("studio_voice").and_then(Value::as_object) {
                cfg.studio_voice_enabled =
                    sv.get("enabled").and_then(Value::as_bool).unwrap_or(false);
                if let Some(p) = sv.get("micProfile").and_then(Value::as_str) {
                    cfg.studio_voice_profile = p.to_string();
                }
            }
        }
        cfg
    }
}

/// 2nd-order Butterworth high-pass biquad (Direct Form II Transposed), matching
/// `scipy.signal.butter(2, fc / (0.5 * fs), btype="highpass", output="sos")`.
#[derive(Debug, Clone)]
struct BiquadHighPass {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z0: f64,
    z1: f64,
    cutoff_cached: f64,
    initialized: bool,
}

impl BiquadHighPass {
    fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z0: 0.0,
            z1: 0.0,
            cutoff_cached: -1.0,
            initialized: false,
        }
    }

    fn reset(&mut self) {
        self.z0 = 0.0;
        self.z1 = 0.0;
        self.initialized = false;
    }

    fn configure(&mut self, cutoff_hz: f64, sample_rate: u32, first_sample: f64) {
        if (self.cutoff_cached - cutoff_hz).abs() > 0.5 || !self.initialized {
            let k = (PI * cutoff_hz / f64::from(sample_rate)).tan();
            let k2 = k * k;
            let norm = 1.0 / (1.0 + SQRT_2 * k + k2);
            self.b0 = norm;
            self.b1 = -2.0 * norm;
            self.b2 = norm;
            self.a1 = 2.0 * (k2 - 1.0) * norm;
            self.a2 = (1.0 - SQRT_2 * k + k2) * norm;
            // Steady-state DF-II transposed state for DC step `first_sample` (y_dc = 0)
            self.z0 = -self.b0 * first_sample;
            self.z1 = self.b2 * first_sample;
            self.cutoff_cached = cutoff_hz;
            self.initialized = true;
        }
    }

    fn process_in_place(&mut self, samples: &mut [f32], cutoff_hz: f64, sample_rate: u32) {
        if samples.is_empty() {
            return;
        }
        self.configure(cutoff_hz, sample_rate, f64::from(samples[0]));
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let (mut z0, mut z1) = (self.z0, self.z1);
        for s in samples.iter_mut() {
            let x = f64::from(*s);
            let y = b0 * x + z0;
            z0 = b1 * x - a1 * y + z1;
            z1 = b2 * x - a2 * y;
            *s = y as f32;
        }
        self.z0 = z0;
        self.z1 = z1;
    }
}

/// 2nd-order RBJ biquad filter (Direct Form II Transposed) used for broadcast voice EQ.
#[derive(Debug, Clone)]
struct BiquadSection {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z0: f64,
    z1: f64,
}

impl BiquadSection {
    fn passthrough() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z0: 0.0,
            z1: 0.0,
        }
    }

    /// Peaking EQ (RBJ Audio EQ Cookbook).
    fn peaking(fs: u32, freq_hz: f64, q: f64, gain_db: f64) -> Self {
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz / f64::from(fs);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z0: 0.0,
            z1: 0.0,
        }
    }

    /// High-shelf EQ (RBJ Audio EQ Cookbook, shelf slope `s = 0.7` = smooth Butterworth shelf).
    fn high_shelf(fs: u32, freq_hz: f64, slope: f64, gain_db: f64) -> Self {
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz / f64::from(fs);
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha =
            (sin_w0 / 2.0) * (((a + 1.0 / a) * (1.0 / slope.max(0.1) - 1.0) + 2.0).max(0.0)).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z0: 0.0,
            z1: 0.0,
        }
    }

    fn reset(&mut self) {
        self.z0 = 0.0;
        self.z1 = 0.0;
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z0;
        self.z0 = self.b1 * x - self.a1 * y + self.z1;
        self.z1 = self.b2 * x - self.a2 * y;
        y
    }
}

/// 3-band Broadcast Voice Parametric EQ (de-mud room cut + vocal presence lift + consonant air).
#[derive(Debug, Clone)]
struct StudioVoiceEq {
    sample_rate: u32,
    profile_cached: String,
    band_low: BiquadSection,
    band_presence: BiquadSection,
    band_air: BiquadSection,
}

impl StudioVoiceEq {
    fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            profile_cached: String::new(),
            band_low: BiquadSection::passthrough(),
            band_presence: BiquadSection::passthrough(),
            band_air: BiquadSection::passthrough(),
        }
    }

    fn reset(&mut self) {
        self.band_low.reset();
        self.band_presence.reset();
        self.band_air.reset();
    }

    fn configure(&mut self, profile: &str) {
        if self.profile_cached == profile {
            return;
        }
        // Profiles tuned for speech intelligibility on laptop & 3.5 mm headset microphones:
        // - Cut 280 Hz room/boxiness mud that makes small rooms sound hollow/echoey
        // - Lift 3.2 kHz vocal presence to bring consonants forward
        // - Gentle 7 kHz air shelf to restore inline headset high-frequency roll-off
        let (low_hz, low_db, pres_db, air_db) = match profile {
            "warm" => (220.0, 1.5, 2.0, 1.0),
            "bright" => (280.0, -3.5, 4.5, 3.5),
            "full" => (260.0, -1.5, 3.5, 2.5),
            _ => (280.0, -2.5, 3.5, 2.5),
        };
        self.band_low = BiquadSection::peaking(self.sample_rate, low_hz, 1.0, low_db);
        self.band_presence = BiquadSection::peaking(self.sample_rate, 3200.0, 0.9, pres_db);
        self.band_air = BiquadSection::high_shelf(self.sample_rate, 7000.0, 0.7, air_db);
        self.profile_cached = profile.to_string();
    }

    fn process_in_place(&mut self, samples: &mut [f32], profile: &str) {
        if samples.is_empty() {
            return;
        }
        self.configure(profile);
        for s in samples.iter_mut() {
            let x = f64::from(*s);
            let y1 = self.band_low.tick(x);
            let y2 = self.band_presence.tick(y1);
            let y3 = self.band_air.tick(y2);
            *s = y3.clamp(-1.0, 1.0) as f32;
        }
    }
}

/// Real-time streaming neural audio processor (`nnnoiseless` RNNoise / `deep-filter-rt` DFN3 + `realfft` STFT DSP).
pub struct AudioProcessor {
    pub sample_rate: u32,
    pub backend_name: &'static str,
    pub last_meter: AudioMeterReading,

    // Neural RNNoise state & ring buffers (pre-allocated)
    rnnoise: Option<RnEngine>,
    // Neural DeepFilterNet3 state (pure-Rust tract, lazily allocated only when selected)
    dfnet: Option<Box<DfTract>>,
    df_post_filter: bool,
    df_in: Array2<f32>,
    df_out: Array2<f32>,
    df_last_atten_lim: f32,
    rn_in_buf: VecDeque<f32>,
    rn_out_buf: VecDeque<f32>,
    rn_frame_in: [f32; RNNOISE_FRAME_SAMPLES],
    rn_frame_out: [f32; RNNOISE_FRAME_SAMPLES],
    rn_dry_delay: [f32; RNNOISE_FRAME_SAMPLES],
    rn_dry_pos: usize,
    rn_atten_gain: f32,
    last_speech_prob: f64,
    vad_hold_frames: u32,

    // STFT Room Echo Removal & spectral fallback (pre-allocated)
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    r2c_scratch: Vec<Complex<f32>>,
    c2r_scratch: Vec<Complex<f32>>,
    fft_time_buf: Vec<f32>,
    fft_spec_buf: Vec<Complex<f32>>,
    hann_window: [f32; STFT_FRAME_SIZE],
    stft_in_buf: VecDeque<f32>,
    stft_out_buf: VecDeque<f32>,
    ola_tail: [f32; STFT_HOP_SIZE],
    noise_psd: [f64; STFT_BINS],
    reverb_env: [f64; STFT_BINS],
    stft_prev_gain: [f64; STFT_BINS],
    frames_seen: u64,

    // Filters & dynamics
    highpass: BiquadHighPass,
    studio_eq: StudioVoiceEq,
    gate_gain: f64,
    agc_gain: f64,
    work_buf: Vec<f32>,
}

impl AudioProcessor {
    /// Create a new streaming processor using the default pure-Rust `nnnoiseless` RNNoise backend at 48 kHz.
    pub fn new(sample_rate: u32) -> Self {
        Self::with_backend(sample_rate, AudioBackend::Nnnoiseless)
    }

    /// Create a new streaming processor with an explicitly selected neural/DSP backend.
    pub fn with_backend(sample_rate: u32, backend: AudioBackend) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(STFT_FRAME_SIZE);
        let c2r = planner.plan_fft_inverse(STFT_FRAME_SIZE);
        let r2c_scratch = r2c.make_scratch_vec();
        let c2r_scratch = c2r.make_scratch_vec();
        let fft_time_buf = vec![0.0_f32; STFT_FRAME_SIZE];
        let fft_spec_buf = vec![Complex::new(0.0_f32, 0.0_f32); STFT_BINS];

        // Symmetric sqrt-Hann window for BOTH analysis and synthesis:
        // sqrt(hann)^2 = hann (exact 50% OLA COLA = 1.0) while tapering IFFT frame edges
        // smoothly to zero so per-bin spectral gain changes never cause 256-sample crackling.
        let mut hann_window = [0.0_f32; STFT_FRAME_SIZE];
        for (i, slot) in hann_window.iter_mut().enumerate() {
            let h = 0.5 * (1.0 - (2.0 * PI * i as f64 / STFT_FRAME_SIZE as f64).cos());
            *slot = h.sqrt() as f32;
        }

        let mut df_post_filter = false;
        let (rnnoise, dfnet, backend_name) = if sample_rate == SAMPLE_RATE {
            match backend {
                AudioBackend::DeepFilterNet | AudioBackend::DeepFilterNetPostFilter => {
                    df_post_filter = matches!(backend, AudioBackend::DeepFilterNetPostFilter);
                    // Disable deep-filter-rt's default min_db_thresh=-10 dB hard zero-mask gate
                    // (which slams Tensor::zero across frames whenever lsnr dips below -10 dB,
                    // audibly chopping soft syllables and word edges). Running full ERB+DF
                    // continuously matches DeepFilterNet3's torchDF streaming ONNX behavior.
                    let mut rp =
                        RuntimeParams::default_with_ch(1).with_thresholds(-100.0, 100.0, 100.0);
                    if df_post_filter {
                        rp = rp.with_post_filter(0.02);
                    }
                    match DfTract::new(DfParams::default(), &rp) {
                        Ok(df) => (None, Some(Box::new(df)), backend.as_str()),
                        Err(_) => (Some(RnEngine::new_pure()), None, "nnnoiseless"),
                    }
                }
                AudioBackend::RnnoiseC => match RnEngine::new_c() {
                    Some(e) => (Some(e), None, "rnnoise_c"),
                    None => (Some(RnEngine::new_pure()), None, "nnnoiseless"),
                },
                AudioBackend::Nnnoiseless => (Some(RnEngine::new_pure()), None, "nnnoiseless"),
                AudioBackend::Dsp => (None, None, "dsp"),
            }
        } else {
            (None, None, "dsp")
        };

        let mut stft_in_buf = VecDeque::with_capacity(STFT_FRAME_SIZE * 4);
        stft_in_buf.resize(STFT_HOP_SIZE, 0.0);
        // Pre-seed 1 STFT frame (512 samples) so 480-sample live calls never underflow
        // between 256-sample OLA hops (zero mid-stream silence gaps).
        let mut stft_out_buf = VecDeque::with_capacity(STFT_FRAME_SIZE * 4);
        stft_out_buf.resize(STFT_FRAME_SIZE, 0.0);

        Self {
            sample_rate,
            backend_name,
            last_meter: AudioMeterReading {
                backend: backend_name.to_string(),
                ..AudioMeterReading::default()
            },
            rnnoise,
            dfnet,
            df_post_filter,
            df_in: Array2::zeros((1, RNNOISE_FRAME_SAMPLES)),
            df_out: Array2::zeros((1, RNNOISE_FRAME_SAMPLES)),
            df_last_atten_lim: -1.0,
            rn_in_buf: VecDeque::with_capacity(RNNOISE_FRAME_SAMPLES * 4),
            rn_out_buf: VecDeque::with_capacity(RNNOISE_FRAME_SAMPLES * 4),
            rn_frame_in: [0.0; RNNOISE_FRAME_SAMPLES],
            rn_frame_out: [0.0; RNNOISE_FRAME_SAMPLES],
            rn_dry_delay: [0.0; RNNOISE_FRAME_SAMPLES],
            rn_dry_pos: 0,
            rn_atten_gain: 1.0,
            last_speech_prob: 0.0,
            vad_hold_frames: 0,
            r2c,
            c2r,
            r2c_scratch,
            c2r_scratch,
            fft_time_buf,
            fft_spec_buf,
            hann_window,
            stft_in_buf,
            stft_out_buf,
            ola_tail: [0.0; STFT_HOP_SIZE],
            noise_psd: [1e-6; STFT_BINS],
            reverb_env: [0.0; STFT_BINS],
            stft_prev_gain: [1.0; STFT_BINS],
            frames_seen: 0,
            highpass: BiquadHighPass::new(),
            studio_eq: StudioVoiceEq::new(sample_rate),
            gate_gain: 1.0,
            agc_gain: 1.0,
            work_buf: Vec::with_capacity(RNNOISE_FRAME_SAMPLES * 2),
        }
    }

    pub fn reset(&mut self) {
        if let Some(old) = self.rnnoise.as_ref() {
            self.rnnoise = Some(old.fresh());
        }
        if self.dfnet.is_some() {
            let mut rp = RuntimeParams::default_with_ch(1).with_thresholds(-100.0, 100.0, 100.0);
            if self.df_post_filter {
                rp = rp.with_post_filter(0.02);
            }
            if let Ok(df) = DfTract::new(DfParams::default(), &rp) {
                self.dfnet = Some(Box::new(df));
            }
            self.df_last_atten_lim = -1.0;
        }
        self.rn_in_buf.clear();
        self.rn_out_buf.clear();
        self.rn_dry_delay.fill(0.0);
        self.rn_dry_pos = 0;
        self.rn_atten_gain = 1.0;
        self.last_speech_prob = 0.0;
        self.vad_hold_frames = 0;
        self.stft_in_buf.clear();
        self.stft_in_buf.resize(STFT_HOP_SIZE, 0.0);
        self.stft_out_buf.clear();
        self.stft_out_buf.resize(STFT_FRAME_SIZE, 0.0);
        self.ola_tail.fill(0.0);
        self.noise_psd.fill(1e-6);
        self.reverb_env.fill(0.0);
        self.stft_prev_gain.fill(1.0);
        self.frames_seen = 0;
        self.highpass.reset();
        self.studio_eq.reset();
        self.gate_gain = 1.0;
        self.agc_gain = 1.0;
    }

    /// Process signed 16-bit mono PCM bytes into signed 16-bit mono PCM bytes.
    pub fn process_pcm16(&mut self, pcm_bytes: &[u8], cfg: &AudioProcessConfig) -> Vec<u8> {
        let usable = (pcm_bytes.len() / 2) * 2;
        if usable == 0 {
            return Vec::new();
        }
        self.work_buf.clear();
        let inv = 1.0_f64 / 32768.0_f64;
        for &chunk in pcm_bytes[..usable].as_chunks::<2>().0 {
            let s = i16::from_le_bytes(chunk);
            self.work_buf.push((f64::from(s) * inv) as f32);
        }
        let mut local = std::mem::take(&mut self.work_buf);
        self.process_samples_in_place(&mut local, cfg);
        let out = f32_to_pcm16(&local);
        self.work_buf = local;
        out
    }

    /// Process a slice of normalized float samples in `[-1.0, 1.0]` into a newly allocated Vec.
    pub fn process_samples(&mut self, samples: &[f32], cfg: &AudioProcessConfig) -> Vec<f32> {
        let mut out = samples.to_vec();
        self.process_samples_in_place(&mut out, cfg);
        out
    }

    /// Process normalized float samples in-place (zero allocation when length fits pre-allocated buffers).
    pub fn process_samples_in_place(&mut self, work: &mut [f32], cfg: &AudioProcessConfig) {
        if work.is_empty() {
            return;
        }
        let (in_rms_db, in_peak_db) = compute_rms_db(work);

        let mut nr_on = cfg.noise_removal_enabled;
        let mut nr_strength = cfg.noise_removal_strength.clamp(0.0, 1.0);
        let echo_on = cfg.room_echo_removal_enabled;
        let echo_strength = cfg.room_echo_removal_strength.clamp(0.0, 1.0);
        let sv_on = cfg.studio_voice_enabled;

        if sv_on {
            // Studio Voice ensures neural noise removal + broadcast parametric EQ + smooth AGC2,
            // without forcing the secondary STFT spectral-subtraction echo pass.
            nr_on = true;
            nr_strength = nr_strength.max(0.85);
        }

        // 1. High-pass rumble filter
        if cfg.highpass_enabled {
            let cutoff = cfg.highpass_hz.clamp(20.0, 300.0);
            self.highpass
                .process_in_place(work, cutoff, self.sample_rate);
        }

        // 2. Neural Noise Removal (DeepFilterNet3 or RNNoise) + optional STFT Room Echo Removal
        let has_neural = self.dfnet.is_some() || self.rnnoise.is_some();
        let speech_prob: f64;
        if nr_on && self.dfnet.is_some() {
            speech_prob = self.run_deepfilternet_in_place(work, nr_strength);
            if echo_on {
                self.process_spectral_in_place(work, false, 0.0, true, echo_strength);
            }
        } else if nr_on && self.rnnoise.is_some() {
            speech_prob = self.run_rnnoise_in_place(work, nr_strength);
            if echo_on {
                self.process_spectral_in_place(work, false, 0.0, true, echo_strength);
            }
        } else if nr_on || echo_on {
            self.process_spectral_in_place(work, nr_on, nr_strength, echo_on, echo_strength);
            let (cur_rms, _) = compute_rms_db(work);
            speech_prob = if cur_rms > -35.0 { 1.0 } else { 0.1 };
        } else {
            speech_prob = 0.0;
        }

        // 3. Studio Voice broadcast parametric EQ
        if sv_on {
            self.studio_eq
                .process_in_place(work, &cfg.studio_voice_profile);
        }

        // 4. Smooth Attack/Release Noise Gate (per-sample linear ramp eliminates clicks)
        let mut gate_open = true;
        if cfg.noise_gate_enabled {
            let gate_thresh_db = cfg.noise_gate_db;
            let (chunk_rms_db, _) = compute_rms_db(work);
            gate_open = if has_neural && nr_on {
                self.vad_hold_frames > 0 || chunk_rms_db >= gate_thresh_db + 6.0
            } else {
                chunk_rms_db >= gate_thresh_db
            };
            let prev_gate = self.gate_gain;
            // DeepFilterNet3 already drops true silence to ~-80 dBFS natively; keep its gate floor
            // gentle (0.35 = -9 dB) so soft mid-sentence syllables never chop out.
            let closed_floor = if self.dfnet.is_some() && nr_on {
                0.35
            } else {
                0.04
            };
            let target_gate = if gate_open { 1.0 } else { closed_floor };
            let coeff = if target_gate > prev_gate { 0.45 } else { 0.08 };
            self.gate_gain = prev_gate + coeff * (target_gate - prev_gate);
            let n = work.len().max(1) as f64;
            let step = (self.gate_gain - prev_gate) / n;
            for (i, s) in work.iter_mut().enumerate() {
                let g = (prev_gate + step * (i + 1) as f64) as f32;
                *s *= g;
            }
        }

        // 5. Smooth Broadcast Leveler + 2.5:1 Vocal Compressor + Soft-Knee Limiter (AGC2 style)
        //    Uses a continuous noise-floor confidence ramp (-48..-34 dBFS) instead of binary
        //    VAD switching so voice never chops mid-sentence while silence stays unboosted.
        if cfg.auto_gain_enabled || sv_on {
            let target_db = cfg.auto_gain_target_db;
            let (chunk_rms_db, chunk_peak_db) = compute_rms_db(work);
            let speech_weight = if has_neural && nr_on {
                // Python parity: with a neural backend the AGC only boosts while the
                // RNNoise VAD hang time is active. The previous `level_w * 0.65`
                // fallback let loud non-speech transients (keyboard clicks: high
                // chunk RMS, no VAD speech) pull the gain up, raising the non-speech
                // floor in the typing_echo bench scenario.
                let level_w = ((chunk_rms_db + 48.0) / 14.0).clamp(0.0, 1.0);
                if self.vad_hold_frames > 0 {
                    level_w
                } else {
                    0.0
                }
            } else {
                ((chunk_rms_db + 44.0) / 14.0).clamp(0.0, 1.0)
            };
            let prev_agc = self.agc_gain;
            let chunk_peak_lin = 10.0_f64.powf(chunk_peak_db / 20.0).max(1e-4);
            let max_safe_gain = (0.72 / chunk_peak_lin).clamp(0.5, 4.0);

            if speech_weight > 0.02 {
                // Soft vocal compression (2.5:1 above -24 dBFS) + upward leveling toward target_db
                let comp_thresh = -24.0;
                let over_db = (chunk_rms_db - comp_thresh).max(0.0);
                let comp_reduction_db = over_db * (1.0 - 1.0 / 2.5);
                let desired_db = (target_db - chunk_rms_db - comp_reduction_db).clamp(-6.0, 10.0);
                let full_lin = 10.0_f64.powf(desired_db / 20.0).min(max_safe_gain);
                let blended_lin = 1.0 + speech_weight * (full_lin - 1.0);
                if blended_lin < prev_agc {
                    // Fast downward attack + hard headroom cap prevents plosives from hitting limiter
                    self.agc_gain = (0.40 * prev_agc + 0.60 * blended_lin).min(max_safe_gain);
                } else {
                    self.agc_gain = 0.88 * prev_agc + 0.12 * blended_lin;
                }
            } else {
                // Smoothly relax back toward unity during silence so ambient floor never pumps
                self.agc_gain = (0.95 * prev_agc + 0.05 * 1.0).min(max_safe_gain);
            }
            let n = work.len().max(1) as f64;
            let step = (self.agc_gain - prev_agc) / n;
            for (i, s) in work.iter_mut().enumerate() {
                let gain = prev_agc + step * (i + 1) as f64;
                let mut v = f64::from(*s) * gain;
                let a = v.abs();
                if a > 0.85 {
                    v = (0.85 + 0.15 * ((a - 0.85) / 0.15).tanh()).copysign(v);
                }
                *s = v.clamp(-1.0, 1.0) as f32;
            }
        }

        let (out_rms_db, out_peak_db) = compute_rms_db(work);
        self.last_meter = AudioMeterReading {
            input_rms_db: (in_rms_db * 10.0).round() / 10.0,
            output_rms_db: (out_rms_db * 10.0).round() / 10.0,
            input_peak_db: (in_peak_db * 10.0).round() / 10.0,
            output_peak_db: (out_peak_db * 10.0).round() / 10.0,
            noise_reduction_db: ((in_rms_db - out_rms_db).max(0.0) * 10.0).round() / 10.0,
            speech_prob: (speech_prob * 100.0).round() / 100.0,
            gate_open,
            backend: self.backend_name.to_string(),
        };
    }

    fn run_deepfilternet_in_place(&mut self, work: &mut [f32], strength: f64) -> f64 {
        let Some(df) = self.dfnet.as_mut() else {
            return 0.0;
        };

        // Map strength (0.0..1.0) onto DFN3's native attenuation limit (dB).
        // >= 0.99 => 100 dB (unlimited full suppression), <= 0.01 => 0 dB (bypass w/ constant delay).
        let s = strength.clamp(0.0, 1.0);
        let atten_db = if s >= 0.99 {
            100.0_f32
        } else if s <= 0.01 {
            0.0_f32
        } else {
            (6.0 + 54.0 * s.powf(1.5)) as f32
        };
        if (atten_db - self.df_last_atten_lim).abs() > 0.1 {
            df.set_atten_lim(atten_db);
            self.df_last_atten_lim = atten_db;
        }

        // Fast zero-allocation path when input is an exact multiple of 480 samples (e.g. 10 ms or 20 ms)
        // and no partial remainder is buffered.
        if work.len() >= RNNOISE_FRAME_SAMPLES
            && work.len().is_multiple_of(RNNOISE_FRAME_SAMPLES)
            && self.rn_in_buf.is_empty()
            && self.rn_out_buf.is_empty()
        {
            let mut prob_sum = 0.0_f64;
            let mut prob_cnt = 0u32;
            for frame in work.as_chunks_mut::<RNNOISE_FRAME_SAMPLES>().0 {
                if let Some(in_slice) = self.df_in.as_slice_mut() {
                    in_slice.copy_from_slice(frame);
                }
                let lsnr = df
                    .process(self.df_in.view(), self.df_out.view_mut())
                    .unwrap_or(-15.0);
                if let Some(out_slice) = self.df_out.as_slice() {
                    for (w, &den) in frame.iter_mut().zip(out_slice.iter()) {
                        *w = den.clamp(-1.0, 1.0);
                    }
                }
                let p = ((f64::from(lsnr) + 12.0) / 22.0).clamp(0.0, 1.0);
                prob_sum += p;
                prob_cnt += 1;
                if p > 0.35 {
                    self.vad_hold_frames = 25;
                } else if self.vad_hold_frames > 0 {
                    self.vad_hold_frames -= 1;
                }
            }
            let avg_p = if prob_cnt > 0 {
                prob_sum / f64::from(prob_cnt)
            } else {
                0.0
            };
            self.last_speech_prob = avg_p;
            return avg_p;
        }

        // General arbitrary chunk length path
        self.rn_in_buf.extend(work.iter().copied());
        let mut prob_sum = 0.0_f64;
        let mut prob_cnt = 0u32;

        while self.rn_in_buf.len() >= RNNOISE_FRAME_SAMPLES {
            if let Some(in_slice) = self.df_in.as_slice_mut() {
                for slot in in_slice.iter_mut() {
                    *slot = self.rn_in_buf.pop_front().unwrap_or(0.0);
                }
            }
            let lsnr = df
                .process(self.df_in.view(), self.df_out.view_mut())
                .unwrap_or(-15.0);
            let p = ((f64::from(lsnr) + 12.0) / 22.0).clamp(0.0, 1.0);
            prob_sum += p;
            prob_cnt += 1;
            if p > 0.35 {
                self.vad_hold_frames = 25;
            } else if self.vad_hold_frames > 0 {
                self.vad_hold_frames -= 1;
            }
            if let Some(out_slice) = self.df_out.as_slice() {
                for &den in out_slice {
                    self.rn_out_buf.push_back(den.clamp(-1.0, 1.0));
                }
            }
        }

        if prob_cnt > 0 {
            self.last_speech_prob = prob_sum / f64::from(prob_cnt);
        }

        let n = work.len();
        if self.rn_out_buf.len() >= n {
            for w in work.iter_mut() {
                *w = self.rn_out_buf.pop_front().unwrap_or(0.0);
            }
        } else if !self.rn_out_buf.is_empty() {
            let pad = n - self.rn_out_buf.len();
            for (i, w) in work.iter_mut().enumerate() {
                *w = if i < pad {
                    0.0
                } else {
                    self.rn_out_buf.pop_front().unwrap_or(0.0)
                };
            }
        }
        self.last_speech_prob
    }

    fn run_rnnoise_in_place(&mut self, work: &mut [f32], strength: f64) -> f64 {
        let Some(rnnoise) = self.rnnoise.as_mut() else {
            return 0.0;
        };
        let vad_threshold = rnnoise.vad_threshold();

        // Fast zero-copy path when input is exactly 1 frame (480 samples) and buffers are empty
        let s = strength.clamp(0.0, 1.0) as f32;
        if work.len() == RNNOISE_FRAME_SAMPLES
            && self.rn_in_buf.is_empty()
            && self.rn_out_buf.is_empty()
        {
            for (dst, &src) in self.rn_frame_in.iter_mut().zip(work.iter()) {
                *dst = (src * 32767.0).clamp(-32768.0, 32767.0);
            }
            let p = f64::from(rnnoise.process_frame(&mut self.rn_frame_out, &self.rn_frame_in));
            self.last_speech_prob = p;
            if p > vad_threshold {
                // 18-frame (~180 ms) hang time, matching the Python RNNoise path.
                self.vad_hold_frames = 18;
            } else if self.vad_hold_frames > 0 {
                self.vad_hold_frames -= 1;
            }
            let target_atten = if self.vad_hold_frames == 0 && strength > 0.45 {
                (1.0 - 0.92 * strength * (1.0 - p)).max(0.05) as f32
            } else {
                1.0_f32
            };
            let prev_atten = self.rn_atten_gain;
            let atten_coeff = if target_atten > prev_atten {
                0.65_f32
            } else {
                0.40_f32
            };
            self.rn_atten_gain = prev_atten + atten_coeff * (target_atten - prev_atten);
            let atten_step = (self.rn_atten_gain - prev_atten) / RNNOISE_FRAME_SAMPLES as f32;

            let inv = 1.0_f32 / 32768.0_f32;
            let dry = 1.0_f32 - s;
            for (i, (w, &den)) in work.iter_mut().zip(self.rn_frame_out.iter()).enumerate() {
                // Delay-align dry signal by RNNOISE_FRAME_SAMPLES (10 ms) to match
                // nnnoiseless internal group delay and prevent comb-filtering / phaser artifacts.
                let prev_dry = self.rn_dry_delay[self.rn_dry_pos];
                self.rn_dry_delay[self.rn_dry_pos] = *w;
                self.rn_dry_pos += 1;
                if self.rn_dry_pos >= RNNOISE_FRAME_SAMPLES {
                    self.rn_dry_pos = 0;
                }
                let atten = prev_atten + atten_step * (i + 1) as f32;
                *w = (prev_dry * dry + (den * inv) * s) * atten;
            }
            return p;
        }

        // General arbitrary chunk length path
        for &sample in work.iter() {
            self.rn_in_buf
                .push_back((sample * 32767.0).clamp(-32768.0, 32767.0));
        }

        let mut prob_sum = 0.0_f64;
        let mut prob_cnt = 0u32;
        let inv = 1.0_f32 / 32768.0_f32;

        while self.rn_in_buf.len() >= RNNOISE_FRAME_SAMPLES {
            for slot in &mut self.rn_frame_in {
                *slot = self.rn_in_buf.pop_front().unwrap_or(0.0);
            }
            let p = f64::from(rnnoise.process_frame(&mut self.rn_frame_out, &self.rn_frame_in));
            prob_sum += p;
            prob_cnt += 1;
            if p > vad_threshold {
                // 18-frame (~180 ms) hang time, matching the Python RNNoise path.
                self.vad_hold_frames = 18;
            } else if self.vad_hold_frames > 0 {
                self.vad_hold_frames -= 1;
            }
            let target_atten = if self.vad_hold_frames == 0 && strength > 0.45 {
                (1.0 - 0.92 * strength * (1.0 - p)).max(0.05) as f32
            } else {
                1.0_f32
            };
            let prev_atten = self.rn_atten_gain;
            let atten_coeff = if target_atten > prev_atten {
                0.65_f32
            } else {
                0.40_f32
            };
            self.rn_atten_gain = prev_atten + atten_coeff * (target_atten - prev_atten);
            let atten_step = (self.rn_atten_gain - prev_atten) / RNNOISE_FRAME_SAMPLES as f32;
            for (i, &den) in self.rn_frame_out.iter().enumerate() {
                let atten = prev_atten + atten_step * (i + 1) as f32;
                self.rn_out_buf.push_back(den * inv * atten);
            }
        }

        if prob_cnt > 0 {
            self.last_speech_prob = prob_sum / f64::from(prob_cnt);
        }

        let n = work.len();
        let dry = 1.0_f32 - s;
        let dry_atten = self.rn_atten_gain;
        if self.rn_out_buf.len() >= n {
            for w in work.iter_mut() {
                let prev_dry = self.rn_dry_delay[self.rn_dry_pos];
                self.rn_dry_delay[self.rn_dry_pos] = *w;
                self.rn_dry_pos += 1;
                if self.rn_dry_pos >= RNNOISE_FRAME_SAMPLES {
                    self.rn_dry_pos = 0;
                }
                let d = self.rn_out_buf.pop_front().unwrap_or(0.0);
                *w = prev_dry * dry * dry_atten + d * s;
            }
        } else if !self.rn_out_buf.is_empty() {
            let pad = n - self.rn_out_buf.len();
            for (i, w) in work.iter_mut().enumerate() {
                let prev_dry = self.rn_dry_delay[self.rn_dry_pos];
                self.rn_dry_delay[self.rn_dry_pos] = *w;
                self.rn_dry_pos += 1;
                if self.rn_dry_pos >= RNNOISE_FRAME_SAMPLES {
                    self.rn_dry_pos = 0;
                }
                let d = if i < pad {
                    0.0
                } else {
                    self.rn_out_buf.pop_front().unwrap_or(0.0)
                };
                *w = prev_dry * dry * dry_atten + d * s;
            }
        }
        self.last_speech_prob
    }

    fn process_spectral_in_place(
        &mut self,
        work: &mut [f32],
        nr_on: bool,
        nr_strength: f64,
        echo_on: bool,
        echo_strength: f64,
    ) {
        self.stft_in_buf.extend(work.iter().copied());

        while self.stft_in_buf.len() >= STFT_FRAME_SIZE {
            for (i, dst) in self.fft_time_buf.iter_mut().enumerate() {
                *dst = self.stft_in_buf[i] * self.hann_window[i];
            }
            for _ in 0..STFT_HOP_SIZE {
                self.stft_in_buf.pop_front();
            }

            self.frames_seen += 1;
            let _ = self.r2c.process_with_scratch(
                &mut self.fft_time_buf,
                &mut self.fft_spec_buf,
                &mut self.r2c_scratch,
            );

            for k in 0..STFT_BINS {
                let c = self.fft_spec_buf[k];
                let mag_sq = f64::from(c.re) * f64::from(c.re) + f64::from(c.im) * f64::from(c.im);

                let mut npsd = self.noise_psd[k];
                if self.frames_seen <= 8 {
                    npsd = 0.65 * npsd + 0.35 * mag_sq;
                } else if mag_sq < npsd {
                    npsd = 0.88 * npsd + 0.12 * mag_sq;
                } else if mag_sq < npsd * 4.5 {
                    npsd = 0.93 * npsd + 0.07 * mag_sq;
                }
                self.noise_psd[k] = npsd;

                let mut gain = 1.0_f64;
                if nr_on {
                    let oversub = 1.0 + 3.2 * nr_strength;
                    let floor = (0.25 * (1.0 - 0.88 * nr_strength)).max(0.02);
                    let clean_sq = (mag_sq - oversub * npsd).max(0.0);
                    let wiener = clean_sq / (mag_sq + 1e-12);
                    gain *= wiener.max(floor);
                }
                if echo_on {
                    let renv = 0.88 * self.reverb_env[k] + 0.12 * mag_sq;
                    self.reverb_env[k] = renv;
                    // Python parity (frozen reference): late-reflection estimate
                    // `echo_strength * 0.72 * reverb_env`, per-bin gain floor 0.10.
                    // The previous 0.60 / 0.25 values capped dereverb at ~-12 dB/bin
                    // (vs Python's ~-20 dB/bin), weakening reverb-tail suppression
                    // in the typing_echo bench scenario.
                    let late = echo_strength * 0.72 * renv;
                    let derev = (mag_sq - late).max(0.0) / (mag_sq + 1e-12);
                    gain *= derev.max(0.10);
                }

                // Temporal gain smoothing suppresses musical-noise / watery artifacts
                let smooth_gain = 0.45 * self.stft_prev_gain[k] + 0.55 * gain;
                self.stft_prev_gain[k] = smooth_gain;
                let g = smooth_gain as f32;
                self.fft_spec_buf[k] = Complex::new(c.re * g, c.im * g);
            }
            // realfft requires DC and Nyquist imaginary components to be strictly 0.0
            self.fft_spec_buf[0].im = 0.0;
            self.fft_spec_buf[STFT_BINS - 1].im = 0.0;

            let _ = self.c2r.process_with_scratch(
                &mut self.fft_spec_buf,
                &mut self.fft_time_buf,
                &mut self.c2r_scratch,
            );

            let inv_n = 1.0_f32 / STFT_FRAME_SIZE as f32;
            for i in 0..STFT_HOP_SIZE {
                let s = self.fft_time_buf[i] * inv_n * self.hann_window[i];
                self.stft_out_buf.push_back(self.ola_tail[i] + s);
            }
            for i in 0..STFT_HOP_SIZE {
                let idx = STFT_HOP_SIZE + i;
                self.ola_tail[i] = self.fft_time_buf[idx] * inv_n * self.hann_window[idx];
            }
        }

        let need = work.len();
        if self.stft_out_buf.len() >= need {
            for w in work.iter_mut() {
                *w = self.stft_out_buf.pop_front().unwrap_or(0.0);
            }
        } else {
            let pad = need - self.stft_out_buf.len();
            for (i, w) in work.iter_mut().enumerate() {
                *w = if i < pad {
                    0.0
                } else {
                    self.stft_out_buf.pop_front().unwrap_or(0.0)
                };
            }
        }
    }
}

/// Build an FFmpeg `-af` filter graph mirroring Python's `build_ffmpeg_audio_filter`.
pub fn build_ffmpeg_audio_filter(cfg: &AudioProcessConfig) -> String {
    let mut filters: Vec<String> = Vec::new();
    if cfg.highpass_enabled {
        let hz = cfg.highpass_hz.round() as i64;
        filters.push(format!("highpass=f={hz}:poles=2"));
    }
    if cfg.noise_removal_enabled {
        let nr_db = 6.0 + 34.0 * cfg.noise_removal_strength.clamp(0.0, 1.0);
        filters.push(format!("afftdn=nr={nr_db:.1}:nf=-35:tn=1"));
    }
    if cfg.room_echo_removal_enabled {
        let thresh = -48.0 + 14.0 * cfg.room_echo_removal_strength.clamp(0.0, 1.0);
        filters.push(format!(
            "agate=threshold={thresh:.1}dB:ratio=3:attack=8:release=140"
        ));
    }
    if cfg.studio_voice_enabled {
        let eq = match cfg.studio_voice_profile.as_str() {
            "warm" => "equalizer=f=160:t=q:w=1.0:g=3.5,equalizer=f=3200:t=q:w=1.2:g=1.5",
            "bright" => "equalizer=f=4500:t=q:w=1.1:g=4.0,equalizer=f=200:t=q:w=1.0:g=-1.5",
            "full" => "equalizer=f=140:t=q:w=1.0:g=3.0,equalizer=f=3800:t=q:w=1.2:g=3.0",
            _ => "equalizer=f=180:t=q:w=1.0:g=2.0,equalizer=f=3500:t=q:w=1.2:g=2.0",
        };
        filters.push(eq.to_string());
        filters
            .push("acompressor=threshold=-20dB:ratio=3:attack=6:release=80:makeup=3".to_string());
    }
    if cfg.noise_gate_enabled && !cfg.room_echo_removal_enabled {
        filters.push(format!(
            "agate=threshold={:.1}dB:ratio=2.5:attack=6:release=120",
            cfg.noise_gate_db
        ));
    }
    if cfg.auto_gain_enabled {
        filters.push("dynaudnorm=f=150:g=11:p=0.9:m=6.0".to_string());
    }
    if filters.is_empty() {
        "anull".to_string()
    } else {
        filters.join(",")
    }
}

/// Compute normalized `[0..1]` amplitude bars for UI waveform previews.
pub fn compute_waveform_peaks(pcm_bytes: &[u8], buckets: usize) -> Vec<f64> {
    if pcm_bytes.is_empty() || buckets == 0 {
        return vec![0.0; buckets.max(1)];
    }
    let floats = pcm16_to_f32(pcm_bytes);
    if floats.is_empty() {
        return vec![0.0; buckets];
    }
    let n = floats.len();
    let mut peaks = Vec::with_capacity(buckets);
    for i in 0..buckets {
        let start = i * n / buckets;
        let end = ((i + 1) * n / buckets).max(start + 1).min(n);
        let p = floats[start..end]
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(f64::from(v.abs())));
        peaks.push(p);
    }
    let mx = peaks.iter().copied().fold(0.0_f64, f64::max);
    if mx > 1e-4 {
        let scale = (0.95 / mx).min(3.0);
        for p in &mut peaks {
            *p = (((*p * scale).min(1.0)) * 10_000.0).round() / 10_000.0;
        }
    }
    peaks
}

/// Read a 16-bit PCM WAV file into `(mono_pcm16_bytes, sample_rate)`.
pub fn read_wav_mono16(path: &Path) -> io::Result<(Vec<u8>, u32)> {
    let mut file = File::open(path)?;
    let mut data = Vec::new();
    file.read_to_end(&mut data)?;

    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid WAV header",
        ));
    }

    let mut pos = 12usize;
    let mut channels = 1u16;
    let mut sample_rate = SAMPLE_RATE;
    let mut bits_per_sample = 16u16;
    let mut pcm_slice: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
                as usize;
        pos += 8;
        let end = (pos + chunk_size).min(data.len());
        if chunk_id == b"fmt " && end >= pos + 16 {
            channels = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);
            sample_rate =
                u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
            bits_per_sample = u16::from_le_bytes([data[pos + 14], data[pos + 15]]);
        } else if chunk_id == b"data" {
            pcm_slice = Some(&data[pos..end]);
            break;
        }
        pos = end + (chunk_size & 1);
    }

    if bits_per_sample != 16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected 16-bit PCM WAV, got {bits_per_sample}-bit"),
        ));
    }
    let raw = pcm_slice
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "WAV missing data chunk"))?;

    if channels <= 1 {
        return Ok((raw.to_vec(), sample_rate));
    }

    let ch = usize::from(channels);
    let frame_bytes = ch * 2;
    let mut mono = Vec::with_capacity((raw.len() / frame_bytes) * 2);
    for frame in raw.chunks_exact(frame_bytes) {
        let mut acc = 0i32;
        for c in 0..ch {
            acc += i32::from(i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]));
        }
        let avg = (acc / ch as i32).clamp(-32768, 32767) as i16;
        mono.extend_from_slice(&avg.to_le_bytes());
    }
    Ok((mono, sample_rate))
}

/// Write signed 16-bit mono PCM bytes to a standard RIFF WAV file.
pub fn write_wav_mono16(path: &Path, pcm_bytes: &[u8], sample_rate: u32) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let data_len = ((pcm_bytes.len() / 2) * 2) as u32;
    let riff_len = 36u32.saturating_add(data_len);
    let byte_rate = sample_rate * 2;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&pcm_bytes[..data_len as usize]);

    let mut file = File::create(path)?;
    file.write_all(&out)?;
    Ok(())
}

/// Deterministic sample clip generator for standalone Rust audio latency benchmarks & demos.
pub fn generate_sample_clip(kind: &str, sample_rate: u32, duration_sec: f64) -> Vec<u8> {
    let n = (f64::from(sample_rate) * duration_sec).round() as usize;
    let mut voice = vec![0.0_f64; n];
    let mut noise = vec![0.0_f64; n];
    let mut phase = 0.0_f64;
    let mut lcg: u32 = 42_123_456;

    let mut next_rand = || -> f64 {
        lcg = lcg.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        ((lcg & 0x7FFF_FFFF) as f64 / 1_073_741_823.5) - 1.0
    };

    for i in 0..n {
        let t = i as f64 / f64::from(sample_rate);
        let raw_env = (2.0 * PI * 0.45 * t).sin();
        let env = if raw_env > 0.12 {
            raw_env.powf(0.7) * (0.65 + 0.35 * (2.0 * PI * 3.8 * t).sin())
        } else {
            0.0
        };
        let f0 = 155.0 + 28.0 * (2.0 * PI * 0.9 * t).sin();
        phase += 2.0 * PI * f0 / f64::from(sample_rate);
        voice[i] = env
            * (0.22 * phase.sin()
                + 0.14 * (2.0 * phase).sin()
                + 0.09 * (3.0 * phase).sin()
                + 0.05 * (5.0 * phase).sin());

        if matches!(kind, "fan" | "fan_echo" | "pure_noise") {
            let hum = 0.04 * (2.0 * PI * 120.0 * t).sin() + 0.03 * (2.0 * PI * 240.0 * t).sin();
            noise[i] += next_rand();
            // Store hum separately after 12-tap fan lowpass below
            let _ = hum;
        }
    }

    if matches!(kind, "fan" | "fan_echo" | "pure_noise") {
        // 12-tap moving average low-passed fan roar + 120/240 Hz AC hum (matches Python corpus)
        let raw_white = noise.clone();
        let mut acc = 0.0_f64;
        for i in 0..n {
            acc += raw_white[i];
            if i >= 12 {
                acc -= raw_white[i - 12];
            }
            let t = i as f64 / f64::from(sample_rate);
            let fan = (acc / 12.0) * 0.12;
            let hum = 0.04 * (2.0 * PI * 120.0 * t).sin() + 0.03 * (2.0 * PI * 240.0 * t).sin();
            noise[i] = fan + hum;
        }
    }

    if matches!(kind, "echo" | "fan_echo") {
        let mut reverb = vec![0.0_f64; n];
        for (delay_ms, gain) in [(45usize, 0.42), (95, 0.28), (160, 0.16)] {
            let d = (usize::try_from(sample_rate).unwrap_or(48_000) * delay_ms) / 1000;
            for i in d..n {
                reverb[i] += voice[i - d] * gain;
            }
        }
        for i in 0..n {
            voice[i] += reverb[i];
        }
    }

    let samples: Vec<f32> = (0..n)
        .map(|i| {
            let s = if kind == "pure_noise" {
                noise[i]
            } else {
                voice[i] + noise[i]
            };
            s.clamp(-0.95, 0.95) as f32
        })
        .collect();
    f32_to_pcm16(&samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn nnnoiseless_suppresses_pure_noise_without_agc_pumping() {
        let mut proc = AudioProcessor::new(SAMPLE_RATE);
        assert_eq!(proc.backend_name, "nnnoiseless");

        let cfg = AudioProcessConfig {
            highpass_enabled: true,
            highpass_hz: 85.0,
            noise_removal_enabled: true,
            noise_removal_strength: 0.85,
            room_echo_removal_enabled: false,
            room_echo_removal_strength: 0.5,
            studio_voice_enabled: false,
            studio_voice_profile: "default".to_string(),
            noise_gate_enabled: true,
            noise_gate_db: -46.0,
            auto_gain_enabled: true,
            auto_gain_target_db: -16.0,
        };

        let raw = generate_sample_clip("pure_noise", SAMPLE_RATE, 2.0);
        let mut processed = Vec::with_capacity(raw.len());
        for chunk in raw.chunks(RNNOISE_FRAME_SAMPLES * 2) {
            processed.extend_from_slice(&proc.process_pcm16(chunk, &cfg));
        }

        let (in_rms, _) = compute_rms_db(&pcm16_to_f32(&raw));
        let (out_rms, _) = compute_rms_db(&pcm16_to_f32(&processed));
        assert!(
            out_rms < in_rms - 6.0,
            "expected strong pure-noise suppression without AGC boost: in={in_rms:.2} dB, out={out_rms:.2} dB"
        );
    }

    #[test]
    fn studio_voice_and_room_echo_handle_edge_frames_without_panics() {
        let mut proc = AudioProcessor::new(SAMPLE_RATE);
        let cfg = AudioProcessConfig {
            studio_voice_enabled: true,
            studio_voice_profile: "warm".to_string(),
            auto_gain_enabled: true,
            ..AudioProcessConfig::default()
        };

        // Empty, odd byte, short chunk, and normal 480-sample chunks
        assert!(proc.process_pcm16(&[], &cfg).is_empty());
        assert!(proc.process_pcm16(&[0x01], &cfg).is_empty());
        let short = vec![0u8; 64];
        assert_eq!(proc.process_pcm16(&short, &cfg).len(), 64);

        let clip = generate_sample_clip("fan_echo", SAMPLE_RATE, 1.5);
        let mut out = Vec::new();
        for chunk in clip.chunks(RNNOISE_FRAME_SAMPLES * 2) {
            out.extend_from_slice(&proc.process_pcm16(chunk, &cfg));
        }
        assert_eq!(out.len(), clip.len());
        assert!(proc.last_meter.output_rms_db.is_finite());
    }

    #[test]
    fn wav_roundtrip_and_ffmpeg_filter_match_contract() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("nvb_audio_wav_{nonce}.wav"));
        let pcm = generate_sample_clip("fan", SAMPLE_RATE, 0.25);
        write_wav_mono16(&path, &pcm, SAMPLE_RATE).unwrap();
        let (read_back, sr) = read_wav_mono16(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(sr, SAMPLE_RATE);
        assert_eq!(read_back, pcm);

        let cfg = AudioProcessConfig {
            studio_voice_enabled: true,
            studio_voice_profile: "bright".to_string(),
            auto_gain_enabled: true,
            ..AudioProcessConfig::default()
        };
        let graph = build_ffmpeg_audio_filter(&cfg);
        assert!(graph.contains("highpass=f=85:poles=2"));
        assert!(graph.contains("afftdn="));
        assert!(graph.contains("acompressor="));
        assert!(graph.contains("dynaudnorm="));
    }

    #[test]
    fn stft_sqrt_hann_and_dry_alignment_prevent_crackling_and_midstream_gaps() {
        let clip = generate_sample_clip("fan_echo", SAMPLE_RATE, 1.0);
        let cfg_blend = AudioProcessConfig {
            highpass_enabled: true,
            highpass_hz: 85.0,
            noise_removal_enabled: true,
            noise_removal_strength: 0.85,
            room_echo_removal_enabled: true,
            room_echo_removal_strength: 0.5,
            studio_voice_enabled: false,
            studio_voice_profile: "default".to_string(),
            noise_gate_enabled: true,
            noise_gate_db: -46.0,
            auto_gain_enabled: false,
            auto_gain_target_db: -16.0,
        };
        let mut proc_blend = AudioProcessor::new(SAMPLE_RATE);
        let mut out_blend = Vec::with_capacity(clip.len());
        for chunk in clip.chunks(RNNOISE_FRAME_SAMPLES * 2) {
            out_blend.extend_from_slice(&proc_blend.process_pcm16(chunk, &cfg_blend));
        }
        let samples = pcm16_to_f32(&out_blend);

        // 1. After initial 1024-sample STFT/RNNoise startup latency, verify zero mid-stream hard-zero gaps
        let mut zero_run = 0usize;
        let mut max_zero_run = 0usize;
        for &x in samples.iter().skip(1200) {
            if x.abs() < 1e-6 {
                zero_run += 1;
                max_zero_run = max_zero_run.max(zero_run);
            } else {
                zero_run = 0;
            }
        }
        assert!(
            max_zero_run < 16,
            "unexpected mid-stream silence gap of {max_zero_run} samples"
        );

        // 2. Verify sqrt-Hann synthesis prevents 256-sample STFT edge crackling
        let mut hop_sum = 0.0_f64;
        let mut hop_cnt = 0usize;
        let mut int_sum = 0.0_f64;
        let mut int_cnt = 0usize;
        for i in 1200..samples.len() {
            let d = f64::from((samples[i] - samples[i - 1]).abs());
            if i % STFT_HOP_SIZE == 0 {
                hop_sum += d;
                hop_cnt += 1;
            } else {
                int_sum += d;
                int_cnt += 1;
            }
        }
        let ratio = (hop_sum / hop_cnt.max(1) as f64) / (int_sum / int_cnt.max(1) as f64).max(1e-9);
        assert!(
            ratio < 1.25,
            "STFT 256-sample boundary discontinuity ratio too high: {ratio:.2}x"
        );

        // 3. Verify 480-sample dry-delay alignment keeps 85% blend strongly phase-coherent with 100% wet
        let cfg_wet = AudioProcessConfig {
            noise_removal_strength: 1.0,
            ..cfg_blend
        };
        let mut proc_wet = AudioProcessor::new(SAMPLE_RATE);
        let mut out_wet = Vec::with_capacity(clip.len());
        for chunk in clip.chunks(RNNOISE_FRAME_SAMPLES * 2) {
            out_wet.extend_from_slice(&proc_wet.process_pcm16(chunk, &cfg_wet));
        }
        let wet_s = pcm16_to_f32(&out_wet);
        let mut dot = 0.0_f64;
        let mut nb = 0.0_f64;
        let mut nw = 0.0_f64;
        for (&a, &b) in samples.iter().skip(1200).zip(wet_s.iter().skip(1200)) {
            dot += f64::from(a) * f64::from(b);
            nb += f64::from(a) * f64::from(a);
            nw += f64::from(b) * f64::from(b);
        }
        let corr = dot / (nb.sqrt() * nw.sqrt()).max(1e-12);
        assert!(
            corr > 0.90,
            "dry/wet blend not phase-aligned (comb filtering): corr={corr:.3}"
        );
    }

    #[test]
    fn deepfilternet3_suppresses_pure_noise_and_agc_preserves_headroom() {
        let mut proc = AudioProcessor::with_backend(SAMPLE_RATE, AudioBackend::DeepFilterNet);
        assert_eq!(proc.backend_name, "deepfilternet3");

        // 1. Pure noise must be heavily attenuated without AGC pumping
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut raw_samples = Vec::with_capacity(SAMPLE_RATE as usize);
        for _ in 0..(SAMPLE_RATE as usize) {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((rng >> 33) as f64) / (u32::MAX as f64) - 0.5;
            raw_samples.push((u * 0.12) as f32);
        }
        let raw_pcm = f32_to_pcm16(&raw_samples);
        let (in_rms, _) = compute_rms_db(&raw_samples);

        let cfg = AudioProcessConfig {
            highpass_enabled: true,
            highpass_hz: 85.0,
            noise_removal_enabled: true,
            noise_removal_strength: 1.0,
            room_echo_removal_enabled: false,
            room_echo_removal_strength: 0.0,
            studio_voice_enabled: false,
            studio_voice_profile: "default".to_string(),
            noise_gate_enabled: false,
            noise_gate_db: -46.0,
            auto_gain_enabled: true,
            auto_gain_target_db: -16.0,
        };
        let mut out_pcm = Vec::with_capacity(raw_pcm.len());
        for chunk in raw_pcm.chunks(RNNOISE_FRAME_SAMPLES * 2) {
            out_pcm.extend_from_slice(&proc.process_pcm16(chunk, &cfg));
        }
        let out_samples = pcm16_to_f32(&out_pcm);
        let (out_rms, _) = compute_rms_db(&out_samples[2400..]);
        assert!(
            out_rms < in_rms - 18.0,
            "expected DFN3 to attenuate pure noise by >18 dB (in={in_rms:.1} dB, out={out_rms:.1} dB)"
        );

        // 2. AGC peak headroom guard keeps loud speech-like peaks below -1.5 dBFS (no limiter clipping)
        let mut agc_proc = AudioProcessor::with_backend(SAMPLE_RATE, AudioBackend::Dsp);
        let agc_cfg = AudioProcessConfig {
            highpass_enabled: false,
            noise_removal_enabled: false,
            room_echo_removal_enabled: false,
            studio_voice_enabled: false,
            noise_gate_enabled: false,
            auto_gain_enabled: true,
            auto_gain_target_db: -12.0,
            ..AudioProcessConfig::default()
        };
        let mut loud = vec![0.0_f32; RNNOISE_FRAME_SAMPLES];
        for (i, slot) in loud.iter_mut().enumerate() {
            // Spiky speech-like waveform: low RMS (~-20 dB) with strong -4.4 dBFS peaks (0.60)
            let env = if i % 60 < 8 { 0.60 } else { 0.05 };
            *slot = (env * (2.0 * PI * 300.0 * i as f64 / f64::from(SAMPLE_RATE)).sin()) as f32;
        }
        let mut max_peak_db = -90.0_f64;
        for _ in 0..30 {
            let out = agc_proc.process_samples(&loud, &agc_cfg);
            let (_, pk) = compute_rms_db(&out);
            max_peak_db = max_peak_db.max(pk);
        }
        assert!(
            max_peak_db < -1.5,
            "AGC headroom guard failed: peak clipped to {max_peak_db:.2} dBFS"
        );
    }

    #[test]
    fn studio_voice_3band_eq_shapes_spectrum_and_respects_profiles() {
        let measure_tone_gain_db = |profile: &str, freq_hz: f64| -> f64 {
            let mut eq = StudioVoiceEq::new(SAMPLE_RATE);
            let n = 4800usize; // 100 ms steady state
            let mut buf: Vec<f32> = (0..n)
                .map(|i| {
                    (0.20 * (2.0 * PI * freq_hz * i as f64 / f64::from(SAMPLE_RATE)).sin()) as f32
                })
                .collect();
            let (in_rms, _) = compute_rms_db(&buf[2400..]);
            eq.process_in_place(&mut buf, profile);
            let (out_rms, _) = compute_rms_db(&buf[2400..]);
            out_rms - in_rms
        };

        // Default profile: cuts 280 Hz room mud (~-2.5 dB), boosts 3.2 kHz presence (~+3.5 dB) & 7 kHz air (~+2.5 dB),
        // while high_shelf keeps 280 Hz untouched (~0 dB) and lifts 16 kHz full shelf (~+2.5 dB).
        let def_280 = measure_tone_gain_db("default", 280.0);
        let def_3200 = measure_tone_gain_db("default", 3200.0);
        let def_7000 = measure_tone_gain_db("default", 7000.0);
        let def_16000 = measure_tone_gain_db("default", 16000.0);
        assert!(
            def_280 < -1.5 && def_280 > -3.5,
            "default 280 Hz gain={def_280:.2} dB"
        );
        assert!(
            def_3200 > 2.5 && def_3200 < 4.5,
            "default 3.2 kHz gain={def_3200:.2} dB"
        );
        assert!(
            def_7000 > 1.2 && def_7000 < 3.5,
            "default 7 kHz gain={def_7000:.2} dB"
        );
        assert!(
            def_16000 > 2.2 && def_16000 < 4.0,
            "default 16 kHz shelf gain={def_16000:.2} dB"
        );

        // Direct high_shelf isolation: neutral (<0.1 dB) at 280 Hz, +3.5 dB at 16 kHz
        let mut shelf = BiquadSection::high_shelf(SAMPLE_RATE, 7000.0, 0.7, 3.5);
        let mut lo_probe: Vec<f32> = (0..4800)
            .map(|i| (0.20 * (2.0 * PI * 280.0 * i as f64 / f64::from(SAMPLE_RATE)).sin()) as f32)
            .collect();
        let (lo_in, _) = compute_rms_db(&lo_probe[2400..]);
        for s in &mut lo_probe {
            *s = shelf.tick(f64::from(*s)) as f32;
        }
        let (lo_out, _) = compute_rms_db(&lo_probe[2400..]);
        assert!(
            (lo_out - lo_in).abs() < 0.15,
            "high_shelf should leave 280 Hz flat: delta={:.2}",
            lo_out - lo_in
        );
        shelf.reset();
        let mut hi_probe: Vec<f32> = (0..4800)
            .map(|i| (0.20 * (2.0 * PI * 16000.0 * i as f64 / f64::from(SAMPLE_RATE)).sin()) as f32)
            .collect();
        let (hi_in, _) = compute_rms_db(&hi_probe[2400..]);
        for s in &mut hi_probe {
            *s = shelf.tick(f64::from(*s)) as f32;
        }
        let (hi_out, _) = compute_rms_db(&hi_probe[2400..]);
        assert!(
            (hi_out - hi_in - 3.45).abs() < 0.35,
            "high_shelf 16 kHz gain={:.2} dB",
            hi_out - hi_in
        );

        // Warm boosts low-mids (220 Hz); bright cuts 280 Hz deeper; full cuts 260 Hz (~-1.5 dB) & lifts 3.2 kHz
        let warm_220 = measure_tone_gain_db("warm", 220.0);
        let bright_280 = measure_tone_gain_db("bright", 280.0);
        let bright_3200 = measure_tone_gain_db("bright", 3200.0);
        let full_260 = measure_tone_gain_db("full", 260.0);
        let full_3200 = measure_tone_gain_db("full", 3200.0);
        assert!(
            warm_220 > 0.8,
            "warm 220 Hz should boost, got {warm_220:.2} dB"
        );
        assert!(
            bright_280 < def_280 - 0.5,
            "bright should cut 280 Hz deeper than default"
        );
        assert!(
            bright_3200 > def_3200 + 0.5,
            "bright 3.2 kHz should exceed default"
        );
        assert!(
            full_260 < -0.8 && full_260 > -2.3,
            "full 260 Hz cut={full_260:.2} dB"
        );
        assert!(
            full_3200 > 2.5,
            "full 3.2 kHz should boost presence, got {full_3200:.2} dB"
        );

        // Empty slice & reset() restore deterministic initial filter trajectory
        let mut eq = StudioVoiceEq::new(SAMPLE_RATE);
        let mut empty: [f32; 0] = [];
        eq.process_in_place(&mut empty, "default");
        let probe: Vec<f32> = (0..480)
            .map(|i| (0.15 * (2.0 * PI * 1000.0 * i as f64 / f64::from(SAMPLE_RATE)).sin()) as f32)
            .collect();
        let mut run1 = probe.clone();
        eq.process_in_place(&mut run1, "default");
        eq.reset();
        let mut run2 = probe;
        eq.process_in_place(&mut run2, "default");
        assert_eq!(run1, run2);

        // Studio Voice must NOT force STFT room_echo_removal when room_echo_removal_enabled is false
        // (verified on neural backend: echo=false differs cleanly from echo=true and avoids STFT OLA suppression)
        let mut proc_no_echo = AudioProcessor::with_backend(SAMPLE_RATE, AudioBackend::Nnnoiseless);
        let mut proc_with_echo =
            AudioProcessor::with_backend(SAMPLE_RATE, AudioBackend::Nnnoiseless);
        let speech_pcm = generate_sample_clip("fan", SAMPLE_RATE, 0.5);
        let speech = pcm16_to_f32(&speech_pcm);
        let sv_no_echo = AudioProcessConfig {
            highpass_enabled: false,
            noise_removal_enabled: false,
            room_echo_removal_enabled: false,
            studio_voice_enabled: true,
            studio_voice_profile: "default".to_string(),
            noise_gate_enabled: false,
            auto_gain_enabled: false,
            ..AudioProcessConfig::default()
        };
        let sv_with_echo = AudioProcessConfig {
            room_echo_removal_enabled: true,
            room_echo_removal_strength: 0.7,
            ..sv_no_echo.clone()
        };
        let out_no_echo = proc_no_echo.process_samples(&speech, &sv_no_echo);
        let out_with_echo = proc_with_echo.process_samples(&speech, &sv_with_echo);
        let diff_rms = compute_rms_db(
            &out_no_echo
                .iter()
                .zip(out_with_echo.iter())
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        )
        .0;
        assert!(
            diff_rms > -40.0,
            "room_echo_removal=false should stay distinct from room_echo_removal=true (diff_rms={diff_rms:.1} dB)"
        );
    }

    #[test]
    fn dfn3_20ms_fast_path_continuous_and_agc2_leveling_compression() {
        // 1. AudioBackend::from_config_str resolution
        assert_eq!(
            AudioBackend::from_config_str("auto"),
            AudioBackend::DeepFilterNet
        );
        assert_eq!(
            AudioBackend::from_config_str("deepfilternet_pf"),
            AudioBackend::DeepFilterNetPostFilter
        );
        assert_eq!(
            AudioBackend::from_config_str("pyrnnoise"),
            AudioBackend::Nnnoiseless
        );
        assert_eq!(AudioBackend::from_config_str("dsp"), AudioBackend::Dsp);
        assert_eq!(
            AudioBackend::from_config_str("unknown_backend"),
            AudioBackend::DeepFilterNet
        );

        // 2. DFN3 960-sample (20 ms) fast path preserves harmonic speech cleanly without hard-zero chops
        let mut proc = AudioProcessor::with_backend(SAMPLE_RATE, AudioBackend::DeepFilterNet);
        let cfg = AudioProcessConfig {
            highpass_enabled: true,
            highpass_hz: 85.0,
            noise_removal_enabled: true,
            noise_removal_strength: 1.0,
            room_echo_removal_enabled: false,
            studio_voice_enabled: true,
            studio_voice_profile: "default".to_string(),
            noise_gate_enabled: false,
            auto_gain_enabled: true,
            auto_gain_target_db: -18.0,
            ..AudioProcessConfig::default()
        };
        let clip_pcm = generate_sample_clip("fan", SAMPLE_RATE, 1.5);
        let clip_f32 = pcm16_to_f32(&clip_pcm);
        let mut out_all = Vec::with_capacity(clip_f32.len());
        let block_len = RNNOISE_FRAME_SAMPLES * 2;
        let mut max_speech_prob = 0.0_f64;
        for chunk in clip_f32.chunks_exact(block_len) {
            let mut block = chunk.to_vec();
            proc.process_samples_in_place(&mut block, &cfg);
            max_speech_prob = max_speech_prob.max(proc.last_meter.speech_prob);
            out_all.extend_from_slice(&block);
        }
        let (out_rms, _) = compute_rms_db(&out_all[block_len * 10..]);
        assert!(
            out_rms > -32.0,
            "DFN3 continuous 20 ms path should preserve speech: out_rms={out_rms:.1} dB"
        );
        assert!(
            max_speech_prob > 0.45,
            "DFN3 should report elevated speech_prob on active speech: {max_speech_prob:.2}"
        );
        proc.reset();
        assert_eq!(proc.vad_hold_frames, 0);
        assert_eq!(proc.last_speech_prob, 0.0);

        // Low-level pure noise drops speech_prob back down after hold expires
        let noise_pcm = generate_sample_clip("pure_noise", SAMPLE_RATE, 0.8);
        let noise_f32 = pcm16_to_f32(&noise_pcm);
        for chunk in noise_f32.chunks_exact(block_len) {
            let mut block = chunk.to_vec();
            proc.process_samples_in_place(&mut block, &cfg);
        }
        assert!(
            proc.last_meter.speech_prob < 0.35,
            "pure noise should keep speech_prob low: {:.2}",
            proc.last_meter.speech_prob
        );

        // 3. AGC2: boosts quiet speech upward, compresses loud speech (< unity), and relaxes on silence
        let agc_cfg = AudioProcessConfig {
            highpass_enabled: false,
            noise_removal_enabled: false,
            room_echo_removal_enabled: false,
            studio_voice_enabled: false,
            noise_gate_enabled: false,
            auto_gain_enabled: true,
            auto_gain_target_db: -18.0,
            ..AudioProcessConfig::default()
        };
        // Quiet -29 dBFS tone -> boosted toward -18 dBFS
        let mut quiet_proc = AudioProcessor::with_backend(SAMPLE_RATE, AudioBackend::Dsp);
        let quiet_tone: Vec<f32> = (0..960)
            .map(|i| (0.05 * (2.0 * PI * 400.0 * i as f64 / f64::from(SAMPLE_RATE)).sin()) as f32)
            .collect();
        let (q_in_rms, _) = compute_rms_db(&quiet_tone);
        let mut q_out = Vec::new();
        for _ in 0..25 {
            q_out = quiet_proc.process_samples(&quiet_tone, &agc_cfg);
        }
        let (q_out_rms, _) = compute_rms_db(&q_out);
        assert!(
            q_out_rms > q_in_rms + 4.0,
            "AGC2 should boost quiet speech: in={q_in_rms:.1} dB out={q_out_rms:.1} dB"
        );

        // Loud -10 dBFS tone -> attenuated by 2.5:1 compressor + downward leveling
        let mut loud_proc = AudioProcessor::with_backend(SAMPLE_RATE, AudioBackend::Dsp);
        let loud_tone: Vec<f32> = (0..960)
            .map(|i| (0.45 * (2.0 * PI * 400.0 * i as f64 / f64::from(SAMPLE_RATE)).sin()) as f32)
            .collect();
        let (l_in_rms, _) = compute_rms_db(&loud_tone);
        let mut l_out = Vec::new();
        for _ in 0..25 {
            l_out = loud_proc.process_samples(&loud_tone, &agc_cfg);
        }
        let (l_out_rms, _) = compute_rms_db(&l_out);
        assert!(
            l_out_rms < l_in_rms - 3.0,
            "AGC2 should compress/attenuate loud speech: in={l_in_rms:.1} dB out={l_out_rms:.1} dB"
        );

        // Silence (-60 dBFS) -> speech_weight <= 0.02, relaxes toward unity without pumping up
        let silence_tone = vec![0.001_f32; 960];
        let s_out = quiet_proc.process_samples(&silence_tone, &agc_cfg);
        let (s_out_rms, _) = compute_rms_db(&s_out);
        assert!(
            s_out_rms < -48.0,
            "AGC2 must not pump silence: {s_out_rms:.1} dB"
        );
    }

    #[test]
    fn cli_backend_names_cover_every_documented_selector() {
        // `nvb-cli bench audio-file --backend deepfilternet_raw` used to fall
        // through to nnnoiseless silently; from_name must agree with from_config_str.
        for n in ["deepfilternet", "deepfilternet_raw", "dfn3_raw", "dfn3"] {
            assert_eq!(
                AudioBackend::from_name(n),
                AudioBackend::DeepFilterNet,
                "{n}"
            );
        }
        for n in ["deepfilternet_pf", "dfn3_pf"] {
            assert_eq!(
                AudioBackend::from_name(n),
                AudioBackend::DeepFilterNetPostFilter,
                "{n}"
            );
        }
        assert_eq!(AudioBackend::from_name("dsp"), AudioBackend::Dsp);
        assert_eq!(
            AudioBackend::from_name("nnnoiseless"),
            AudioBackend::Nnnoiseless
        );
        assert_eq!(AudioBackend::from_name("bogus"), AudioBackend::Nnnoiseless);
        for n in ["deepfilternet_raw", "dfn3_raw"] {
            assert_eq!(AudioBackend::from_config_str(n), AudioBackend::from_name(n));
        }
    }

    #[test]
    fn rnnoise_c_backend_names_and_processing() {
        for n in ["rnnoise_c", "rnnoise2", "librnnoise", "RNNoise_C"] {
            assert_eq!(AudioBackend::from_name(n), AudioBackend::RnnoiseC, "{n}");
            assert_eq!(
                AudioBackend::from_config_str(n),
                AudioBackend::RnnoiseC,
                "{n}"
            );
        }
        assert_eq!(AudioBackend::RnnoiseC.as_str(), "rnnoise_c");
        // Plain "rnnoise" stays the pure-Rust engine.
        assert_eq!(
            AudioBackend::from_name("rnnoise"),
            AudioBackend::Nnnoiseless
        );

        let mut proc = AudioProcessor::with_backend(SAMPLE_RATE, AudioBackend::RnnoiseC);
        assert_eq!(proc.backend_name, "rnnoise_c");
        let cfg = AudioProcessConfig {
            highpass_enabled: true,
            highpass_hz: 85.0,
            noise_removal_enabled: true,
            noise_removal_strength: 0.9,
            room_echo_removal_enabled: false,
            room_echo_removal_strength: 0.5,
            studio_voice_enabled: false,
            studio_voice_profile: "default".to_string(),
            noise_gate_enabled: false,
            noise_gate_db: -46.0,
            auto_gain_enabled: false,
            auto_gain_target_db: -16.0,
        };
        let clip = generate_sample_clip("fan", SAMPLE_RATE, 2.0);
        let out = proc.process_pcm16(&clip, &cfg);
        assert_eq!(out.len(), clip.len());
        let rms = |x: &[u8]| {
            let n = (x.len() / 2).max(1) as f64;
            (x.as_chunks::<2>()
                .0
                .iter()
                .map(|c| f64::from(i16::from_le_bytes(*c)).powi(2))
                .sum::<f64>()
                / n)
                .sqrt()
        };
        assert!(rms(&out) < rms(&clip), "fan noise should be attenuated");
        // reset() must rebuild a fresh C engine without crashing.
        proc.reset();
        let again = proc.process_pcm16(&clip, &cfg);
        assert_eq!(again.len(), clip.len());
    }

    #[test]
    fn rnnoise_vad_hold_is_18_frames_after_speech_prob() {
        // Python parity: RNNoise speech prob > RNNOISE_VAD_THRESHOLD sets an 18-frame (~180 ms) hang time.
        let mut proc = AudioProcessor::new(SAMPLE_RATE);
        let cfg = AudioProcessConfig {
            highpass_enabled: false,
            highpass_hz: 85.0,
            noise_removal_enabled: true,
            noise_removal_strength: 0.9,
            room_echo_removal_enabled: false,
            room_echo_removal_strength: 0.5,
            studio_voice_enabled: false,
            studio_voice_profile: "default".to_string(),
            noise_gate_enabled: false,
            noise_gate_db: -46.0,
            auto_gain_enabled: false,
            auto_gain_target_db: -16.0,
        };
        let clip = generate_sample_clip("fan", SAMPLE_RATE, 2.0);
        let mut saw_speech_hold = false;
        for chunk in clip.chunks(RNNOISE_FRAME_SAMPLES * 2) {
            let _ = proc.process_pcm16(chunk, &cfg);
            if proc.last_speech_prob > RNNOISE_VAD_THRESHOLD {
                assert_eq!(
                    proc.vad_hold_frames, 18,
                    "speech frame should set the 18-frame VAD hold"
                );
                saw_speech_hold = true;
                break;
            }
        }
        assert!(
            saw_speech_hold,
            "expected a speech-prob frame in the fan clip"
        );
    }

    #[test]
    fn agc_does_not_boost_loud_pure_noise_without_vad_speech() {
        // Python parity / typing_echo fix: with a neural backend and no VAD speech,
        // loud non-speech (fan noise standing in for keyboard clicks) must not pull
        // the AGC gain up. AGC-on output should track AGC-off output closely.
        let clip = generate_sample_clip("pure_noise", SAMPLE_RATE, 3.0);
        let base = AudioProcessConfig {
            highpass_enabled: true,
            highpass_hz: 85.0,
            noise_removal_enabled: true,
            noise_removal_strength: 0.9,
            room_echo_removal_enabled: false,
            room_echo_removal_strength: 0.5,
            studio_voice_enabled: false,
            studio_voice_profile: "default".to_string(),
            noise_gate_enabled: false,
            noise_gate_db: -46.0,
            auto_gain_enabled: false,
            auto_gain_target_db: -16.0,
        };

        let mut proc_off = AudioProcessor::new(SAMPLE_RATE);
        let mut out_off = Vec::new();
        for chunk in clip.chunks(RNNOISE_FRAME_SAMPLES * 2) {
            out_off.extend_from_slice(&proc_off.process_pcm16(chunk, &base));
        }

        let mut cfg_on = base.clone();
        cfg_on.auto_gain_enabled = true;
        let mut proc_on = AudioProcessor::new(SAMPLE_RATE);
        let mut out_on = Vec::new();
        for chunk in clip.chunks(RNNOISE_FRAME_SAMPLES * 2) {
            out_on.extend_from_slice(&proc_on.process_pcm16(chunk, &cfg_on));
        }

        // Skip the first second: the RNNoise GRU is cold and briefly reports VAD
        // speech on stationary noise (AGC gain then decays back to unity).
        let skip = SAMPLE_RATE as usize * 2; // 1 s of pcm16 bytes
        let (off_rms, _) = compute_rms_db(&pcm16_to_f32(&out_off[skip..]));
        let (on_rms, _) = compute_rms_db(&pcm16_to_f32(&out_on[skip..]));
        assert!(
            on_rms < off_rms + 2.0,
            "AGC boosted non-speech noise: off={off_rms:.1} dB on={on_rms:.1} dB"
        );
    }

    #[test]
    fn spectral_dereverb_floor_deep_after_loud_burst_decays() {
        // Python parity: dereverb per-bin gain floor is 0.10 (~-20 dB), not 0.25.
        // Prime the reverb envelope with a loud burst, then feed much quieter noise:
        // the late-reflection estimate stays above the quiet magnitude, so the
        // dereverb gain settles at the floor and the tail is attenuated >14 dB.
        let mut proc = AudioProcessor::with_backend(SAMPLE_RATE, AudioBackend::Dsp);
        let mut stream: Vec<f32> = (0..2 * SAMPLE_RATE as usize)
            .map(|i| {
                let amp = if i < SAMPLE_RATE as usize { 0.5 } else { 0.05 };
                (amp * (2.0 * PI * 300.0 * i as f64 / f64::from(SAMPLE_RATE)).sin()) as f32
            })
            .collect();
        // Feed one continuous stream in 480-sample chunks (as the live path does).
        for chunk in stream.chunks_mut(RNNOISE_FRAME_SAMPLES) {
            proc.process_spectral_in_place(chunk, false, 0.0, true, 0.7);
        }
        // Measure the quiet tail shortly after the loud burst ends, while the
        // reverb envelope is still ~100x the quiet magnitude (before its
        // 0.88-per-hop decay catches up, ~30 hops) and the smoothed per-bin
        // gain has settled onto the 0.10 floor.
        let tail_start = SAMPLE_RATE as usize + 2400;
        let tail_end = SAMPLE_RATE as usize + 4800;
        let quiet_ref: Vec<f32> = (tail_start..tail_end)
            .map(|i| (0.05 * (2.0 * PI * 300.0 * i as f64 / f64::from(SAMPLE_RATE)).sin()) as f32)
            .collect();
        let (in_rms, _) = compute_rms_db(&quiet_ref);
        let (out_rms, _) = compute_rms_db(&stream[tail_start..tail_end]);
        assert!(
            out_rms < in_rms - 14.0,
            "dereverb tail attenuation too shallow (floor 0.10 expected): in={in_rms:.1} dB out={out_rms:.1} dB"
        );
    }
}
