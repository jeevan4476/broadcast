//! Mic test: record a short raw clip from the physical mic, run it through the offline
//! `AudioProcessor`, and write raw + processed WAVs (mirrors `AudioEngine.record_mic_test`).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use nvb_core::config::BroadcastConfig;
use serde::Serialize;

use crate::engine::{mic_config_from_broadcast, resolve_physical_mic_named};
use crate::{
    build_pulse_record_args, compute_rms_db, compute_waveform_peaks, f32_to_pcm16, pcm16_to_f32,
    write_wav_mono16, AudioBackend, AudioProcessConfig, AudioProcessor, DEFAULT_LATENCY_MS,
    RNNOISE_FRAME_SAMPLES, SAMPLE_RATE,
};

/// Number of envelope points in the returned waveforms (matches Python).
pub const WAVEFORM_POINTS: usize = 120;

/// Result of a mic test; field names match Python's `MicTestResult` exactly.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct MicTestResult {
    pub duration_sec: f64,
    pub raw_wav_path: String,
    pub processed_wav_path: String,
    pub raw_rms_db: f64,
    pub processed_rms_db: f64,
    pub noise_floor_reduction_db: f64,
    pub raw_waveform: Vec<f64>,
    pub processed_waveform: Vec<f64>,
    /// No-reference voice quality of the processed clip (see `quality`).
    pub quality: Option<crate::quality::QualityReport>,
    /// Same analysis of the unprocessed clip (baseline for before/after display).
    pub quality_raw: Option<crate::quality::QualityReport>,
}

/// Default output dir, same as Python: `<tmp>/nv-broadcast-test`.
pub fn default_out_dir() -> PathBuf {
    std::env::temp_dir().join("nv-broadcast-test")
}

/// Offline half: run recorded mono samples through `AudioProcessor` in 10 ms frames.
pub fn process_recorded(
    raw: &[f32],
    dsp_cfg: &AudioProcessConfig,
    backend: AudioBackend,
) -> Vec<f32> {
    let mut dsp = AudioProcessor::with_backend(SAMPLE_RATE, backend);
    let mut out = Vec::with_capacity(raw.len());
    for frame in raw.chunks(RNNOISE_FRAME_SAMPLES) {
        out.extend_from_slice(&dsp.process_samples(frame, dsp_cfg));
    }
    out
}

fn round_to(v: f64, places: i32) -> f64 {
    let m = 10f64.powi(places);
    (v * m).round_ties_even() / m
}

/// Build the result and write both WAVs from raw/processed samples.
pub fn finish_mic_test(
    raw: &[f32],
    processed: &[f32],
    out_dir: &Path,
) -> Result<MicTestResult, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("cannot create {out_dir:?}: {e}"))?;
    let raw_path = out_dir.join("mic_raw.wav");
    let proc_path = out_dir.join("mic_processed.wav");
    let raw_bytes = f32_to_pcm16(raw);
    let proc_bytes = f32_to_pcm16(processed);
    write_wav_mono16(&raw_path, &raw_bytes, SAMPLE_RATE).map_err(|e| e.to_string())?;
    write_wav_mono16(&proc_path, &proc_bytes, SAMPLE_RATE).map_err(|e| e.to_string())?;
    let (raw_rms, _) = compute_rms_db(&pcm16_to_f32(&raw_bytes));
    let (proc_rms, _) = compute_rms_db(&pcm16_to_f32(&proc_bytes));
    Ok(MicTestResult {
        duration_sec: round_to(raw_bytes.len() as f64 / (2.0 * f64::from(SAMPLE_RATE)), 2),
        raw_wav_path: raw_path.to_string_lossy().into_owned(),
        processed_wav_path: proc_path.to_string_lossy().into_owned(),
        raw_rms_db: round_to(raw_rms, 1),
        processed_rms_db: round_to(proc_rms, 1),
        noise_floor_reduction_db: round_to((raw_rms - proc_rms).max(0.0), 1),
        raw_waveform: compute_waveform_peaks(&raw_bytes, WAVEFORM_POINTS),
        processed_waveform: compute_waveform_peaks(&proc_bytes, WAVEFORM_POINTS),
        quality: Some(crate::quality::analyze(raw, processed, SAMPLE_RATE)),
        quality_raw: Some(crate::quality::analyze(raw, raw, SAMPLE_RATE)),
    })
}

/// Capture `secs` of mono float32 audio from `device` with the engine's `parec` arguments.
fn capture_raw(device: &str, secs: f32) -> Result<Vec<f32>, String> {
    let args = build_pulse_record_args(
        device,
        "nvb_mic_test_cap",
        SAMPLE_RATE,
        1,
        DEFAULT_LATENCY_MS,
    );
    let mut child = Command::new(&args[0])
        .args(&args[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Failed to spawn parec for mic test: {e}"))?;
    let mut stdout = child.stdout.take().ok_or("parec stdout unavailable")?;
    let target = (f64::from(SAMPLE_RATE) * f64::from(secs)) as usize * 4;
    let (tx, rx) = mpsc::channel::<Vec<u8>>();
    let reader = std::thread::spawn(move || {
        let mut buf = vec![0u8; 19_200];
        while let Ok(n) = stdout.read(&mut buf) {
            if n == 0 || tx.send(buf[..n].to_vec()).is_err() {
                break;
            }
        }
    });
    let deadline = Instant::now() + Duration::from_secs_f32(secs + 2.5);
    let mut bytes: Vec<u8> = Vec::with_capacity(target);
    while bytes.len() < target {
        let Some(left) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        match rx.recv_timeout(left) {
            Ok(chunk) => bytes.extend_from_slice(&chunk),
            Err(_) => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    let _ = reader.join();
    bytes.truncate(target);
    if bytes.is_empty() {
        return Err("Mic test captured no audio".to_string());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c).clamp(-1.0, 1.0))
        .collect())
}

/// Record `secs` from the configured physical mic, process offline, write both WAVs.
pub fn record_mic_test(
    cfg: &BroadcastConfig,
    secs: f32,
    out_dir: &Path,
) -> Result<MicTestResult, String> {
    let phys = resolve_physical_mic_named(&cfg.microphone.device)?;
    let raw = capture_raw(phys.as_str(), secs)?;
    let processed = process_recorded(
        &raw,
        &mic_config_from_broadcast(cfg),
        AudioBackend::from_config_str(&cfg.audio_backend),
    );
    finish_mic_test(&raw, &processed, out_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2 s synthetic: first 1 s fan noise only, second 1 s fan + voiced harmonics.
    fn synth() -> Vec<f32> {
        let n = SAMPLE_RATE as usize * 2;
        let mut lcg: u32 = 12_345;
        let mut lp = 0.0_f32;
        (0..n)
            .map(|i| {
                lcg = lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let white = (lcg >> 8) as f32 / 8_388_608.0 - 1.0;
                lp += 0.2 * (white - lp);
                let t = i as f32 / SAMPLE_RATE as f32;
                let fan = 0.08 * lp + 0.01 * (2.0 * std::f32::consts::PI * 120.0 * t).sin();
                let voice = if i >= n / 2 {
                    let env = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 3.0 * t).sin();
                    env * (0.15 * (2.0 * std::f32::consts::PI * 200.0 * t).sin()
                        + 0.08 * (2.0 * std::f32::consts::PI * 400.0 * t).sin()
                        + 0.05 * (2.0 * std::f32::consts::PI * 800.0 * t).sin())
                } else {
                    0.0
                };
                fan + voice
            })
            .collect()
    }

    fn rms_db(x: &[f32]) -> f64 {
        compute_rms_db(x).0
    }

    #[test]
    fn process_recorded_keeps_length_and_suppresses_noise_floor() {
        let raw = synth();
        let cfg = AudioProcessConfig::default();
        let out = process_recorded(&raw, &cfg, AudioBackend::Nnnoiseless);
        assert_eq!(out.len(), raw.len());
        // Noise-only window, after the denoiser has converged.
        let w = SAMPLE_RATE as usize / 2..SAMPLE_RATE as usize;
        let (r, p) = (rms_db(&raw[w.clone()]), rms_db(&out[w]));
        assert!(p < r - 10.0, "raw {r:.1} dB vs processed {p:.1} dB");
    }

    #[test]
    fn finish_writes_wavs_with_python_field_names() {
        let raw = synth();
        let out = process_recorded(
            &raw,
            &AudioProcessConfig::default(),
            AudioBackend::Nnnoiseless,
        );
        let dir = std::env::temp_dir().join(format!("nvb_mic_test_{}", std::process::id()));
        let res = finish_mic_test(&raw, &out, &dir).unwrap();
        assert_eq!(res.duration_sec, 2.0);
        assert_eq!(res.raw_waveform.len(), WAVEFORM_POINTS);
        assert_eq!(res.processed_waveform.len(), WAVEFORM_POINTS);
        assert!(res.noise_floor_reduction_db >= 0.0);
        assert!(Path::new(&res.raw_wav_path).is_file());
        assert!(Path::new(&res.processed_wav_path).is_file());
        let v = serde_json::to_value(&res).unwrap();
        for k in [
            "duration_sec",
            "raw_wav_path",
            "processed_wav_path",
            "raw_rms_db",
            "processed_rms_db",
            "noise_floor_reduction_db",
            "raw_waveform",
            "processed_waveform",
            "quality",
            "quality_raw",
        ] {
            assert!(v.get(k).is_some(), "missing {k}");
        }
        assert!(v["quality"]["score_0_100"].is_u64());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
