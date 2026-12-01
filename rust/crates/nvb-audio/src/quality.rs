//! No-reference voice quality report.
//!
//! Speech / non-speech frames are labelled on the *raw* signal with an energy
//! VAD (20 ms frames; speech = more than 10 dB above the 10th-percentile frame
//! level and above -55 dBFS). The processed signal is then measured on the same
//! frame labels:
//!
//! * `voice_snr_db`      = mean speech-frame level - median non-speech level (processed)
//! * `noise_floor_dbfs`  = median non-speech frame level of the processed signal
//! * `silence_atten_db`  = median raw non-speech level - median processed non-speech level
//! * `clip_pct`          = % of processed samples with |x| >= 0.999
//!
//! Score (0..100) = 0.55*snr_map + 0.30*floor_map + 0.15*clip_map where
//! snr_map: 10 dB -> 0, 40 dB -> 100; floor_map: -35 dBFS -> 0, -70 dBFS -> 100;
//! clip_map: 0 % -> 100, 5 % -> 0 (all clamped, linear). So ~100 is studio,
//! ~60 an acceptable call.

use serde::Serialize;

pub const FRAME_MS: usize = 20;
const SPEECH_MARGIN_DB: f32 = 10.0;
const SPEECH_MIN_DBFS: f32 = -55.0;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct QualityReport {
    pub voice_snr_db: f32,
    pub noise_floor_dbfs: f32,
    pub silence_atten_db: f32,
    pub clip_pct: f32,
    pub score_0_100: u8,
    pub verdict: &'static str,
}

fn frame_db(f: &[f32]) -> f32 {
    if f.is_empty() {
        return -100.0;
    }
    let ms = f.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / f.len() as f64;
    (10.0 * ms.max(1e-10).log10()) as f32
}

fn power_mean_db(levels: &[f32]) -> f32 {
    if levels.is_empty() {
        return -100.0;
    }
    let p = levels
        .iter()
        .map(|&d| 10f64.powf(f64::from(d) / 10.0))
        .sum::<f64>()
        / levels.len() as f64;
    (10.0 * p.max(1e-10).log10()) as f32
}

/// Median level: robust against speech onsets/tails the VAD labelled as quiet.
fn median_db(levels: &[f32]) -> f32 {
    if levels.is_empty() {
        return -100.0;
    }
    let mut v = levels.to_vec();
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

fn lin_map(v: f32, at0: f32, at100: f32) -> f32 {
    (((v - at0) / (at100 - at0)) * 100.0).clamp(0.0, 100.0)
}

pub fn verdict_for(score: u8) -> &'static str {
    match score {
        85..=100 => "studio",
        70..=84 => "good",
        55..=69 => "acceptable call",
        _ => "poor",
    }
}

pub fn analyze(raw: &[f32], processed: &[f32], sr: u32) -> QualityReport {
    let n = (sr as usize * FRAME_MS / 1000).max(1);
    let len = raw.len().min(processed.len());
    let (raw, proc_) = (&raw[..len], &processed[..len]);
    let raw_db: Vec<f32> = raw.chunks_exact(n).map(frame_db).collect();
    let proc_db: Vec<f32> = proc_.chunks_exact(n).map(frame_db).collect();

    let mut sorted = raw_db.clone();
    sorted.sort_by(f32::total_cmp);
    let floor = sorted.get(sorted.len() / 10).copied().unwrap_or(-100.0);
    let thresh = (floor + SPEECH_MARGIN_DB).max(SPEECH_MIN_DBFS);
    let speech: Vec<bool> = raw_db.iter().map(|&d| d > thresh).collect();

    let pick = |db: &[f32], want: bool| -> Vec<f32> {
        db.iter()
            .zip(&speech)
            .filter(|(_, &s)| s == want)
            .map(|(&d, _)| d)
            .collect()
    };
    let speech_proc = pick(&proc_db, true);
    let mut quiet_proc = pick(&proc_db, false);
    let mut quiet_raw = pick(&raw_db, false);
    if quiet_proc.is_empty() {
        // Continuous speech: fall back to the quietest 10 % of frames.
        let k = (proc_db.len() / 10).max(1).min(proc_db.len());
        let mut idx: Vec<usize> = (0..proc_db.len()).collect();
        idx.sort_by(|&a, &b| proc_db[a].total_cmp(&proc_db[b]));
        quiet_proc = idx[..k].iter().map(|&i| proc_db[i]).collect();
        quiet_raw = idx[..k].iter().map(|&i| raw_db[i]).collect();
    }
    let noise_floor = median_db(&quiet_proc);
    let (voice_snr, speech_found) = if speech_proc.is_empty() {
        (0.0, false)
    } else {
        (power_mean_db(&speech_proc) - noise_floor, true)
    };
    let silence_atten = median_db(&quiet_raw) - noise_floor;
    let clipped = proc_.iter().filter(|s| s.abs() >= 0.999).count();
    let clip_pct = if proc_.is_empty() {
        0.0
    } else {
        100.0 * clipped as f32 / proc_.len() as f32
    };

    let snr_map = if speech_found {
        lin_map(voice_snr, 10.0, 40.0)
    } else {
        0.0
    };
    let score = 0.55 * snr_map
        + 0.30 * lin_map(noise_floor, -35.0, -70.0)
        + 0.15 * lin_map(clip_pct, 5.0, 0.0);
    let score = score.round().clamp(0.0, 100.0) as u8;
    QualityReport {
        voice_snr_db: (voice_snr * 10.0).round() / 10.0,
        noise_floor_dbfs: (noise_floor * 10.0).round() / 10.0,
        silence_atten_db: (silence_atten * 10.0).round() / 10.0,
        clip_pct: (clip_pct * 100.0).round() / 100.0,
        score_0_100: score,
        verdict: verdict_for(score),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 48_000;

    /// Deterministic white-ish noise in [-1, 1].
    fn noise(n: usize, amp: f32, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 8_388_608.0 - 1.0) * amp
            })
            .collect()
    }

    /// Voiced-like bursts (harmonics of 140 Hz) gated 0.6 s on / 0.4 s off for 4 s.
    fn speech(peak: f32) -> Vec<f32> {
        (0..SR as usize * 4)
            .map(|i| {
                let t = i as f32 / SR as f32;
                if (t % 1.0) > 0.6 {
                    return 0.0;
                }
                let env = (std::f32::consts::PI * (t % 1.0) / 0.6).sin();
                let v: f32 = (1..8)
                    .map(|h| (2.0 * std::f32::consts::PI * 140.0 * h as f32 * t).sin() / h as f32)
                    .sum();
                peak * env * v / 2.0
            })
            .collect()
    }

    fn mix(a: &[f32], b: &[f32], gb: f32) -> Vec<f32> {
        a.iter().zip(b).map(|(x, y)| x + y * gb).collect()
    }

    #[test]
    fn clean_speech_scores_studio() {
        let s = mix(&speech(0.3), &noise(SR as usize * 4, 0.00025, 1), 1.0);
        let r = analyze(&s, &s, SR);
        assert!(r.score_0_100 >= 85, "{r:?}");
    }

    #[test]
    fn unprocessed_fan_noise_scores_low_and_processing_recovers() {
        let sp = speech(0.3);
        let fan = noise(SR as usize * 4, 0.05, 2);
        let raw = mix(&sp, &fan, 1.0);
        let before = analyze(&raw, &raw, SR);
        assert!(before.score_0_100 <= 55, "{before:?}");
        // "Processed": noise attenuated ~26 dB.
        let proc_ = mix(&sp, &fan, 0.05);
        let after = analyze(&raw, &proc_, SR);
        assert!(after.score_0_100 >= 75, "{after:?}");
        assert!(after.silence_atten_db > 20.0, "{after:?}");
        assert!(after.voice_snr_db > before.voice_snr_db + 15.0);
    }

    #[test]
    fn clipping_is_reported() {
        let s: Vec<f32> = speech(1.6).iter().map(|v| v.clamp(-1.0, 1.0)).collect();
        let r = analyze(&s, &s, SR);
        assert!(r.clip_pct > 1.0, "{r:?}");
    }

    #[test]
    fn silence_and_empty_do_not_panic() {
        let z = vec![0.0f32; SR as usize];
        let r = analyze(&z, &z, SR);
        assert!(r.score_0_100 <= 60 && !r.verdict.is_empty());
        let e = analyze(&[], &[], SR);
        assert_eq!(e.clip_pct, 0.0);
    }
}
