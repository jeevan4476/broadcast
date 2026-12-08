//! NVIDIA Broadcast (Linux) native Rust CLI (`nvb-cli`) and unified benchmark driver.
//!
//! Drop-in `clap` replacement for `nv-broadcast` (`doctor`, `status`, `devices`,
//! `effects`, `mic`, `speaker`, `camera`, `serve`, and `bench`).

use std::env;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand};
use nvb_audio::{
    build_isolated_pw_cat_args, compute_rms_db, f32_to_pcm16, generate_sample_clip,
    is_pw_link_active, parse_pw_links, pcm16_to_f32, read_wav_mono16, write_wav_mono16,
    AudioBackend, AudioProcessConfig, AudioProcessor, FileProcessor, PhysicalDevice,
    PipeWireVirtualManager, PwCatMode, RoutingError, DEFAULT_LATENCY_MS, RNNOISE_FRAME_SAMPLES,
    SAMPLE_RATE,
};
use nvb_core::camera_state::CameraState;
use nvb_core::config::{clamp_float, BroadcastConfig, INCOMPATIBLE_GROUPS};
use nvb_core::devices::{build_devices_payload, probe_capabilities};
use nvb_core::doctor::{cuda_runtime_hint, format_doctor_text, run_doctor};
use nvb_core::{APP_NAME, APP_VERSION};
use serde_json::{json, Map, Value};

const CONFIG_ORACLE_JSON: &str = include_str!("../../../fixtures/config_oracle.json");

/// Shared CUDA-runtime hint when this host has an NVIDIA GPU but no
/// discoverable ONNX Runtime (GPU segmentation would fall back silently).
fn gpu_runtime_hint() -> Option<&'static str> {
    if nvb_video::find_onnxruntime_dylib().is_some() {
        return None;
    }
    let gpu = probe_capabilities()["gpu"]["available"]
        .as_bool()
        .unwrap_or(false);
    cuda_runtime_hint(gpu, false)
}

/// Python `_parse_bool`: 1/true/on/yes/enable(d) and 0/false/off/no/disable(d).
fn parse_bool(val: &str) -> Result<bool, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" | "enable" | "enabled" => Ok(true),
        "0" | "false" | "off" | "no" | "disable" | "disabled" => Ok(false),
        _ => Err(format!("Invalid boolean value: {val}")),
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "nv-broadcast",
    version = APP_VERSION,
    about = "NVIDIA Broadcast for Linux — PipeWire Neural Audio & GPU V4L2 Camera Suite (Rust)"
)]
struct Cli {
    /// Path to config.json
    #[arg(long)]
    config: Option<PathBuf>,

    /// Emit machine-readable JSON output
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Inspect GPU, PipeWire, V4L2 camera, v4l2loopback, and neural AI backends
    Doctor,
    /// Show current configuration, effect state, and virtual devices
    Status,
    /// List microphones, speakers, and V4L2 cameras
    Devices {
        #[arg(long)]
        all: bool,
    },
    /// Describe all supported NVIDIA Broadcast effect IDs and parameters
    Effects,
    /// Configure microphone device and effects
    Mic {
        #[arg(long)]
        device: Option<String>,
        #[arg(long, value_parser = ["auto", "pyrnnoise", "deepfilternet", "rnnoise_ladspa", "webrtc_aec", "ffmpeg_afftdn", "dsp"])]
        backend: Option<String>,
        #[arg(long, value_parser = parse_bool)]
        noise_removal: Option<bool>,
        #[arg(long)]
        noise_strength: Option<f64>,
        #[arg(long, value_parser = parse_bool)]
        echo_removal: Option<bool>,
        #[arg(long)]
        echo_strength: Option<f64>,
        #[arg(long, value_parser = parse_bool)]
        studio_voice: Option<bool>,
        #[arg(long, value_parser = ["default", "bright", "full", "warm"])]
        mic_profile: Option<String>,
        #[arg(long, value_parser = parse_bool)]
        highpass: Option<bool>,
        #[arg(long)]
        highpass_hz: Option<i64>,
        #[arg(long, value_parser = parse_bool)]
        noise_gate: Option<bool>,
        #[arg(long, value_parser = parse_bool)]
        auto_gain: Option<bool>,
    },
    /// Record a short mic clip and write raw + processed WAVs
    TestMic {
        /// Seconds to record (clamped 1-10)
        #[arg(long, default_value_t = 5.0)]
        seconds: f32,
        /// Play back the clip(s) afterwards
        #[arg(long, default_value = "none", value_parser = ["none", "raw", "processed", "both"])]
        play: String,
        /// Output directory (default: <tmp>/nv-broadcast-test)
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Write native PipeWire filter-chain config to ~/.config/pipewire/
    InstallFilter {
        #[arg(long, default_value = "auto", value_parser = ["auto", "webrtc_aec", "rnnoise_ladspa", "deepfilternet"])]
        backend: String,
        /// Print generated config without writing
        #[arg(long)]
        dry_run: bool,
    },
    /// Download/verify neural segmentation and face/iris landmark models
    DownloadModels {
        /// Only this model key (default: all)
        #[arg(long)]
        model: Option<String>,
        /// Also download and extract the ONNX Runtime GPU libraries (no Python needed)
        #[arg(long)]
        runtime: bool,
        /// All models (the default; accepted for install-deps.sh)
        #[arg(long)]
        all: bool,
    },
    /// Configure speaker output and incoming audio effects
    Speaker {
        #[arg(long)]
        device: Option<String>,
        #[arg(long, value_parser = parse_bool)]
        noise_removal: Option<bool>,
        #[arg(long)]
        noise_strength: Option<f64>,
        #[arg(long, value_parser = parse_bool)]
        echo_removal: Option<bool>,
        #[arg(long)]
        echo_strength: Option<f64>,
    },
    /// Configure webcam, resolution, and video effects
    Camera {
        #[arg(long)]
        device: Option<String>,
        #[arg(long)]
        output_device: Option<String>,
        #[arg(long, value_parser = parse_bool)]
        on_demand: Option<bool>,
        #[arg(long)]
        idle_timeout: Option<f64>,
        #[arg(long, value_parser = parse_bool)]
        blur: Option<bool>,
        #[arg(long)]
        blur_strength: Option<f64>,
        #[arg(long, value_parser = ["performance", "quality"])]
        blur_mode: Option<String>,
        #[arg(long, value_parser = parse_bool)]
        replace: Option<bool>,
        #[arg(long)]
        replace_image: Option<String>,
        #[arg(long, value_parser = ["studio_dark", "office_blur", "neon_green", "soft_daylight"])]
        replace_preset: Option<String>,
        #[arg(long, value_parser = parse_bool)]
        remove: Option<bool>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        height: Option<u32>,
        #[arg(long)]
        fps: Option<u32>,
        #[arg(long, value_parser = parse_bool)]
        mirror: Option<bool>,
        #[arg(long, value_parser = parse_bool)]
        split: Option<bool>,
        #[arg(long, value_parser = parse_bool)]
        auto_frame: Option<bool>,
        #[arg(long)]
        zoom: Option<f64>,
        #[arg(long, value_parser = parse_bool)]
        eye_contact: Option<bool>,
        #[arg(long)]
        eye_contact_strength: Option<f64>,
        #[arg(long, value_parser = parse_bool)]
        look_away: Option<bool>,
        #[arg(long, value_parser = parse_bool)]
        denoise: Option<bool>,
        #[arg(long, value_parser = parse_bool)]
        key_light: Option<bool>,
        #[arg(long)]
        warmth: Option<f64>,
        #[arg(long, value_parser = parse_bool)]
        vignette: Option<bool>,
        #[arg(long)]
        vignette_strength: Option<f64>,
        #[arg(long, value_parser = parse_bool)]
        face_tracking: Option<bool>,
    },
    /// Inspect or set physical webcam hardware controls
    V4l2 {
        #[arg(long, default_value = "/dev/video0")]
        device: String,
        /// CONTROL VALUE (repeatable)
        #[arg(long = "set", num_args = 2, value_names = ["CONTROL", "VALUE"], action = clap::ArgAction::Append)]
        set: Vec<String>,
    },
    /// Start virtual microphone, speakers, and/or camera pipeline
    Start {
        #[arg(long)]
        mic: bool,
        #[arg(long)]
        speaker: bool,
        #[arg(long)]
        camera: bool,
        #[arg(long)]
        all: bool,
        /// Auto-stop after N seconds (0 = until Ctrl+C)
        #[arg(long, default_value_t = 0.0)]
        duration: f64,
    },
    /// Tear down any active nv-broadcast PipeWire virtual audio modules
    Stop,
    /// Show Linux dependency setup instructions
    InstallDeps {
        #[arg(long, default_value_t = true)]
        print_only: bool,
    },
    /// Launch the desktop interface
    Gui {
        #[arg(long, default_value = "mic", value_parser = ["mic", "speakers", "camera", "files", "settings"])]
        tab: String,
        // Kept hidden for parse compatibility with scripts written for the
        // retired Python GTK GUI; the Electron UI is launched regardless.
        #[arg(long, hide = true)]
        gtk: bool,
    },
    /// Start the local HTTP/SSE/MJPEG daemon (nvb-daemon)
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 0)]
        port: u16,
        #[arg(long)]
        token: Option<String>,
        #[arg(long)]
        autostart: bool,
        #[arg(long)]
        daemon_file: bool,
    },
    /// Enhance an audio or video file (including screen recordings) with Broadcast effects
    ProcessFile {
        /// Input audio or video file path
        input: String,
        /// Output file path (defaults to ~/Videos or ~/Music/NVIDIA Broadcast/*_broadcast.*)
        #[arg(short = 'o', long)]
        output: Option<String>,
        /// Skip audio processing
        #[arg(long)]
        no_audio: bool,
        /// Skip video processing (lossless video stream-copy)
        #[arg(long)]
        no_video: bool,
    },
    /// Internal benchmark driver used by `bench/run_suite.py`
    Bench {
        #[command(subcommand)]
        sub: BenchCmd,
    },
}

#[derive(Subcommand, Debug)]
enum BenchCmd {
    Capabilities,
    ConfigBench {
        #[arg(long, default_value_t = 1000)]
        iterations: usize,
    },
    PcmBench {
        #[arg(long, default_value_t = 2000)]
        frames: usize,
    },
    AudioFile {
        #[arg(long = "in")]
        in_path: String,
        #[arg(long = "out")]
        out_path: String,
        #[arg(long, default_value = "{}")]
        config: String,
        #[arg(long, default_value = "nnnoiseless")]
        backend: String,
    },
    AudioLoop {
        #[arg(long, default_value_t = 2000)]
        frames: usize,
        #[arg(long, default_value = "nnnoiseless")]
        backend: String,
    },
    Reliability,
}

fn default_config_path() -> PathBuf {
    let base = env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            home.join(".config")
        });
    base.join("nv-broadcast").join("config.json")
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn summarize_us(mut samples_us: Vec<f64>) -> Value {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let total_us: f64 = samples_us.iter().sum();
    let count = samples_us.len();
    let mean_us = if count > 0 {
        total_us / count as f64
    } else {
        0.0
    };
    json!({
        "count": count,
        "total_ms": (total_us / 1000.0 * 1000.0).round() / 1000.0,
        "min_us": (percentile(&samples_us, 0.0) * 100.0).round() / 100.0,
        "mean_us": (mean_us * 100.0).round() / 100.0,
        "p50_us": (percentile(&samples_us, 0.50) * 100.0).round() / 100.0,
        "p95_us": (percentile(&samples_us, 0.95) * 100.0).round() / 100.0,
        "p99_us": (percentile(&samples_us, 0.99) * 100.0).round() / 100.0,
        "p999_us": (percentile(&samples_us, 0.999) * 100.0).round() / 100.0,
        "max_us": (percentile(&samples_us, 1.0) * 100.0).round() / 100.0,
    })
}

fn summarize_latency_us_map(mut samples_us: Vec<f64>) -> Value {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let total_us: f64 = samples_us.iter().sum();
    let count = samples_us.len();
    let mean_us = if count > 0 {
        total_us / count as f64
    } else {
        0.0
    };
    json!({
        "count": count,
        "min": (percentile(&samples_us, 0.0) * 1000.0).round() / 1000.0,
        "mean": (mean_us * 1000.0).round() / 1000.0,
        "p50": (percentile(&samples_us, 0.50) * 1000.0).round() / 1000.0,
        "p95": (percentile(&samples_us, 0.95) * 1000.0).round() / 1000.0,
        "p99": (percentile(&samples_us, 0.99) * 1000.0).round() / 1000.0,
        "p999": (percentile(&samples_us, 0.999) * 1000.0).round() / 1000.0,
        "max": (percentile(&samples_us, 1.0) * 1000.0).round() / 1000.0,
    })
}

fn read_self_rss_kb() -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(kb) = tok.parse::<u64>() {
                    return kb;
                }
            }
        }
    }
    0
}

fn daemon_state_file() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".config")
        })
        .join("nv-broadcast/daemon.json")
}

/// POST `/api/camera/<action>` to the daemon described by `state_file`.
fn daemon_camera(state_file: &std::path::Path, action: &str) -> (bool, String) {
    const NOT_RUNNING: &str =
        "no running daemon; start one with `nv-broadcast serve --autostart --daemon-file`";
    let Some(state) = std::fs::read_to_string(state_file)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
    else {
        return (false, NOT_RUNNING.to_string());
    };
    let (Some(url), Some(token)) = (state["url"].as_str(), state["token"].as_str()) else {
        return (false, NOT_RUNNING.to_string());
    };
    let response = ureq::post(&format!("{url}/api/camera/{action}"))
        .set(nvb_core::api_contract::AUTH_HEADER, token)
        .set("Content-Type", "application/json")
        .timeout(Duration::from_secs(10))
        .send_string("{}")
        .map_err(|e| e.to_string())
        .and_then(|r| r.into_string().map_err(|e| e.to_string()))
        .and_then(|t| serde_json::from_str::<Value>(&t).map_err(|e| e.to_string()));
    match response {
        Ok(v) => (
            v["ok"].as_bool().unwrap_or(false),
            v["message"].as_str().unwrap_or_default().to_string(),
        ),
        Err(e) => (false, format!("{NOT_RUNNING} ({e})")),
    }
}

fn capabilities_payload() -> Value {
    json!({
        "target": "rust",
        "app": APP_NAME,
        "version": APP_VERSION,
        "phase": "R4",
        "audio_backend": "nnnoiseless",
        "capabilities": {
            "config_bench": true,
            "pcm_bench": true,
            "reliability_core": true,
            "audio_dsp": true,
            "daemon_http": true,
            "cli_full": true,
            "video_pipeline": true,
            "file_processor": true
        },
        "pending_phases": {}
    })
}

fn run_config_bench(iterations: usize) -> Value {
    let dirty = json!({
        "audio_backend": "invalid_backend",
        "segmentation_backend": "invalid_seg",
        "microphone": {
            "highpass_hz": 9999,
            "noise_gate_db": -120.0,
            "auto_gain_target_db": 10.0,
            "effects": {
                "noise_removal": {"enabled": true, "strength": 1.9},
                "room_echo_removal": {"enabled": true, "strength": -0.3},
                "studio_voice": {"enabled": false, "micProfile": "alien"}
            }
        },
        "camera": {
            "split_position": 0.99,
            "idle_timeout_sec": 0.01,
            "effects": {
                "background_blur": {"enabled": true, "strength": 2.0, "mode": "ultra"}
            }
        }
    });

    let mut latencies_us = Vec::with_capacity(iterations);
    let wall_start = Instant::now();
    let mut last_conflicts = 0usize;

    for _ in 0..iterations {
        let t0 = Instant::now();
        let mut cfg = BroadcastConfig::from_json_override(&dirty);
        let res = cfg.set_effect("studio_voice", Some(true), None, true);
        last_conflicts = res.disabled_conflicts.values().map(Vec::len).sum();
        let _ = cfg.set_effect("background_remove", Some(true), None, true);
        latencies_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }

    let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    let ops_per_sec = if wall_ms > 0.0 {
        (iterations as f64) / (wall_ms / 1000.0)
    } else {
        0.0
    };

    json!({
        "status": "ok",
        "iterations": iterations,
        "wall_ms": (wall_ms * 1000.0).round() / 1000.0,
        "ops_per_sec": (ops_per_sec * 10.0).round() / 10.0,
        "last_conflicts_disabled": last_conflicts,
        "latency": summarize_us(latencies_us),
    })
}

fn run_pcm_bench(frames: usize) -> Value {
    let sine_f32: Vec<f32> = (0..RNNOISE_FRAME_SAMPLES)
        .map(|i| (0.5 * (2.0 * PI * 440.0 * i as f64 / f64::from(SAMPLE_RATE)).sin()) as f32)
        .collect();
    let pcm_in = f32_to_pcm16(&sine_f32);

    let mut latencies_us = Vec::with_capacity(frames);
    let wall_start = Instant::now();
    let mut last_rms = -90.0_f64;

    for _ in 0..frames {
        let t0 = Instant::now();
        let floats = pcm16_to_f32(&pcm_in);
        let (rms_db, _peak_db) = compute_rms_db(&floats);
        let pcm_out = f32_to_pcm16(&floats);
        std::hint::black_box(&pcm_out);
        last_rms = rms_db;
        latencies_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }

    let wall_sec = wall_start.elapsed().as_secs_f64();
    let audio_sec = (frames * RNNOISE_FRAME_SAMPLES) as f64 / f64::from(SAMPLE_RATE);
    let rtf = if audio_sec > 0.0 {
        wall_sec / audio_sec
    } else {
        0.0
    };

    json!({
        "status": "ok",
        "frames": frames,
        "frame_samples": RNNOISE_FRAME_SAMPLES,
        "sample_rate": SAMPLE_RATE,
        "audio_sec": (audio_sec * 1000.0).round() / 1000.0,
        "wall_ms": (wall_sec * 1000.0 * 1000.0).round() / 1000.0,
        "rtf": (rtf * 1_000_000.0).round() / 1_000_000.0,
        "last_rms_db": (last_rms * 100.0).round() / 100.0,
        "latency": summarize_us(latencies_us),
    })
}

fn run_audio_file_bench(
    in_path: &str,
    out_path: &str,
    cfg_arg: &str,
    backend: &str,
) -> Result<Value, String> {
    let cfg_val: Value = if Path::new(cfg_arg).is_file() {
        let raw = fs::read_to_string(cfg_arg).map_err(|e| format!("failed reading config: {e}"))?;
        serde_json::from_str(&raw).map_err(|e| format!("invalid config json file: {e}"))?
    } else {
        serde_json::from_str(cfg_arg).map_err(|e| format!("invalid config json: {e}"))?
    };
    let cfg = AudioProcessConfig::from_json_value(&cfg_val);

    let (raw_pcm, sr) = read_wav_mono16(Path::new(in_path))
        .map_err(|e| format!("failed reading input WAV '{in_path}': {e}"))?;
    let mut proc = AudioProcessor::with_backend(sr, AudioBackend::from_name(backend));
    let chunk_bytes = RNNOISE_FRAME_SAMPLES * 2;
    let mut out_pcm = Vec::with_capacity(raw_pcm.len());

    let t0 = Instant::now();
    for chunk in raw_pcm.chunks(chunk_bytes) {
        out_pcm.extend_from_slice(&proc.process_pcm16(chunk, &cfg));
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    write_wav_mono16(Path::new(out_path), &out_pcm, sr)
        .map_err(|e| format!("failed writing output WAV '{out_path}': {e}"))?;

    Ok(json!({
        "status": "ok",
        "backend": proc.backend_name,
        "sample_rate": sr,
        "elapsed_ms": (elapsed_ms * 1000.0).round() / 1000.0,
        "rss_kb": read_self_rss_kb(),
        "meter": proc.last_meter,
    }))
}

fn run_audio_loop_bench(frames: usize, backend: &str) -> Value {
    let audio_backend = AudioBackend::from_name(backend);
    let clip = generate_sample_clip("fan_echo", SAMPLE_RATE, 2.0);
    let frame_bytes = RNNOISE_FRAME_SAMPLES * 2;
    let ring: Vec<&[u8]> = clip.chunks_exact(frame_bytes).collect();
    let audio_sec = (frames * RNNOISE_FRAME_SAMPLES) as f64 / f64::from(SAMPLE_RATE);

    let specs = [
        (
            "noise_removal",
            AudioProcessConfig {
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
            },
        ),
        (
            "room_echo_removal",
            AudioProcessConfig {
                highpass_enabled: true,
                highpass_hz: 85.0,
                noise_removal_enabled: true,
                noise_removal_strength: 0.85,
                room_echo_removal_enabled: true,
                room_echo_removal_strength: 0.6,
                studio_voice_enabled: false,
                studio_voice_profile: "default".to_string(),
                noise_gate_enabled: true,
                noise_gate_db: -46.0,
                auto_gain_enabled: true,
                auto_gain_target_db: -16.0,
            },
        ),
        (
            "studio_voice",
            AudioProcessConfig {
                highpass_enabled: true,
                highpass_hz: 85.0,
                noise_removal_enabled: false,
                noise_removal_strength: 0.85,
                room_echo_removal_enabled: false,
                room_echo_removal_strength: 0.5,
                studio_voice_enabled: true,
                studio_voice_profile: "warm".to_string(),
                noise_gate_enabled: true,
                noise_gate_db: -46.0,
                auto_gain_enabled: true,
                auto_gain_target_db: -16.0,
            },
        ),
    ];

    let mut workloads = Map::new();
    let mut backend_name = "nnnoiseless";

    for (wname, cfg) in &specs {
        let mut proc = AudioProcessor::with_backend(SAMPLE_RATE, audio_backend);
        backend_name = proc.backend_name;
        for i in 0..20 {
            let chunk = ring[i % ring.len()];
            std::hint::black_box(proc.process_pcm16(chunk, cfg));
        }
        let mut lats_us = Vec::with_capacity(frames);
        let wall_start = Instant::now();
        for i in 0..frames {
            let chunk = ring[i % ring.len()];
            let t0 = Instant::now();
            let out = proc.process_pcm16(chunk, cfg);
            std::hint::black_box(&out);
            lats_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }
        let wall_sec = wall_start.elapsed().as_secs_f64();
        let rtf = wall_sec / audio_sec.max(1e-9);
        let misses_2ms = lats_us.iter().filter(|&&v| v > 2000.0).count();
        let misses_10ms = lats_us.iter().filter(|&&v| v > 10_000.0).count();

        workloads.insert(
            (*wname).to_string(),
            json!({
                "frames": frames,
                "audio_sec": (audio_sec * 1000.0).round() / 1000.0,
                "wall_ms": (wall_sec * 1000.0 * 1000.0).round() / 1000.0,
                "rtf": (rtf * 1_000_000.0).round() / 1_000_000.0,
                "single_core_cpu_pct": (rtf * 100.0 * 1000.0).round() / 1000.0,
                "budget_misses_2ms": misses_2ms,
                "budget_misses_10ms": misses_10ms,
                "latency_us": summarize_latency_us_map(lats_us),
            }),
        );
    }

    let pcm_raw = run_pcm_bench(frames);
    let pcm_lat = &pcm_raw["latency"];
    let pcm_primitive = json!({
        "status": "ok",
        "frames": pcm_raw["frames"],
        "audio_sec": pcm_raw["audio_sec"],
        "wall_ms": pcm_raw["wall_ms"],
        "rtf": pcm_raw["rtf"],
        "latency_us": {
            "count": pcm_lat["count"],
            "min": pcm_lat["min_us"],
            "mean": pcm_lat["mean_us"],
            "p50": pcm_lat["p50_us"],
            "p95": pcm_lat["p95_us"],
            "p99": pcm_lat["p99_us"],
            "p999": pcm_lat["p999_us"],
            "max": pcm_lat["max_us"],
        }
    });

    json!({
        "status": "ok",
        "backend": backend_name,
        "rss_kb": read_self_rss_kb(),
        "workloads": workloads,
        "pcm_primitive": pcm_primitive,
    })
}

fn run_reliability_checks() -> Value {
    let mut checks = Vec::new();

    let virtual_names = [
        "nv_broadcast_mic",
        "nv_broadcast_mic_bus",
        "nv_broadcast_mic_bus.monitor",
        "nv_broadcast_speakers",
        "NV_BROADCAST_SPEAKERS.monitor",
        "",
    ];
    let all_virtual_rejected = virtual_names.iter().all(|name| {
        matches!(
            PhysicalDevice::try_new(*name),
            Err(RoutingError::VirtualNodeRejected(_) | RoutingError::EmptyName)
        )
    });
    let physical_accepted = PhysicalDevice::try_new("alsa_input.pci-0000_00_1f.3").is_ok();
    checks.push(json!({
        "name": "feedback_loop_rejection",
        "passed": all_virtual_rejected && physical_accepted,
        "detail": "PhysicalDevice newtype rejects all Broadcast virtual nodes and empty names"
    }));

    let rec_args = build_isolated_pw_cat_args(
        PwCatMode::Record,
        "nv_broadcast_mic_capture",
        SAMPLE_RATE,
        1,
        DEFAULT_LATENCY_MS,
    );
    let play_args = build_isolated_pw_cat_args(
        PwCatMode::Playback,
        "nv_broadcast_spk_playback",
        SAMPLE_RATE,
        2,
        DEFAULT_LATENCY_MS,
    );
    let has_isolation = [rec_args, play_args].iter().all(|args| {
        args.iter().any(|a| {
            a.contains("node.autoconnect = false") && a.contains("node.dont-reconnect = true")
        })
    });
    checks.push(json!({
        "name": "isolated_stream_properties",
        "passed": has_isolation,
        "detail": "pw-cat args set node.autoconnect=false and node.dont-reconnect=true"
    }));

    let links_ok =
        parse_pw_links("alsa_input.usb:capture_FL\n  |-> nv_broadcast_mic_capture:input_FL\n");
    let links_dropped = parse_pw_links("alsa_input.usb:capture_FL\n");
    let drop_detected = is_pw_link_active("alsa_input.usb", "nv_broadcast_mic_capture", &links_ok)
        && !is_pw_link_active("alsa_input.usb", "nv_broadcast_mic_capture", &links_dropped);
    checks.push(json!({
        "name": "dropped_link_detection",
        "passed": drop_detected,
        "detail": "parse_pw_links detects missing active edge"
    }));

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp_path = env::temp_dir().join(format!("nvb_corrupt_cfg_{nonce}.json"));
    let corrupt_ok = if fs::write(&tmp_path, "{broken json").is_ok() {
        let cfg = BroadcastConfig::load_from_path(&tmp_path);
        let _ = fs::remove_file(&tmp_path);
        cfg.version == 2 && cfg.audio_backend == "auto"
    } else {
        false
    };
    checks.push(json!({
        "name": "corrupt_config_recovery",
        "passed": corrupt_ok,
        "detail": "BroadcastConfig::load_from_path recovers cleanly to sanitized defaults"
    }));

    let s1 = CameraState::Off.enable_on_demand();
    let s2 = s1.on_consumers_observed(1, false, true);
    let s3 = s2.on_consumers_observed(0, true, true);
    let cam_sm_ok = s1.is_standby()
        && s2.is_on_demand_active()
        && s2.is_capture_running()
        && s3.is_standby()
        && !s3.is_capture_running();
    checks.push(json!({
        "name": "camera_standby_state_machine",
        "passed": cam_sm_ok,
        "detail": "Standby -> OnDemandActive -> Standby releases physical webcam"
    }));

    let passed = checks
        .iter()
        .filter(|c| c["passed"].as_bool().unwrap_or(false))
        .count();
    json!({
        "status": "ok",
        "phase": "R2",
        "passed": passed,
        "total": checks.len(),
        "checks": checks,
    })
}

fn emit_json(val: &Value) {
    println!(
        "{}",
        serde_json::to_string_pretty(val).unwrap_or_else(|_| "{}".to_string())
    );
}

/// Repository root (parent of `rust/`), baked in at build time.
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

/// Bundled Electron binary for the UI (`ui/node_modules/.bin/electron`).
/// Never resolved through `bunx`, which would walk up to a foreign
/// `node_modules` or download an unpinned package.
fn electron_bin(ui: &Path) -> PathBuf {
    ui.join("node_modules").join(".bin").join("electron")
}

static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

extern "C" fn on_stop_signal(_: libc::c_int) {
    STOP.store(true, std::sync::atomic::Ordering::Relaxed);
}

fn install_stop_handlers() {
    let handler = on_stop_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
    // SAFETY: the handler only performs an atomic store, which is async-signal-safe.
    unsafe {
        libc::signal(libc::SIGINT, handler);
        libc::signal(libc::SIGTERM, handler);
    }
}

fn find_sibling_daemon() -> PathBuf {
    if let Ok(exe) = env::current_exe() {
        let sibling = exe.with_file_name("nvb-daemon");
        if sibling.is_file() {
            return sibling;
        }
    }
    PathBuf::from("nvb-daemon")
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let cfg_path = cli.config.unwrap_or_else(default_config_path);

    let Some(cmd) = cli.command else {
        println!("{APP_NAME} nvb-cli {APP_VERSION}");
        return ExitCode::SUCCESS;
    };

    match cmd {
        Commands::Doctor => {
            let report = run_doctor();
            if cli.json {
                emit_json(&report);
            } else {
                println!("{}", format_doctor_text(&report));
            }
            ExitCode::SUCCESS
        }
        Commands::Status => {
            let cfg = BroadcastConfig::load_from_path(&cfg_path);
            let mut payload = json!({
                "version": APP_VERSION,
                "engine": "rust",
                "config_path": cfg_path.to_string_lossy(),
                "config": cfg,
                "broadcast_state": cfg.get_broadcast_state(),
                "virtual_nodes": PipeWireVirtualManager::find_existing_virtual_nodes(),
            });
            if let Some(hint) = gpu_runtime_hint() {
                payload["gpu_runtime_hint"] = Value::String(hint.to_string());
            }
            emit_json(&payload);
            ExitCode::SUCCESS
        }
        Commands::Devices { all } => {
            let payload = build_devices_payload(all);
            emit_json(&serde_json::to_value(payload).unwrap_or_else(|_| json!({})));
            ExitCode::SUCCESS
        }
        Commands::Effects => {
            let catalog = serde_json::from_str::<Value>(CONFIG_ORACLE_JSON)
                .ok()
                .and_then(|v| v.get("effect_catalog").cloned())
                .unwrap_or_else(|| json!({}));
            let payload = json!({
                "effects": catalog,
                "incompatible_groups": INCOMPATIBLE_GROUPS,
            });
            emit_json(&payload);
            ExitCode::SUCCESS
        }
        Commands::TestMic {
            seconds,
            play,
            out_dir,
        } => {
            let cfg = BroadcastConfig::load_from_path(&cfg_path);
            let secs = if seconds.is_finite() {
                seconds.clamp(1.0, 10.0)
            } else {
                5.0
            };
            let dir = out_dir.unwrap_or_else(nvb_audio::mic_test::default_out_dir);
            match nvb_audio::record_mic_test(&cfg, secs, &dir) {
                Ok(res) => {
                    let mut v = serde_json::to_value(&res).unwrap_or_else(|_| json!({}));
                    if let Some(o) = v.as_object_mut() {
                        o.insert("ok".to_string(), Value::Bool(true));
                    }
                    emit_json(&v);
                    if play != "none" {
                        let eng = nvb_audio::AudioEngine::new(std::sync::Arc::new(
                            std::sync::RwLock::new(cfg.clone()),
                        ));
                        let wavs = [
                            ("raw", res.raw_wav_path.as_str()),
                            ("processed", res.processed_wav_path.as_str()),
                        ];
                        for (name, path) in wavs {
                            if play == name || play == "both" {
                                eng.play_wav(path, None);
                                if play == "both" && name == "raw" {
                                    std::thread::sleep(Duration::from_secs_f32(secs + 0.4));
                                }
                            }
                        }
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    emit_json(&json!({"ok": false, "error": e}));
                    ExitCode::FAILURE
                }
            }
        }
        Commands::DownloadModels {
            model,
            runtime,
            all: _,
        } => {
            let dir = nvb_core::models::models_dir();
            let mut res = nvb_core::model_download::ensure_all_models(&dir, &|_, _, _| {});
            if let Some(m) = &model {
                res.retain(|r| r.0 == m);
                if res.is_empty() {
                    let (ok, msg) = nvb_core::model_download::ensure_model(m, &dir, &|_, _| {});
                    res.push((Box::leak(m.clone().into_boxed_str()), ok, msg));
                }
            }
            if runtime {
                use nvb_core::model_download::install_runtime_wheel;
                let ort = nvb_core::models::ort_dir();
                for w in nvb_core::runtime_wheels::RUNTIME_WHEELS {
                    eprintln!("runtime: {} ({:.0} MiB)", w.key, w.size_mb);
                    let (ok, msg) = match install_runtime_wheel(w, w.url, &ort, &|_, _| {}) {
                        Ok(()) => (true, format!("Installed into {}", ort.display())),
                        Err(e) => (false, format!("Failed to install {}: {e}", w.key)),
                    };
                    res.push((w.key, ok, msg));
                }
            }
            let payload = json!({
                "ok": nvb_core::model_download::all_required_succeeded(&res),
                "results": res.iter().map(|(k, o, m)| (k.to_string(), json!({"ok": o, "message": m}))).collect::<serde_json::Map<_, _>>(),
                "models": nvb_core::models::get_models_status_in(&dir, false),
            });
            if cli.json {
                emit_json(&payload);
            } else {
                let lines: Vec<String> = res
                    .iter()
                    .map(|(k, o, m)| format!("  [{}] {k}: {m}", if *o { "OK" } else { "FAIL" }))
                    .collect();
                println!("{}", lines.join("\n"));
            }
            ExitCode::SUCCESS
        }
        Commands::InstallFilter { backend, dry_run } => {
            use nvb_core::pw_filter::{self, FilterBackend, WebrtcOptions};
            let cfg = BroadcastConfig::load_from_path(&cfg_path);
            let target = cfg.microphone.device.clone();
            let (backend, plugin) = match FilterBackend::parse(&backend) {
                Some(b) => (b, pw_filter::find_plugin_for(b)),
                None => pw_filter::detect_filter_backend(),
            };
            let conf = if backend == FilterBackend::WebrtcAec {
                pw_filter::render_webrtc_aec(
                    &target,
                    WebrtcOptions {
                        noise_suppression: cfg.microphone.effects.noise_removal.enabled,
                        echo_cancellation: cfg.microphone.effects.room_echo_removal.enabled,
                        high_pass: cfg.microphone.highpass_enabled,
                        auto_gain: cfg.microphone.auto_gain_enabled,
                    },
                )
            } else {
                pw_filter::render_filter_chain(backend, &target, plugin.as_deref())
            };
            let name = backend.as_str();
            if dry_run {
                if cli.json {
                    emit_json(&json!({"backend": name, "config": conf}));
                } else {
                    println!("{conf}");
                }
                return ExitCode::SUCCESS;
            }
            match pw_filter::install_filter_chain(&conf, &pw_filter::pipewire_user_conf_dir()) {
                Ok(path) => {
                    if cli.json {
                        emit_json(
                            &json!({"backend": name, "written_path": path.to_string_lossy()}),
                        );
                    } else {
                        println!(
                            "Wrote PipeWire {name} config to {}\nRestart PipeWire to activate: systemctl --user restart pipewire",
                            path.display()
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Mic {
            device,
            backend,
            noise_removal,
            noise_strength,
            echo_removal,
            echo_strength,
            studio_voice,
            mic_profile,
            highpass,
            highpass_hz,
            noise_gate,
            auto_gain,
        } => {
            let mut cfg = BroadcastConfig::load_from_path(&cfg_path);
            if let Some(v) = highpass {
                cfg.microphone.highpass_enabled = v;
            }
            if let Some(v) = highpass_hz {
                cfg.microphone.highpass_hz = v.clamp(20, 300);
            }
            if let Some(v) = noise_gate {
                cfg.microphone.noise_gate_enabled = v;
            }
            if let Some(v) = auto_gain {
                cfg.microphone.auto_gain_enabled = v;
            }
            if let Some(d) = device {
                cfg.microphone.device = d;
            }
            if let Some(b) = backend {
                cfg.audio_backend = b;
            }
            if noise_removal.is_some() || noise_strength.is_some() {
                let mut p = Map::new();
                if let Some(s) = noise_strength {
                    p.insert("strength".to_string(), json!(s));
                }
                let _ = cfg.set_effect("noise_removal", noise_removal, Some(&p), true);
            }
            if echo_removal.is_some() || echo_strength.is_some() {
                let mut p = Map::new();
                if let Some(s) = echo_strength {
                    p.insert("strength".to_string(), json!(s));
                }
                let _ = cfg.set_effect("room_echo_removal", echo_removal, Some(&p), true);
            }
            if studio_voice.is_some() || mic_profile.is_some() {
                let mut p = Map::new();
                if let Some(mp) = mic_profile {
                    p.insert("micProfile".to_string(), json!(mp));
                }
                let _ = cfg.set_effect("studio_voice", studio_voice, Some(&p), true);
            }
            let _ = cfg.save_to_path(&cfg_path);
            emit_json(&json!({"ok": true, "microphone": cfg.microphone}));
            ExitCode::SUCCESS
        }
        Commands::Speaker {
            device,
            noise_removal,
            noise_strength,
            echo_removal,
            echo_strength,
        } => {
            let mut cfg = BroadcastConfig::load_from_path(&cfg_path);
            if let Some(d) = device {
                cfg.speaker.device = d;
            }
            if noise_removal.is_some() || noise_strength.is_some() {
                let mut p = Map::new();
                if let Some(s) = noise_strength {
                    p.insert("strength".to_string(), json!(s));
                }
                let _ = cfg.set_effect("speaker_noise_removal", noise_removal, Some(&p), true);
            }
            if echo_removal.is_some() || echo_strength.is_some() {
                let mut p = Map::new();
                if let Some(s) = echo_strength {
                    p.insert("strength".to_string(), json!(s));
                }
                let _ = cfg.set_effect("speaker_echo_removal", echo_removal, Some(&p), true);
            }
            let _ = cfg.save_to_path(&cfg_path);
            emit_json(&json!({"ok": true, "speaker": cfg.speaker}));
            ExitCode::SUCCESS
        }
        Commands::Camera {
            device,
            output_device,
            on_demand,
            idle_timeout,
            blur,
            blur_strength,
            blur_mode,
            replace,
            replace_image,
            replace_preset,
            remove,
            width,
            height,
            fps,
            mirror,
            split,
            auto_frame,
            zoom,
            eye_contact,
            eye_contact_strength,
            look_away,
            denoise,
            key_light,
            warmth,
            vignette,
            vignette_strength,
            face_tracking,
        } => {
            let mut cfg = BroadcastConfig::load_from_path(&cfg_path);
            if let Some(v) = width {
                cfg.camera.width = v;
            }
            if let Some(v) = height {
                cfg.camera.height = v;
            }
            if let Some(v) = fps {
                cfg.camera.fps = v;
            }
            if let Some(v) = mirror {
                cfg.camera.mirror = v;
            }
            if let Some(v) = split {
                cfg.camera.split_preview = v;
            }
            if let Some(d) = device {
                cfg.camera.device = d;
            }
            if let Some(o) = output_device {
                cfg.camera.output_device = o;
            }
            if let Some(od) = on_demand {
                cfg.camera.on_demand = od;
            }
            if let Some(t) = idle_timeout {
                cfg.camera.idle_timeout_sec = clamp_float(t, 0.5, 60.0, 3.0);
            }
            if blur.is_some() || blur_strength.is_some() || blur_mode.is_some() {
                let mut p = Map::new();
                if let Some(s) = blur_strength {
                    p.insert("strength".to_string(), json!(s));
                }
                if let Some(m) = blur_mode {
                    p.insert("mode".to_string(), json!(m));
                }
                let _ = cfg.set_effect("background_blur", blur, Some(&p), true);
            }
            if replace.is_some() || replace_image.is_some() || replace_preset.is_some() {
                let mut p = Map::new();
                if let Some(i) = replace_image {
                    p.insert("imagePath".to_string(), json!(i));
                }
                if let Some(pr) = replace_preset {
                    p.insert("preset".to_string(), json!(pr));
                }
                let _ = cfg.set_effect("background_replace", replace, Some(&p), true);
            }
            if let Some(r) = remove {
                let _ = cfg.set_effect("background_remove", Some(r), None, true);
            }
            if auto_frame.is_some() || zoom.is_some() {
                let mut p = Map::new();
                if let Some(z) = zoom {
                    p.insert("zoom".to_string(), json!(z));
                }
                let _ = cfg.set_effect("auto_frame", auto_frame, Some(&p), true);
            }
            if eye_contact.is_some() || eye_contact_strength.is_some() || look_away.is_some() {
                let mut p = Map::new();
                if let Some(s) = eye_contact_strength {
                    p.insert("strength".to_string(), json!(s));
                }
                if let Some(l) = look_away {
                    p.insert("lookAway".to_string(), json!(l));
                }
                let _ = cfg.set_effect("eye_contact", eye_contact, Some(&p), true);
            }
            if let Some(d) = denoise {
                let _ = cfg.set_effect("video_noise_removal", Some(d), None, true);
            }
            if key_light.is_some() || warmth.is_some() {
                let mut p = Map::new();
                if let Some(w) = warmth {
                    p.insert("warmth".to_string(), json!(w));
                }
                let _ = cfg.set_effect("virtual_key_light", key_light, Some(&p), true);
            }
            if vignette.is_some() || vignette_strength.is_some() || face_tracking.is_some() {
                let mut p = Map::new();
                if let Some(s) = vignette_strength {
                    p.insert("strength".to_string(), json!(s));
                }
                if let Some(f) = face_tracking {
                    p.insert("faceTracking".to_string(), json!(f));
                }
                let _ = cfg.set_effect("vignette", vignette, Some(&p), true);
            }
            let _ = cfg.save_to_path(&cfg_path);
            emit_json(&json!({"ok": true, "camera": cfg.camera}));
            ExitCode::SUCCESS
        }
        Commands::V4l2 { device, set } => {
            let mut cfg = BroadcastConfig::load_from_path(&cfg_path);
            let mut changes = Vec::new();
            for pair in set.chunks(2) {
                let (name, raw) = (&pair[0], pair.get(1).map_or("", String::as_str));
                let Ok(val) = raw.parse::<i64>() else {
                    eprintln!("invalid integer value: {raw}");
                    return ExitCode::from(2);
                };
                match nvb_video::v4l2_controls::set_control(&device, name, val) {
                    Ok(_) => {
                        cfg.camera.v4l2_controls.insert(name.clone(), json!(val));
                        changes.push(
                            json!({"control": name, "value": val, "ok": true, "message": "ok"}),
                        );
                    }
                    Err(e) => changes
                        .push(json!({"control": name, "value": val, "ok": false, "message": e})),
                }
            }
            if !set.is_empty() {
                let _ = cfg.save_to_path(&cfg_path);
            }
            let ctrls = nvb_video::v4l2_controls::list_controls(&device).unwrap_or_default();
            if cli.json {
                emit_json(&json!({"device": device, "changes": changes, "controls": ctrls}));
            } else {
                println!("V4L2 Hardware Controls for {device}:");
                for c in &ctrls {
                    println!(
                        "  {:28} = {:5}  (min={}, max={}, default={})",
                        c.name, c.value, c.minimum, c.maximum, c.default
                    );
                }
            }
            ExitCode::SUCCESS
        }
        Commands::Stop => {
            let mut pw = PipeWireVirtualManager::default();
            pw.cleanup_all();
            let v = json!({"stopped": true, "virtual_nodes": PipeWireVirtualManager::find_existing_virtual_nodes()});
            if cli.json {
                emit_json(&v);
            } else {
                println!("Stopped virtual audio devices.");
            }
            ExitCode::SUCCESS
        }
        Commands::Start {
            mic,
            speaker,
            camera,
            all,
            duration,
        } => {
            if let Some(hint) = gpu_runtime_hint() {
                eprintln!("nv-broadcast: GPU segmentation unavailable (no CUDA ONNX Runtime installed). {hint}");
            }
            let want_mic = all || mic || (!speaker && !camera);
            let want_spk = all || speaker;
            let want_cam = all || camera;
            let cfg = std::sync::Arc::new(std::sync::RwLock::new(BroadcastConfig::load_from_path(
                &cfg_path,
            )));
            let audio = nvb_audio::AudioEngine::new(cfg);
            let mut lines = Vec::new();
            if want_mic {
                let (ok, m) = audio.start_microphone();
                lines.push(if ok {
                    format!("mic: {m}")
                } else {
                    format!("mic FAILED: {m}")
                });
            }
            if want_spk {
                let (ok, m) = audio.start_speakers();
                lines.push(if ok {
                    format!("speaker: {m}")
                } else {
                    format!("speaker FAILED: {m}")
                });
            }
            let mut camera_started = false;
            if want_cam {
                // The camera pipeline lives in the daemon, so ask the running one.
                let (ok, m) = daemon_camera(&daemon_state_file(), "start");
                camera_started = ok;
                lines.push(if ok {
                    format!("camera: {m}")
                } else {
                    format!("camera FAILED: {m}")
                });
            }
            println!("{}", lines.join("\n"));
            install_stop_handlers();
            let stop = &STOP;
            let t_end =
                (duration > 0.0).then(|| Instant::now() + Duration::from_secs_f64(duration));
            while !stop.load(std::sync::atomic::Ordering::Relaxed)
                && t_end.is_none_or(|t| Instant::now() < t)
            {
                std::thread::sleep(Duration::from_millis(200));
            }
            audio.stop_all();
            if camera_started {
                daemon_camera(&daemon_state_file(), "stop");
            }
            ExitCode::SUCCESS
        }
        Commands::InstallDeps { .. } => {
            let script = repo_root().join("install-deps.sh");
            let fedora = "sudo dnf install akmod-v4l2loopback v4l2loopback v4l-utils ladspa-noise-suppression-for-voice";
            let load = "sudo modprobe v4l2loopback devices=1 video_nr=10 card_label=\"NVIDIA Broadcast Camera\" exclusive_caps=1";
            let ort = format!("bash {} --models", script.display());
            if cli.json {
                emit_json(&json!({
                    "script": script.to_string_lossy(),
                    "fedora_packages": fedora,
                    "load_virtual_camera": load,
                    "onnxruntime": ort,
                }));
            } else {
                println!(
                    "Optional Linux Dependencies for Virtual Webcam:\n  1. Virtual camera + RNNoise LADSPA:\n     {fedora}\n  2. Load virtual camera device:\n     {load}\n  3. ONNX Runtime for GPU effects:\n     {ort}"
                );
            }
            ExitCode::SUCCESS
        }
        Commands::Gui { tab, gtk } => {
            if gtk {
                eprintln!(
                    "nv-broadcast gui: --gtk is deprecated and ignored; launching the Electron UI."
                );
            }
            let ui = repo_root().join("ui");
            if !ui.join("main.js").is_file() {
                eprintln!("ui/main.js not found at {}", ui.display());
                return ExitCode::FAILURE;
            }
            let electron = electron_bin(&ui);
            if !electron.is_file() {
                eprintln!(
                    "Electron not installed at {}.\nrun: cd ui && bun install",
                    electron.display()
                );
                return ExitCode::FAILURE;
            }
            let mut c = Command::new(&electron);
            c.arg(&ui)
                .arg(format!("--tab={tab}"))
                .env("NVB_INITIAL_TAB", &tab)
                .current_dir(&ui);
            {
                let p = &cfg_path;
                c.env("NVB_CONFIG_PATH", p);
            }
            match c.status() {
                Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
                Err(e) => {
                    eprintln!(
                        "failed to launch bundled Electron {}: {e}",
                        electron.display()
                    );
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Serve {
            host,
            port,
            token,
            autostart,
            daemon_file,
        } => {
            let daemon = find_sibling_daemon();
            let mut c = Command::new(daemon);
            c.args([
                "--host",
                &host,
                "--port",
                &port.to_string(),
                "--config",
                &cfg_path.to_string_lossy(),
            ]);
            if let Some(tok) = token {
                c.args(["--token", &tok]);
            }
            if autostart {
                c.arg("--autostart");
            }
            if daemon_file {
                c.arg("--daemon-file");
            }
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                let err = c.exec();
                eprintln!("failed to exec nvb-daemon: {err}");
                ExitCode::FAILURE
            }
            #[cfg(not(unix))]
            match c.status() {
                Ok(st) if st.success() => ExitCode::SUCCESS,
                Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
                Err(e) => {
                    eprintln!("failed to launch nvb-daemon: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::ProcessFile {
            input,
            output,
            no_audio,
            no_video,
        } => {
            let cfg = BroadcastConfig::load_from_path(&cfg_path);
            let fp = FileProcessor::new();
            let state = fp.process_sync(cfg, &input, output.as_deref(), !no_audio, !no_video);
            if cli.json {
                emit_json(&serde_json::to_value(&state).unwrap_or_else(|_| json!({})));
            } else {
                println!(
                    "[{}] {} -> {}",
                    state.status, state.message, state.output_path
                );
            }
            if state.status == "completed" {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Commands::Bench { sub } => {
            let res = match sub {
                BenchCmd::Capabilities => Ok(capabilities_payload()),
                BenchCmd::ConfigBench { iterations } => Ok(run_config_bench(iterations.max(1))),
                BenchCmd::PcmBench { frames } => Ok(run_pcm_bench(frames.max(1))),
                BenchCmd::AudioFile {
                    in_path,
                    out_path,
                    config,
                    backend,
                } => run_audio_file_bench(&in_path, &out_path, &config, &backend),
                BenchCmd::AudioLoop { frames, backend } => {
                    Ok(run_audio_loop_bench(frames.max(1), &backend))
                }
                BenchCmd::Reliability => Ok(run_reliability_checks()),
            };
            match res {
                Ok(val) => {
                    emit_json(&val);
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    const CLI_ORACLE: &str = include_str!("../../../fixtures/cli_flags_oracle.json");

    #[test]
    fn electron_bin_resolves_bundled_binary() {
        assert_eq!(
            electron_bin(Path::new("/repo/ui")),
            Path::new("/repo/ui/node_modules/.bin/electron")
        );
    }

    /// Every subcommand/flag of the Python CLI (extracted from argparse) parses.
    #[test]
    fn every_python_flag_parses() {
        let oracle: Value = serde_json::from_str(CLI_ORACLE).unwrap();
        let mut n = 0;
        for (cmd, flags) in oracle.as_object().unwrap() {
            let mut sub = vec!["nv-broadcast".to_string(), cmd.clone()];
            if cmd == "process-file" {
                sub.push("in.wav".into());
            }
            Cli::try_parse_from(&sub).unwrap_or_else(|e| panic!("{cmd}: {e}"));
            for f in flags.as_array().unwrap() {
                let Some(flag) = f["flag"].as_str() else {
                    continue;
                };
                let vals: Vec<String> = match f["takes"].as_u64().unwrap() {
                    0 => vec![],
                    2 => vec!["brightness".into(), "5".into()],
                    _ => {
                        let v = if let Some(c) = f["choices"].as_array() {
                            c[0].as_str().unwrap().to_string()
                        } else {
                            match f["type"].as_str() {
                                Some("int" | "float") => "1".into(),
                                Some("_parse_bool") => "on".into(),
                                _ => "x".into(),
                            }
                        };
                        vec![v]
                    }
                };
                let mut argv = sub.to_vec();
                argv.push(flag.to_string());
                argv.extend(vals);
                Cli::try_parse_from(&argv).unwrap_or_else(|e| panic!("{argv:?}: {e}"));
                n += 1;
            }
        }
        assert!(n >= 60, "only {n} flags exercised");
    }

    #[test]
    fn python_bool_spellings() {
        for t in ["1", "true", "on", "yes", "enable", "ENABLED"] {
            assert_eq!(parse_bool(t), Ok(true));
        }
        for f in ["0", "false", "off", "no", "disable", "disabled"] {
            assert_eq!(parse_bool(f), Ok(false));
        }
        assert!(parse_bool("maybe").is_err());
    }

    use super::*;

    #[test]
    fn bench_capabilities_reports_r4_contract() {
        let val = capabilities_payload();
        assert_eq!(val["target"], "rust");
        assert_eq!(val["phase"], "R4");
        assert_eq!(val["capabilities"]["config_bench"], true);
        assert_eq!(val["capabilities"]["pcm_bench"], true);
        assert_eq!(val["capabilities"]["reliability_core"], true);
        assert_eq!(val["capabilities"]["audio_dsp"], true);
        assert_eq!(val["capabilities"]["daemon_http"], true);
        assert_eq!(val["capabilities"]["cli_full"], true);
        assert_eq!(val["capabilities"]["video_pipeline"], true);
        assert_eq!(val["capabilities"]["file_processor"], true);
    }

    #[test]
    fn bench_config_pcm_audio_loop_and_reliability_succeed() {
        let cfg = run_config_bench(25);
        assert_eq!(cfg["status"], "ok");
        assert_eq!(cfg["iterations"], 25);
        assert_eq!(cfg["last_conflicts_disabled"], 2);

        let pcm = run_pcm_bench(20);
        assert_eq!(pcm["status"], "ok");
        assert_eq!(pcm["frames"], 20);

        let aloop = run_audio_loop_bench(30, "nnnoiseless");
        assert_eq!(aloop["status"], "ok");
        assert_eq!(aloop["backend"], "nnnoiseless");
        assert_eq!(aloop["workloads"]["noise_removal"]["frames"], 30);

        let rel = run_reliability_checks();
        assert_eq!(rel["status"], "ok");
        assert_eq!(rel["passed"], rel["total"]);
    }
}
