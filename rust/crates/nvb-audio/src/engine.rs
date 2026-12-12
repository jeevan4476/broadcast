//! PipeWire-Pulse virtual device manager and real-time Rust audio bridge engine.
//!
//! Architecture:
//! - Uses a browser-compatible stereo 48 kHz `module-null-sink` (`nv_broadcast_mic_bus`)
//!   paired with `module-remap-source` (`nv_broadcast_mic`, `front-left,front-right`),
//!   avoiding mono `Audio/Source/Virtual` resampling quirks in Chromium/Discord.
//! - Captures 20 ms float32le blocks (960 samples = 2x 10 ms neural hops) directly from
//!   the verified physical source (`parec --device=<phys>`) so there is no lossy s16
//!   quantization and no `node.group` scheduling lockstep.
//! - Decouples playback into a dedicated output worker thread with a bounded 200 ms
//!   freshness queue feeding `pacat --latency-msec=40 --process-time-msec=10`, so a
//!   stalled consumer never blocks capture or builds unbounded FIFO latency.
//! - Typed `PhysicalDevice` / `VirtualDevice` invariants from `nvb-core` guarantee zero
//!   virtual-to-virtual feedback loops, while a hot-plug watchdog transparently switches
//!   between built-in `Mic1` and 3.5 mm `Headset` / `Mic2` when headphones are plugged.

use std::collections::VecDeque;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use nvb_core::config::BroadcastConfig;
use nvb_core::devices::{command_exists, list_audio_devices, run_cmd, AudioDevice};
use serde_json::{json, Value};

use crate::{
    build_pulse_playback_args, build_pulse_record_args, compute_rms_db, compute_waveform_peaks,
    generate_sample_clip, is_virtual_broadcast_node, parse_pw_links, select_port_pairs,
    write_wav_mono16, AudioBackend, AudioMeterReading, AudioProcessConfig, AudioProcessor,
    PhysicalDevice, RNNOISE_FRAME_SAMPLES, SAMPLE_RATE, VIRTUAL_MIC_SINK_NAME,
    VIRTUAL_MIC_SOURCE_NAME, VIRTUAL_SPEAKER_SINK_NAME,
};

const MIC_CAPTURE_NODE: &str = "nvb_mic_cap";
const MIC_PLAYBACK_NODE: &str = "nvb_mic_feed";
const MIC_AEC_SOURCE_NODE: &str = "nvb_aec_source";
const SPK_CAPTURE_NODE: &str = "nvb_spk_cap";
const SPK_PLAYBACK_NODE: &str = "nvb_spk_out";

/// 20 ms capture blocks (960 samples = 2 x 480-sample neural hops at 48 kHz).
const CAPTURE_BLOCK_SAMPLES: usize = RNNOISE_FRAME_SAMPLES * 2;
const CAPTURE_LATENCY_MS: u32 = 20;
const PLAYBACK_LATENCY_MS: u32 = 40;
const OUTPUT_QUEUE_MAX_CHUNKS: usize = 16;
const OUTPUT_QUEUE_MAX_AGE: Duration = Duration::from_millis(200);

#[derive(Debug, Default)]
pub struct PipeWireVirtualManager {
    mic_sink_mod: Option<String>,
    mic_src_mod: Option<String>,
    spk_sink_mod: Option<String>,
}

impl PipeWireVirtualManager {
    pub fn find_existing_virtual_nodes() -> Value {
        let (_, src_out, _) = run_cmd("pactl", &["list", "short", "sources"]);
        let (_, sink_out, _) = run_cmd("pactl", &["list", "short", "sinks"]);
        let has_exact = |table: &str, target: &str| {
            table
                .lines()
                .filter_map(|line| line.split_whitespace().nth(1))
                .any(|name| name == target)
        };
        json!({
            "virtual_mic_source": has_exact(&src_out, VIRTUAL_MIC_SOURCE_NAME),
            "virtual_mic_sink": has_exact(&sink_out, VIRTUAL_MIC_SINK_NAME),
            "virtual_speaker_sink": has_exact(&sink_out, VIRTUAL_SPEAKER_SINK_NAME),
        })
    }

    fn unload_modules_matching(needles: &[&str]) {
        let (_, mods, _) = run_cmd("pactl", &["list", "short", "modules"]);
        // Unload remap-sources before null-sinks to avoid dependent module errors.
        let mut ids: Vec<(bool, String)> = Vec::new();
        for line in mods.lines() {
            if needles.iter().any(|n| line.contains(n)) {
                if let Some(id) = line.split_whitespace().next() {
                    let is_remap = line.contains("module-remap-source");
                    ids.push((is_remap, id.to_string()));
                }
            }
        }
        ids.sort_by_key(|(is_remap, _)| !*is_remap);
        for (_, id) in ids {
            let _ = run_cmd("pactl", &["unload-module", &id]);
        }
    }

    pub fn ensure_virtual_mic(&mut self) -> Result<(), String> {
        let nodes = Self::find_existing_virtual_nodes();
        let has_sink = nodes["virtual_mic_sink"].as_bool().unwrap_or(false);
        let has_src = nodes["virtual_mic_source"].as_bool().unwrap_or(false);
        if has_sink && has_src {
            return Ok(());
        }

        // Tear down any partial or legacy single-module virtual mic before creating
        // the clean stereo sink + remap-source pair.
        if has_sink || has_src {
            Self::unload_modules_matching(&[VIRTUAL_MIC_SOURCE_NAME, VIRTUAL_MIC_SINK_NAME]);
            self.mic_src_mod = None;
            self.mic_sink_mod = None;
            thread::sleep(Duration::from_millis(80));
        }

        let (ok, sink_id, err) = run_cmd(
            "pactl",
            &[
                "load-module",
                "module-null-sink",
                &format!("sink_name={VIRTUAL_MIC_SINK_NAME}"),
                "sink_properties='device.description=\"NVIDIA Broadcast (Mic Bus)\"'",
                "rate=48000",
                "channels=2",
                "channel_map=front-left,front-right",
            ],
        );
        if !ok {
            return Err(format!("Failed to create virtual mic sink: {err}"));
        }
        self.mic_sink_mod = Some(sink_id.clone());

        let (ok, src_id, err) = run_cmd(
            "pactl",
            &[
                "load-module",
                "module-remap-source",
                &format!("master={VIRTUAL_MIC_SINK_NAME}.monitor"),
                &format!("source_name={VIRTUAL_MIC_SOURCE_NAME}"),
                "source_properties='device.description=\"NVIDIA Broadcast (Microphone)\"'",
                "channels=2",
                "master_channel_map=front-left,front-right",
                "channel_map=front-left,front-right",
            ],
        );
        if !ok {
            let _ = run_cmd("pactl", &["unload-module", sink_id.trim()]);
            self.mic_sink_mod = None;
            return Err(format!("Failed to create virtual mic remap source: {err}"));
        }
        self.mic_src_mod = Some(src_id);
        thread::sleep(Duration::from_millis(80));
        // Reset stereo channel volumes to 100% / unmuted so WirePlumber cannot carry over
        // a stale 1-channel mono volume as [100%, 0%] balance=-1.00 on the stereo source.
        let _ = run_cmd("pactl", &["set-sink-mute", VIRTUAL_MIC_SINK_NAME, "0"]);
        let _ = run_cmd("pactl", &["set-sink-volume", VIRTUAL_MIC_SINK_NAME, "100%"]);
        let _ = run_cmd("pactl", &["set-source-mute", VIRTUAL_MIC_SOURCE_NAME, "0"]);
        let _ = run_cmd(
            "pactl",
            &["set-source-volume", VIRTUAL_MIC_SOURCE_NAME, "100%"],
        );
        Ok(())
    }

    pub fn ensure_virtual_speakers(&mut self) -> Result<(), String> {
        let nodes = Self::find_existing_virtual_nodes();
        if !nodes["virtual_speaker_sink"].as_bool().unwrap_or(false) {
            let (ok, out, err) = run_cmd(
                "pactl",
                &[
                    "load-module",
                    "module-null-sink",
                    &format!("sink_name={VIRTUAL_SPEAKER_SINK_NAME}"),
                    "sink_properties='device.description=\"NVIDIA Broadcast (Speakers)\"'",
                    "rate=48000",
                    "channels=2",
                    "channel_map=front-left,front-right",
                ],
            );
            if !ok {
                return Err(format!("Failed to create virtual speaker sink: {err}"));
            }
            self.spk_sink_mod = Some(out);
            thread::sleep(Duration::from_millis(80));
        }
        Ok(())
    }

    pub fn unlink_nodes(src_node: &str, dst_node: &str) {
        let (_, raw_links, _) = run_cmd("pw-link", &["-l"]);
        let src_prefix = format!("{src_node}:");
        let dst_prefix = format!("{dst_node}:");
        for (s, d) in parse_pw_links(&raw_links) {
            if s.starts_with(&src_prefix) && d.starts_with(&dst_prefix) {
                let _ = run_cmd("pw-link", &["-d", &s, &d]);
            }
        }
    }

    pub fn link_nodes(src_node: &str, dst_node: &str) -> Result<(), String> {
        if src_node.is_empty() || dst_node.is_empty() {
            return Err("Empty PipeWire node name".to_string());
        }
        if src_node == dst_node {
            return Err(format!("Refusing self-loop link on {src_node}"));
        }
        if is_virtual_broadcast_node(src_node) && is_virtual_broadcast_node(dst_node) {
            return Err(format!(
                "Refusing virtual-to-virtual feedback loop: {src_node} -> {dst_node}"
            ));
        }

        let (_, out_raw, _) = run_cmd("pw-link", &["-o"]);
        let (_, in_raw, _) = run_cmd("pw-link", &["-i"]);
        let out_ports: Vec<String> = out_raw.lines().map(|l| l.trim().to_string()).collect();
        let in_ports: Vec<String> = in_raw.lines().map(|l| l.trim().to_string()).collect();
        let pairs = select_port_pairs(src_node, dst_node, &out_ports, &in_ports, "", "");
        if pairs.is_empty() {
            return Err(format!(
                "No matching PipeWire ports for {src_node} -> {dst_node}"
            ));
        }
        for (sp, dp) in pairs {
            let _ = run_cmd("pw-link", &[&sp, &dp]);
        }
        Ok(())
    }

    pub fn set_virtual_mic_as_default(enable: bool) -> (bool, String) {
        if enable {
            let (ok, _, err) = run_cmd("pactl", &["set-default-source", VIRTUAL_MIC_SOURCE_NAME]);
            if ok {
                (
                    true,
                    "Set NVIDIA Broadcast (Microphone) as default".to_string(),
                )
            } else {
                (false, format!("Failed setting default mic: {err}"))
            }
        } else {
            let (mics, _, _, _) = list_audio_devices(false, false);
            if let Some(phys) = pick_preferred_physical_device(&mics) {
                let (ok, _, err) = run_cmd("pactl", &["set-default-source", &phys.name]);
                if ok {
                    (
                        true,
                        format!("Restored default microphone to {}", phys.description),
                    )
                } else {
                    (false, format!("Failed restoring default mic: {err}"))
                }
            } else {
                (false, "No physical microphone found".to_string())
            }
        }
    }

    pub fn set_virtual_speakers_as_default(enable: bool) -> (bool, String) {
        if enable {
            let (ok, _, err) = run_cmd("pactl", &["set-default-sink", VIRTUAL_SPEAKER_SINK_NAME]);
            if ok {
                (
                    true,
                    "Set NVIDIA Broadcast (Speakers) as default".to_string(),
                )
            } else {
                (false, format!("Failed setting default speaker: {err}"))
            }
        } else {
            let (_, spks, _, _) = list_audio_devices(false, false);
            if let Some(phys) = pick_preferred_physical_device(&spks) {
                let (ok, _, err) = run_cmd("pactl", &["set-default-sink", &phys.name]);
                if ok {
                    (
                        true,
                        format!("Restored default speaker to {}", phys.description),
                    )
                } else {
                    (false, format!("Failed restoring default speaker: {err}"))
                }
            } else {
                (false, "No physical speaker found".to_string())
            }
        }
    }

    /// Restore physical defaults (if virtual Broadcast nodes were active defaults)
    /// and unload all virtual PipeWire modules created by Broadcast.
    pub fn cleanup_all(&mut self) {
        let (_, def_src, _) = run_cmd("pactl", &["get-default-source"]);
        if def_src.trim() == VIRTUAL_MIC_SOURCE_NAME {
            let _ = Self::set_virtual_mic_as_default(false);
        }
        let (_, def_sink, _) = run_cmd("pactl", &["get-default-sink"]);
        if def_sink.trim() == VIRTUAL_SPEAKER_SINK_NAME {
            let _ = Self::set_virtual_speakers_as_default(false);
        }

        for id in [
            self.mic_src_mod.take(),
            self.mic_sink_mod.take(),
            self.spk_sink_mod.take(),
        ]
        .into_iter()
        .flatten()
        {
            if !id.trim().is_empty() {
                let _ = run_cmd("pactl", &["unload-module", id.trim()]);
            }
        }

        Self::unload_modules_matching(&[
            VIRTUAL_MIC_SOURCE_NAME,
            VIRTUAL_MIC_SINK_NAME,
            VIRTUAL_SPEAKER_SINK_NAME,
        ]);
    }
}

fn sleep_interruptible(running: &AtomicBool, total: Duration) -> bool {
    let step = Duration::from_millis(50);
    let mut elapsed = Duration::ZERO;
    while elapsed < total {
        if !running.load(Ordering::Relaxed) {
            return false;
        }
        let chunk = (total - elapsed).min(step);
        thread::sleep(chunk);
        elapsed += chunk;
    }
    running.load(Ordering::Relaxed)
}

fn terminate_pids(pids: &[u32]) {
    for &pid in pids {
        if pid == 0 {
            continue;
        }
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

fn has_pipewire_webrtc_aec() -> bool {
    if !command_exists("pipewire") {
        return false;
    }
    let dirs = [
        "/usr/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib",
    ];
    dirs.iter().any(|dir| {
        Path::new(dir)
            .join("pipewire-0.3/libpipewire-module-echo-cancel.so")
            .is_file()
            && Path::new(dir)
                .join("spa-0.2/aec/libspa-aec-webrtc.so")
                .is_file()
    })
}

fn pipewire_source_exists(name: &str) -> bool {
    let (_, src_out, _) = run_cmd("pactl", &["list", "short", "sources"]);
    src_out
        .lines()
        .filter_map(|line| line.split_whitespace().nth(1))
        .any(|s| s == name)
}

/// Spawn a lightweight PipeWire WebRTC AEC3 (`monitor.mode = true`) sidecar process.
///
/// Mirrors the industry-standard VoIP pipeline (Discord/Zoom/WebRTC/NVIDIA Broadcast):
/// runs High-Pass + reference-based WebRTC AEC3 on the raw microphone using a read-only
/// monitor tap of the active speaker/headphone sink BEFORE DeepFilterNet3 denoises the
/// audio, while leaving playback routing untouched (`monitor.mode = true`).
fn spawn_webrtc_aec_sidecar(mic_device: &str, spk_device: &str) -> Option<Child> {
    if mic_device.is_empty() || spk_device.is_empty() || !has_pipewire_webrtc_aec() {
        return None;
    }
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let conf = format!(
        r#"context.properties = {{
    log.level = 0
}}
context.spa-libs = {{
    audio.convert.* = audioconvert/libspa-audioconvert
    support.*       = support/libspa-support
}}
context.modules = [
    {{ name = libpipewire-module-rt
      args = {{ nice.level = -11 }}
      flags = [ ifexists nofail ]
    }}
    {{ name = libpipewire-module-protocol-native }}
    {{ name = libpipewire-module-client-node }}
    {{ name = libpipewire-module-adapter }}
    {{ name = libpipewire-module-echo-cancel
      args = {{
        library.name = aec/libspa-aec-webrtc
        monitor.mode = true
        node.latency = 480/48000
        audio.rate = 48000
        audio.channels = 1
        audio.position = [ MONO ]
        aec.args = {{
            webrtc.high_pass_filter = true
            webrtc.noise_suppression = false
            webrtc.gain_control = false
            webrtc.mobile_mode = false
        }}
        capture.props = {{
            node.name = "nvb_aec_capture"
            node.description = "NVIDIA Broadcast AEC Mic"
            node.dont-reconnect = true
            target.object = "{mic}"
        }}
        source.props = {{
            node.name = "{aec_src}"
            node.description = "NVIDIA Broadcast AEC Source"
        }}
        sink.props = {{
            node.name = "nvb_aec_monitor"
            node.description = "NVIDIA Broadcast AEC Reference"
            node.dont-reconnect = true
            stream.capture.sink = true
            target.object = "{spk}"
        }}
      }}
    }}
]
"#,
        mic = esc(mic_device),
        spk = esc(spk_device),
        aec_src = MIC_AEC_SOURCE_NODE,
    );

    let conf_path =
        std::env::temp_dir().join(format!("nvb-webrtc-aec-{}.conf", std::process::id()));
    if fs::write(&conf_path, conf).is_err() {
        return None;
    }
    let mut child = Command::new("pipewire")
        .args(["-c", conf_path.to_string_lossy().as_ref()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    // Wait up to 1.2s for PipeWire to register `nvb_aec_source`
    for _ in 0..12 {
        if let Ok(Some(_)) = child.try_wait() {
            return None;
        }
        if pipewire_source_exists(MIC_AEC_SOURCE_NODE) {
            return Some(child);
        }
        thread::sleep(Duration::from_millis(100));
    }
    let _ = child.kill();
    let _ = child.wait();
    None
}

fn spawn_pulse_record(device: &str, stream_name: &str, channels: u32) -> Result<Child, String> {
    let args = build_pulse_record_args(
        device,
        stream_name,
        SAMPLE_RATE,
        channels,
        CAPTURE_LATENCY_MS,
    );
    Command::new(&args[0])
        .args(&args[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Failed to spawn parec ({stream_name} -> {device}): {e}"))
}

fn spawn_pulse_playback(device: &str, stream_name: &str, channels: u32) -> Result<Child, String> {
    let args = build_pulse_playback_args(
        device,
        stream_name,
        SAMPLE_RATE,
        channels,
        PLAYBACK_LATENCY_MS,
    );
    Command::new(&args[0])
        .args(&args[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Failed to spawn pacat ({stream_name} -> {device}): {e}"))
}

/// Bounded freshness queue decoupling audio capture/DSP from playback pipe writes.
///
/// If the downstream sink momentarily stalls, the oldest stale blocks are dropped
/// rather than blocking capture or accumulating multi-second audio latency.
struct OutputQueue {
    state: Mutex<OutputQueueState>,
    cv: Condvar,
}

struct OutputQueueState {
    items: VecDeque<(Instant, Vec<u8>)>,
    closed: bool,
}

impl OutputQueue {
    fn new() -> Self {
        Self {
            state: Mutex::new(OutputQueueState {
                items: VecDeque::with_capacity(OUTPUT_QUEUE_MAX_CHUNKS),
                closed: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn push(&self, payload: Vec<u8>) {
        if let Ok(mut st) = self.state.lock() {
            if st.closed {
                return;
            }
            while st.items.len() >= OUTPUT_QUEUE_MAX_CHUNKS {
                st.items.pop_front();
            }
            st.items.push_back((Instant::now(), payload));
            self.cv.notify_one();
        }
    }

    fn pop_fresh(&self) -> Option<Vec<u8>> {
        let mut st = self.state.lock().ok()?;
        loop {
            while let Some((ts, payload)) = st.items.pop_front() {
                if ts.elapsed() <= OUTPUT_QUEUE_MAX_AGE {
                    return Some(payload);
                }
            }
            if st.closed {
                return None;
            }
            let (guard, _) = self.cv.wait_timeout(st, Duration::from_millis(100)).ok()?;
            st = guard;
        }
    }

    fn close(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.closed = true;
            st.items.clear();
            self.cv.notify_all();
        }
    }
}

fn bytes_to_f32_into(raw: &[u8], dst: &mut [f32]) {
    for (out, chunk) in dst.iter_mut().zip(raw.as_chunks::<4>().0) {
        *out = f32::from_le_bytes(*chunk);
    }
}

fn mono_f32_to_stereo_bytes(mono: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(mono.len() * 8);
    for &s in mono {
        let b = s.clamp(-1.0, 1.0).to_le_bytes();
        out.extend_from_slice(&b);
        out.extend_from_slice(&b);
    }
    out
}

fn deinterleave_stereo_f32(raw: &[u8], left: &mut [f32], right: &mut [f32]) {
    for ((l, r), frame) in left
        .iter_mut()
        .zip(right.iter_mut())
        .zip(raw.as_chunks::<8>().0)
    {
        *l = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
        *r = f32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
    }
}

fn interleave_stereo_f32(left: &[f32], right: &[f32]) -> Vec<u8> {
    let n = left.len().min(right.len());
    let mut out = Vec::with_capacity(n * 8);
    for i in 0..n {
        out.extend_from_slice(&left[i].clamp(-1.0, 1.0).to_le_bytes());
        out.extend_from_slice(&right[i].clamp(-1.0, 1.0).to_le_bytes());
    }
    out
}

/// `pw-play` only reads libsndfile formats; decode anything else (MP3, M4A, video
/// files) to a temporary WAV with ffmpeg first.
fn playable_audio(path: &Path) -> Result<PathBuf, String> {
    let direct = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| ["wav", "flac", "ogg"].contains(&e.to_ascii_lowercase().as_str()));
    if direct {
        return Ok(path.to_path_buf());
    }
    let out = std::env::temp_dir().join(format!("nvb_playback_{}.wav", std::process::id()));
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(path)
        .arg("-vn")
        .arg(&out)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| format!("ffmpeg unavailable: {e}"))?;
    if status.success() {
        Ok(out)
    } else {
        Err(format!("Could not decode audio from {}", path.display()))
    }
}

#[cfg(test)]
mod playback_tests {
    use super::*;

    #[test]
    fn mp3_is_decoded_and_wav_passes_through() {
        let dir = std::env::temp_dir().join(format!("nvb_play_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("a.wav");
        assert_eq!(playable_audio(&wav).unwrap(), wav);
        assert!(playable_audio(&dir.join("missing.mp3")).is_err());
        let mp3 = dir.join("a.mp3");
        let made = Command::new("ffmpeg")
            .args([
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=d=0.2",
            ])
            .arg(&mp3)
            .status()
            .is_ok_and(|s| s.success());
        if made {
            let out = playable_audio(&mp3).unwrap();
            assert_eq!(&std::fs::read(&out).unwrap()[..4], b"RIFF");
            let _ = std::fs::remove_file(out);
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
fn deinterleave_stereo_s16(interleaved: &[u8], left: &mut [u8], right: &mut [u8]) {
    for (i, frame) in interleaved.as_chunks::<4>().0.iter().enumerate() {
        let off = i * 2;
        left[off] = frame[0];
        left[off + 1] = frame[1];
        right[off] = frame[2];
        right[off + 1] = frame[3];
    }
}

#[cfg(test)]
fn interleave_stereo_s16(left: &[u8], right: &[u8], out: &mut [u8]) {
    for i in 0..(out.len() / 4) {
        let off = i * 2;
        let dst = i * 4;
        out[dst] = left[off];
        out[dst + 1] = left[off + 1];
        out[dst + 2] = right[off];
        out[dst + 3] = right[off + 1];
    }
}

pub(crate) fn mic_config_from_broadcast(cfg: &BroadcastConfig) -> AudioProcessConfig {
    let mic = &cfg.microphone;
    AudioProcessConfig {
        highpass_enabled: mic.highpass_enabled,
        highpass_hz: mic.highpass_hz as f64,
        noise_removal_enabled: mic.effects.noise_removal.enabled,
        noise_removal_strength: mic.effects.noise_removal.strength,
        room_echo_removal_enabled: mic.effects.room_echo_removal.enabled,
        room_echo_removal_strength: mic.effects.room_echo_removal.strength,
        studio_voice_enabled: mic.effects.studio_voice.enabled,
        studio_voice_profile: mic.effects.studio_voice.mic_profile.clone(),
        noise_gate_enabled: mic.noise_gate_enabled,
        noise_gate_db: mic.noise_gate_db,
        auto_gain_enabled: mic.auto_gain_enabled,
        auto_gain_target_db: mic.auto_gain_target_db,
    }
}

fn spk_config_from_broadcast(cfg: &BroadcastConfig) -> AudioProcessConfig {
    let spk = &cfg.speaker;
    AudioProcessConfig {
        highpass_enabled: false,
        highpass_hz: 85.0,
        noise_removal_enabled: spk.effects.speaker_noise_removal.enabled,
        noise_removal_strength: spk.effects.speaker_noise_removal.strength,
        room_echo_removal_enabled: spk.effects.speaker_echo_removal.enabled,
        room_echo_removal_strength: spk.effects.speaker_echo_removal.strength,
        studio_voice_enabled: false,
        studio_voice_profile: "default".to_string(),
        noise_gate_enabled: false,
        noise_gate_db: -46.0,
        auto_gain_enabled: false,
        auto_gain_target_db: -16.0,
    }
}

/// Resolve the configured mic (`"auto"` or a device name) to a verified physical source.
pub(crate) fn resolve_physical_mic_named(configured: &str) -> Result<PhysicalDevice, String> {
    if configured != "auto" && !configured.is_empty() {
        return PhysicalDevice::try_new(configured.to_string()).map_err(|e| e.to_string());
    }
    let (mics, spks, _, _) = list_audio_devices(false, false);
    let chosen = pick_preferred_physical_mic(&mics, &spks)
        .ok_or_else(|| "No physical microphone detected".to_string())?;
    PhysicalDevice::try_new(chosen.name.clone()).map_err(|e| e.to_string())
}

fn pick_preferred_physical_device(devs: &[AudioDevice]) -> Option<&AudioDevice> {
    if let Some(def) = devs.iter().find(|d| d.is_default && !d.is_virtual) {
        return Some(def);
    }
    if let Some(non_hdmi) = devs
        .iter()
        .find(|d| !d.is_virtual && !d.name.contains("HDMI") && !d.name.contains("hdmi"))
    {
        return Some(non_hdmi);
    }
    devs.iter().find(|d| !d.is_virtual)
}

/// Smart physical microphone selector for `microphone.device == "auto"`:
///   - Respects an explicit Bluetooth/USB default microphone when connected.
///   - When 3.5mm wired headphones (`HiFi__Headphones`) are plugged in, prefers
///     the 3.5mm headset microphone (`HiFi__Headset` / `HiFi__Mic2`).
///   - When headphones are unplugged, stays on the built-in laptop digital mic (`HiFi__Mic1`).
fn pick_preferred_physical_mic<'a>(
    mics: &'a [AudioDevice],
    spks: &[AudioDevice],
) -> Option<&'a AudioDevice> {
    if let Some(ext_def) = mics.iter().find(|d| {
        d.is_default && !d.is_virtual && {
            let low = d.name.to_ascii_lowercase();
            low.contains("bluez") || low.contains("usb")
        }
    }) {
        return Some(ext_def);
    }

    let wired_hp_plugged = spks
        .iter()
        .any(|s| !s.is_virtual && s.name.contains("HiFi__Headphones"));
    if wired_hp_plugged {
        if let Some(hs) = mics.iter().find(|d| {
            !d.is_virtual && (d.name.contains("HiFi__Headset") || d.name.contains("HiFi__Mic2"))
        }) {
            return Some(hs);
        }
    } else if let Some(builtin) = mics
        .iter()
        .find(|d| !d.is_virtual && d.name.contains("HiFi__Mic1"))
    {
        return Some(builtin);
    }

    pick_preferred_physical_device(mics)
}

fn set_tracked_pid(pids: &Mutex<Vec<u32>>, slot_idx: usize, pid: u32) {
    if let Ok(mut guard) = pids.lock() {
        if guard.len() <= slot_idx {
            guard.resize(slot_idx + 1, 0);
        }
        guard[slot_idx] = pid;
    }
}

/// Real-time audio engine owning virtual microphone and speaker processing bridges.
pub struct AudioEngine {
    config: Arc<RwLock<BroadcastConfig>>,
    pw: Mutex<PipeWireVirtualManager>,
    mic_running: Arc<AtomicBool>,
    spk_running: Arc<AtomicBool>,
    mic_pids: Arc<Mutex<Vec<u32>>>,
    spk_pids: Arc<Mutex<Vec<u32>>>,
    mic_meter: Arc<RwLock<AudioMeterReading>>,
    spk_meter: Arc<RwLock<AudioMeterReading>>,
    mic_thread: Mutex<Option<JoinHandle<()>>>,
    spk_thread: Mutex<Option<JoinHandle<()>>>,
    playback_child: Mutex<Option<Child>>,
}

impl AudioEngine {
    pub fn new(config: Arc<RwLock<BroadcastConfig>>) -> Self {
        Self {
            config,
            pw: Mutex::new(PipeWireVirtualManager::default()),
            mic_running: Arc::new(AtomicBool::new(false)),
            spk_running: Arc::new(AtomicBool::new(false)),
            mic_pids: Arc::new(Mutex::new(Vec::new())),
            spk_pids: Arc::new(Mutex::new(Vec::new())),
            mic_meter: Arc::new(RwLock::new(AudioMeterReading {
                backend: "deepfilternet3".to_string(),
                ..AudioMeterReading::default()
            })),
            spk_meter: Arc::new(RwLock::new(AudioMeterReading {
                backend: "deepfilternet3".to_string(),
                ..AudioMeterReading::default()
            })),
            mic_thread: Mutex::new(None),
            spk_thread: Mutex::new(None),
            playback_child: Mutex::new(None),
        }
    }

    pub fn mic_running(&self) -> bool {
        self.mic_running.load(Ordering::Relaxed)
    }

    pub fn speaker_running(&self) -> bool {
        self.spk_running.load(Ordering::Relaxed)
    }

    pub fn active_backend(&self) -> &'static str {
        self.config
            .read()
            .map(|c| AudioBackend::from_config_str(&c.audio_backend).as_str())
            .unwrap_or("deepfilternet3")
    }

    pub fn mic_meter(&self) -> AudioMeterReading {
        if !self.mic_running() {
            return AudioMeterReading {
                backend: self.active_backend().to_string(),
                ..AudioMeterReading::default()
            };
        }
        self.mic_meter.read().map(|m| m.clone()).unwrap_or_default()
    }

    pub fn speaker_meter(&self) -> AudioMeterReading {
        if !self.speaker_running() {
            return AudioMeterReading {
                backend: self.active_backend().to_string(),
                ..AudioMeterReading::default()
            };
        }
        self.spk_meter.read().map(|m| m.clone()).unwrap_or_default()
    }

    fn resolve_physical_mic(&self) -> Result<PhysicalDevice, String> {
        let configured = self
            .config
            .read()
            .map(|c| c.microphone.device.clone())
            .unwrap_or_else(|_| "auto".to_string());
        resolve_physical_mic_named(&configured)
    }

    fn resolve_physical_speaker(&self) -> Result<PhysicalDevice, String> {
        let configured = self
            .config
            .read()
            .map(|c| c.speaker.device.clone())
            .unwrap_or_else(|_| "auto".to_string());
        if configured != "auto" && !configured.is_empty() {
            return PhysicalDevice::try_new(configured).map_err(|e| e.to_string());
        }
        let (_, spks, _, _) = list_audio_devices(false, false);
        let chosen = pick_preferred_physical_device(&spks)
            .ok_or_else(|| "No physical speaker detected".to_string())?;
        PhysicalDevice::try_new(chosen.name.clone()).map_err(|e| e.to_string())
    }

    pub fn start_microphone(&self) -> (bool, String) {
        if self.mic_running() {
            return (true, "Virtual microphone already running".to_string());
        }
        let phys = match self.resolve_physical_mic() {
            Ok(p) => p,
            Err(e) => return (false, e),
        };
        let initial_spk = self
            .resolve_physical_speaker()
            .map(|p| p.as_str().to_string())
            .unwrap_or_default();
        if let Ok(mut pw) = self.pw.lock() {
            if let Err(e) = pw.ensure_virtual_mic() {
                return (false, e);
            }
        }

        let backend = self
            .config
            .read()
            .map(|c| AudioBackend::from_config_str(&c.audio_backend))
            .unwrap_or(AudioBackend::DeepFilterNet);
        let backend_label = backend.as_str();
        let running = Arc::clone(&self.mic_running);
        let cfg_arc = Arc::clone(&self.config);
        let meter_arc = Arc::clone(&self.mic_meter);
        let pids_arc = Arc::clone(&self.mic_pids);
        let desired_pair = Arc::new(Mutex::new((phys.as_str().to_string(), initial_spk)));
        let phys_display = phys.as_str().to_string();
        running.store(true, Ordering::SeqCst);

        let handle = thread::spawn(move || {
            let mut active_backend = backend;
            let mut proc = AudioProcessor::with_backend(SAMPLE_RATE, active_backend);
            let out_queue = Arc::new(OutputQueue::new());

            // Dedicated stereo float32 playback worker feeding the virtual mic bus sink.
            let out_running = Arc::clone(&running);
            let out_q_worker = Arc::clone(&out_queue);
            let out_pids = Arc::clone(&pids_arc);
            let out_worker = thread::spawn(move || {
                while out_running.load(Ordering::Relaxed) {
                    let mut play =
                        match spawn_pulse_playback(VIRTUAL_MIC_SINK_NAME, MIC_PLAYBACK_NODE, 2) {
                            Ok(c) => c,
                            Err(_) => {
                                if !sleep_interruptible(&out_running, Duration::from_millis(500)) {
                                    break;
                                }
                                continue;
                            }
                        };
                    set_tracked_pid(&out_pids, 1, play.id());
                    if let Some(mut stdin) = play.stdin.take() {
                        while out_running.load(Ordering::Relaxed) {
                            let Some(payload) = out_q_worker.pop_fresh() else {
                                break;
                            };
                            if stdin.write_all(&payload).is_err() {
                                break;
                            }
                        }
                    }
                    let _ = play.kill();
                    let _ = play.wait();
                    set_tracked_pid(&out_pids, 1, 0);
                    if !out_running.load(Ordering::Relaxed) {
                        break;
                    }
                    let _ = sleep_interruptible(&out_running, Duration::from_millis(200));
                }
            });

            // Hot-plug watchdog: switches capture source (and WebRTC AEC3 reference speaker)
            // cleanly when a 3.5mm headset is plugged/unplugged or a USB/Bluetooth mic changes.
            let wd_running = Arc::clone(&running);
            let wd_cfg = Arc::clone(&cfg_arc);
            let wd_pair = Arc::clone(&desired_pair);
            let wd_pids = Arc::clone(&pids_arc);
            let wd = thread::spawn(move || {
                while sleep_interruptible(&wd_running, Duration::from_secs(2)) {
                    let (configured_mic, configured_spk) = wd_cfg
                        .read()
                        .map(|c| (c.microphone.device.clone(), c.speaker.device.clone()))
                        .unwrap_or_else(|_| ("auto".to_string(), "auto".to_string()));
                    let (mics, spks, _, _) = list_audio_devices(false, false);
                    let next_mic = if configured_mic.is_empty() || configured_mic == "auto" {
                        pick_preferred_physical_mic(&mics, &spks)
                            .and_then(|d| PhysicalDevice::try_new(d.name.clone()).ok())
                            .map(|p| p.as_str().to_string())
                    } else {
                        PhysicalDevice::try_new(configured_mic)
                            .ok()
                            .map(|p| p.as_str().to_string())
                    };
                    let next_spk = if configured_spk.is_empty() || configured_spk == "auto" {
                        pick_preferred_physical_device(&spks)
                            .and_then(|d| PhysicalDevice::try_new(d.name.clone()).ok())
                            .map(|p| p.as_str().to_string())
                            .unwrap_or_default()
                    } else {
                        PhysicalDevice::try_new(configured_spk)
                            .ok()
                            .map(|p| p.as_str().to_string())
                            .unwrap_or_default()
                    };
                    if let Some(target_mic) = next_mic {
                        let switched = if let Ok(mut cur) = wd_pair.lock() {
                            if cur.0 != target_mic || cur.1 != next_spk {
                                cur.0 = target_mic;
                                cur.1 = next_spk;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if switched {
                            if let Ok(pids) = wd_pids.lock() {
                                let cap_pid = pids.first().copied().unwrap_or(0);
                                let aec_pid = pids.get(2).copied().unwrap_or(0);
                                terminate_pids(&[cap_pid, aec_pid]);
                            }
                        }
                    }
                }
            });

            let mut raw_buf = [0u8; CAPTURE_BLOCK_SAMPLES * 4];
            let mut mono_f32 = [0.0_f32; CAPTURE_BLOCK_SAMPLES];

            while running.load(Ordering::Relaxed) {
                let (target_mic, target_spk) =
                    desired_pair.lock().map(|g| g.clone()).unwrap_or_default();
                if target_mic.is_empty() || is_virtual_broadcast_node(&target_mic) {
                    if !sleep_interruptible(&running, Duration::from_millis(500)) {
                        break;
                    }
                    continue;
                }

                // Stage 1+2: PipeWire WebRTC AEC3 (`monitor.mode = true`) upstream of DFN3.
                // Falls back seamlessly to raw `target_mic` if the AEC plugin isn't installed.
                let mut aec_child = spawn_webrtc_aec_sidecar(&target_mic, &target_spk);
                let capture_source = if let Some(ref c) = aec_child {
                    set_tracked_pid(&pids_arc, 2, c.id());
                    MIC_AEC_SOURCE_NODE.to_string()
                } else {
                    set_tracked_pid(&pids_arc, 2, 0);
                    target_mic.clone()
                };

                let mut rec = match spawn_pulse_record(&capture_source, MIC_CAPTURE_NODE, 1) {
                    Ok(c) => c,
                    Err(_) => {
                        if let Some(mut c) = aec_child.take() {
                            let _ = c.kill();
                            let _ = c.wait();
                        }
                        set_tracked_pid(&pids_arc, 2, 0);
                        if !sleep_interruptible(&running, Duration::from_millis(500)) {
                            break;
                        }
                        continue;
                    }
                };
                set_tracked_pid(&pids_arc, 0, rec.id());

                if let Some(mut stdout) = rec.stdout.take() {
                    while running.load(Ordering::Relaxed) {
                        if stdout.read_exact(&mut raw_buf).is_err() {
                            break;
                        }
                        bytes_to_f32_into(&raw_buf, &mut mono_f32);
                        let (dsp_cfg, want_backend) = cfg_arc
                            .read()
                            .map(|c| {
                                (
                                    mic_config_from_broadcast(&c),
                                    AudioBackend::from_config_str(&c.audio_backend),
                                )
                            })
                            .unwrap_or_else(|_| (AudioProcessConfig::default(), active_backend));
                        if want_backend != active_backend {
                            active_backend = want_backend;
                            proc = AudioProcessor::with_backend(SAMPLE_RATE, active_backend);
                        }
                        proc.process_samples_in_place(&mut mono_f32, &dsp_cfg);
                        out_queue.push(mono_f32_to_stereo_bytes(&mono_f32));
                        if let Ok(mut m) = meter_arc.write() {
                            *m = proc.last_meter.clone();
                        }
                    }
                }

                let _ = rec.kill();
                let _ = rec.wait();
                set_tracked_pid(&pids_arc, 0, 0);
                if let Some(mut c) = aec_child.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
                set_tracked_pid(&pids_arc, 2, 0);
                if !running.load(Ordering::Relaxed) {
                    break;
                }
                proc.reset();
                let _ = sleep_interruptible(&running, Duration::from_millis(120));
            }

            running.store(false, Ordering::SeqCst);
            out_queue.close();
            if let Ok(pids) = pids_arc.lock() {
                terminate_pids(&pids);
            }
            let _ = wd.join();
            let _ = out_worker.join();
            if let Ok(mut slot) = pids_arc.lock() {
                slot.clear();
            }
        });

        if let Ok(mut slot) = self.mic_thread.lock() {
            *slot = Some(handle);
        }
        (
            true,
            format!("Started virtual microphone from {phys_display} ({backend_label})"),
        )
    }

    pub fn stop_microphone(&self) {
        self.mic_running.store(false, Ordering::SeqCst);
        if let Ok(slot) = self.mic_pids.lock() {
            terminate_pids(&slot);
        }
        if let Ok(mut slot) = self.mic_thread.lock() {
            if let Some(h) = slot.take() {
                let _ = h.join();
            }
        }
    }

    pub fn start_speakers(&self) -> (bool, String) {
        if self.speaker_running() {
            return (true, "Virtual speakers already running".to_string());
        }
        let phys = match self.resolve_physical_speaker() {
            Ok(p) => p,
            Err(e) => return (false, e),
        };
        if let Ok(mut pw) = self.pw.lock() {
            if let Err(e) = pw.ensure_virtual_speakers() {
                return (false, e);
            }
        }

        let spk_backend = self
            .config
            .read()
            .map(|c| AudioBackend::from_config_str(&c.audio_backend))
            .unwrap_or(AudioBackend::DeepFilterNet);
        let spk_backend_label = spk_backend.as_str();
        let running = Arc::clone(&self.spk_running);
        let cfg_arc = Arc::clone(&self.config);
        let meter_arc = Arc::clone(&self.spk_meter);
        let pids_arc = Arc::clone(&self.spk_pids);
        let desired_phys = Arc::new(Mutex::new(phys.as_str().to_string()));
        let phys_display = phys.as_str().to_string();
        running.store(true, Ordering::SeqCst);

        let handle = thread::spawn(move || {
            let mut active_backend = spk_backend;
            let mut proc_pair: Option<(AudioProcessor, AudioProcessor)> = None;
            let out_queue = Arc::new(OutputQueue::new());

            // Dedicated stereo float32 output worker feeding the active physical speaker/headphones.
            let out_running = Arc::clone(&running);
            let out_q_worker = Arc::clone(&out_queue);
            let out_pids = Arc::clone(&pids_arc);
            let out_phys = Arc::clone(&desired_phys);
            let out_worker = thread::spawn(move || {
                while out_running.load(Ordering::Relaxed) {
                    let target_sink = out_phys.lock().map(|g| g.clone()).unwrap_or_default();
                    if target_sink.is_empty() || is_virtual_broadcast_node(&target_sink) {
                        if !sleep_interruptible(&out_running, Duration::from_millis(500)) {
                            break;
                        }
                        continue;
                    }
                    let mut play = match spawn_pulse_playback(&target_sink, SPK_PLAYBACK_NODE, 2) {
                        Ok(c) => c,
                        Err(_) => {
                            if !sleep_interruptible(&out_running, Duration::from_millis(500)) {
                                break;
                            }
                            continue;
                        }
                    };
                    set_tracked_pid(&out_pids, 1, play.id());
                    if let Some(mut stdin) = play.stdin.take() {
                        while out_running.load(Ordering::Relaxed) {
                            let Some(payload) = out_q_worker.pop_fresh() else {
                                break;
                            };
                            if stdin.write_all(&payload).is_err() {
                                break;
                            }
                        }
                    }
                    let _ = play.kill();
                    let _ = play.wait();
                    set_tracked_pid(&out_pids, 1, 0);
                    if !out_running.load(Ordering::Relaxed) {
                        break;
                    }
                    let _ = sleep_interruptible(&out_running, Duration::from_millis(150));
                }
            });

            // Hot-plug watchdog for speaker sink changes (e.g. Headphones <-> Built-in Speakers).
            let wd_running = Arc::clone(&running);
            let wd_cfg = Arc::clone(&cfg_arc);
            let wd_phys = Arc::clone(&desired_phys);
            let wd_pids = Arc::clone(&pids_arc);
            let wd = thread::spawn(move || {
                while sleep_interruptible(&wd_running, Duration::from_secs(2)) {
                    let configured = wd_cfg
                        .read()
                        .map(|c| c.speaker.device.clone())
                        .unwrap_or_else(|_| "auto".to_string());
                    let next_dev = if configured.is_empty() || configured == "auto" {
                        let (_, spks, _, _) = list_audio_devices(false, false);
                        pick_preferred_physical_device(&spks)
                            .and_then(|d| PhysicalDevice::try_new(d.name.clone()).ok())
                            .map(|p| p.as_str().to_string())
                    } else {
                        PhysicalDevice::try_new(configured)
                            .ok()
                            .map(|p| p.as_str().to_string())
                    };
                    if let Some(target) = next_dev {
                        let switched = if let Ok(mut cur) = wd_phys.lock() {
                            if *cur != target {
                                *cur = target;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if switched {
                            if let Ok(pids) = wd_pids.lock() {
                                if let Some(&play_pid) = pids.get(1) {
                                    terminate_pids(&[play_pid]);
                                }
                            }
                        }
                    }
                }
            });

            let monitor_src = format!("{VIRTUAL_SPEAKER_SINK_NAME}.monitor");
            let mut raw_buf = [0u8; CAPTURE_BLOCK_SAMPLES * 8];
            let mut left_f32 = [0.0_f32; CAPTURE_BLOCK_SAMPLES];
            let mut right_f32 = [0.0_f32; CAPTURE_BLOCK_SAMPLES];

            while running.load(Ordering::Relaxed) {
                let mut rec = match spawn_pulse_record(&monitor_src, SPK_CAPTURE_NODE, 2) {
                    Ok(c) => c,
                    Err(_) => {
                        if !sleep_interruptible(&running, Duration::from_millis(500)) {
                            break;
                        }
                        continue;
                    }
                };
                set_tracked_pid(&pids_arc, 0, rec.id());

                if let Some(mut stdout) = rec.stdout.take() {
                    while running.load(Ordering::Relaxed) {
                        if stdout.read_exact(&mut raw_buf).is_err() {
                            break;
                        }
                        let (dsp_cfg, want_backend) = cfg_arc
                            .read()
                            .map(|c| {
                                (
                                    spk_config_from_broadcast(&c),
                                    AudioBackend::from_config_str(&c.audio_backend),
                                )
                            })
                            .unwrap_or_else(|_| (AudioProcessConfig::default(), active_backend));

                        if !dsp_cfg.noise_removal_enabled && !dsp_cfg.room_echo_removal_enabled {
                            if proc_pair.is_some() {
                                proc_pair = None;
                            }
                            out_queue.push(raw_buf.to_vec());
                            deinterleave_stereo_f32(&raw_buf, &mut left_f32, &mut right_f32);
                            let (rms_db, peak_db) = compute_rms_db(&left_f32);
                            if let Ok(mut m) = meter_arc.write() {
                                m.input_rms_db = (rms_db * 10.0).round() / 10.0;
                                m.output_rms_db = (rms_db * 10.0).round() / 10.0;
                                m.input_peak_db = (peak_db * 10.0).round() / 10.0;
                                m.output_peak_db = (peak_db * 10.0).round() / 10.0;
                                m.noise_reduction_db = 0.0;
                                m.backend = want_backend.as_str().to_string();
                            }
                        } else {
                            if proc_pair.is_none() || want_backend != active_backend {
                                active_backend = want_backend;
                                proc_pair = Some((
                                    AudioProcessor::with_backend(SAMPLE_RATE, active_backend),
                                    AudioProcessor::with_backend(SAMPLE_RATE, active_backend),
                                ));
                            }
                            if let Some((proc_l, proc_r)) = proc_pair.as_mut() {
                                deinterleave_stereo_f32(&raw_buf, &mut left_f32, &mut right_f32);
                                proc_l.process_samples_in_place(&mut left_f32, &dsp_cfg);
                                proc_r.process_samples_in_place(&mut right_f32, &dsp_cfg);
                                out_queue.push(interleave_stereo_f32(&left_f32, &right_f32));
                                if let Ok(mut m) = meter_arc.write() {
                                    *m = proc_l.last_meter.clone();
                                }
                            }
                        }
                    }
                }

                let _ = rec.kill();
                let _ = rec.wait();
                set_tracked_pid(&pids_arc, 0, 0);
                if !running.load(Ordering::Relaxed) {
                    break;
                }
                let _ = sleep_interruptible(&running, Duration::from_millis(200));
            }

            running.store(false, Ordering::SeqCst);
            out_queue.close();
            if let Ok(pids) = pids_arc.lock() {
                terminate_pids(&pids);
            }
            let _ = wd.join();
            let _ = out_worker.join();
            if let Ok(mut slot) = pids_arc.lock() {
                slot.clear();
            }
        });

        if let Ok(mut slot) = self.spk_thread.lock() {
            *slot = Some(handle);
        }
        (
            true,
            format!("Started virtual speakers -> {phys_display} ({spk_backend_label})"),
        )
    }

    pub fn stop_speakers(&self) {
        self.spk_running.store(false, Ordering::SeqCst);
        if let Ok(slot) = self.spk_pids.lock() {
            terminate_pids(&slot);
        }
        if let Ok(mut slot) = self.spk_thread.lock() {
            if let Some(h) = slot.take() {
                let _ = h.join();
            }
        }
    }

    pub fn build_speaker_sample(&self, kind: &str) -> Result<Value, String> {
        let raw = generate_sample_clip(kind, SAMPLE_RATE, 3.0);
        let (dsp_cfg, backend) = self
            .config
            .read()
            .map(|c| {
                (
                    spk_config_from_broadcast(&c),
                    AudioBackend::from_config_str(&c.audio_backend),
                )
            })
            .unwrap_or_else(|_| (AudioProcessConfig::default(), AudioBackend::DeepFilterNet));
        let mut proc = AudioProcessor::with_backend(SAMPLE_RATE, backend);
        let mut processed = Vec::with_capacity(raw.len());
        for chunk in raw.chunks(RNNOISE_FRAME_SAMPLES * 2) {
            processed.extend_from_slice(&proc.process_pcm16(chunk, &dsp_cfg));
        }
        let dir = std::env::temp_dir().join("nv-broadcast-samples");
        let raw_path = dir.join(format!("sample_{kind}_raw.wav"));
        let proc_path = dir.join(format!("sample_{kind}_processed.wav"));
        write_wav_mono16(&raw_path, &raw, SAMPLE_RATE).map_err(|e| e.to_string())?;
        write_wav_mono16(&proc_path, &processed, SAMPLE_RATE).map_err(|e| e.to_string())?;

        Ok(json!({
            "raw_path": raw_path.to_string_lossy(),
            "processed_path": proc_path.to_string_lossy(),
            "duration_sec": 3.0,
            "raw_peaks": compute_waveform_peaks(&raw, 120),
            "processed_peaks": compute_waveform_peaks(&processed, 120),
            "backend": proc.backend_name,
        }))
    }

    pub fn play_wav(&self, path: &str, target_sink: Option<&str>) -> (bool, String) {
        self.stop_playback();
        let sink = match target_sink {
            Some(s) if !s.is_empty() && !is_virtual_broadcast_node(s) => s.to_string(),
            _ => match self.resolve_physical_speaker() {
                Ok(p) => p.as_str().to_string(),
                Err(e) => return (false, e),
            },
        };
        let playable = match playable_audio(Path::new(path)) {
            Ok(p) => p,
            Err(e) => return (false, e),
        };
        let child = Command::new("pw-play")
            .args(["--target", &sink])
            .arg(&playable)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        match child {
            Ok(c) => {
                if let Ok(mut slot) = self.playback_child.lock() {
                    *slot = Some(c);
                }
                (true, format!("Playing {path} on {sink}"))
            }
            Err(e) => (false, format!("Failed to launch pw-play: {e}")),
        }
    }

    pub fn stop_playback(&self) {
        if let Ok(mut slot) = self.playback_child.lock() {
            if let Some(mut c) = slot.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }

    pub fn stop_all(&self) {
        self.stop_playback();
        self.stop_microphone();
        self.stop_speakers();
    }

    /// Graceful daemon shutdown: stop audio streams, restore physical defaults,
    /// and unload Broadcast virtual PipeWire modules.
    pub fn shutdown(&self) {
        self.stop_all();
        if let Ok(mut pw) = self.pw.lock() {
            pw.cleanup_all();
        }
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.stop_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_dev(name: &str, is_default: bool, is_virtual: bool) -> AudioDevice {
        AudioDevice {
            id: "1".to_string(),
            name: name.to_string(),
            description: name.to_string(),
            kind: "speaker".to_string(),
            sample_spec: "s32le 2ch 48000Hz".to_string(),
            state: "IDLE".to_string(),
            is_monitor: false,
            is_virtual,
            is_default,
        }
    }

    #[test]
    fn bridge_names_stereo_roundtrip_and_device_preference() {
        // Internal capture/playback stream names must never trip the virtual-node anti-loop guard
        for name in [
            MIC_CAPTURE_NODE,
            MIC_PLAYBACK_NODE,
            SPK_CAPTURE_NODE,
            SPK_PLAYBACK_NODE,
        ] {
            assert!(
                !is_virtual_broadcast_node(name),
                "bridge node '{name}' falsely classified as virtual"
            );
        }

        // Prefer active default physical device, otherwise non-HDMI over unplugged HDMI
        let devs = vec![
            mk_dev("alsa_output.pci.HiFi__HDMI3__sink", false, false),
            mk_dev("nv_broadcast_speakers", true, true),
            mk_dev("alsa_output.pci.HiFi__Headphones__sink", false, false),
        ];
        assert_eq!(
            pick_preferred_physical_device(&devs).unwrap().name,
            "alsa_output.pci.HiFi__Headphones__sink"
        );

        let devs_def = vec![
            mk_dev("alsa_output.pci.HiFi__HDMI3__sink", false, false),
            mk_dev("alsa_output.pci.HiFi__Speaker__sink", false, false),
            mk_dev("alsa_output.pci.HiFi__Headphones__sink", true, false),
        ];
        assert_eq!(
            pick_preferred_physical_device(&devs_def).unwrap().name,
            "alsa_output.pci.HiFi__Headphones__sink"
        );

        // Stereo s16 & f32 deinterleave -> interleave must be exact
        let orig: Vec<u8> = (0..64u8).collect();
        let mut left = vec![0u8; 32];
        let mut right = vec![0u8; 32];
        let mut roundtrip = vec![0u8; 64];
        deinterleave_stereo_s16(&orig, &mut left, &mut right);
        interleave_stereo_s16(&left, &right, &mut roundtrip);
        assert_eq!(roundtrip, orig);

        let mono = [0.25_f32, -0.5_f32, 0.75_f32, -1.0_f32];
        let stereo_bytes = mono_f32_to_stereo_bytes(&mono);
        let mut lf = [0.0_f32; 4];
        let mut rf = [0.0_f32; 4];
        deinterleave_stereo_f32(&stereo_bytes, &mut lf, &mut rf);
        assert_eq!(lf, mono);
        assert_eq!(rf, mono);
        assert_eq!(interleave_stereo_f32(&lf, &rf), stereo_bytes);

        // Smart mic auto-switching: built-in Mic1 when headphones unplugged, Mic2 when plugged
        let mics = vec![
            mk_dev("alsa_input.pci.HiFi__Mic2__source", false, false),
            mk_dev("alsa_input.pci.HiFi__Mic1__source", true, false),
        ];
        let spks_unplugged = vec![mk_dev("alsa_output.pci.HiFi__Speaker__sink", true, false)];
        let spks_plugged = vec![mk_dev(
            "alsa_output.pci.HiFi__Headphones__sink",
            true,
            false,
        )];
        assert_eq!(
            pick_preferred_physical_mic(&mics, &spks_unplugged)
                .unwrap()
                .name,
            "alsa_input.pci.HiFi__Mic1__source"
        );
        assert_eq!(
            pick_preferred_physical_mic(&mics, &spks_plugged)
                .unwrap()
                .name,
            "alsa_input.pci.HiFi__Mic2__source"
        );
    }

    #[test]
    fn output_queue_drops_oldest_when_full_and_closes_cleanly() {
        let q = OutputQueue::new();
        for i in 0..(OUTPUT_QUEUE_MAX_CHUNKS + 4) {
            q.push(vec![i as u8]);
        }
        // Oldest 4 dropped, so first popped should be 4
        assert_eq!(q.pop_fresh().unwrap(), vec![4u8]);
        q.close();
        assert!(q.pop_fresh().is_none());
        // Pushing after close is ignored
        q.push(vec![99u8]);
        assert!(q.pop_fresh().is_none());
    }

    #[test]
    fn engine_helpers_and_stopped_state_contracts() {
        // bytes_to_f32_into decodes little-endian float32 cleanly
        let vals = [0.25_f32, -0.75_f32];
        let mut raw = Vec::new();
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let mut decoded = [0.0_f32; 2];
        bytes_to_f32_into(&raw, &mut decoded);
        assert_eq!(decoded, vals);

        // set_tracked_pid resizes slots deterministically, terminate_pids ignores 0
        let pids = Mutex::new(Vec::new());
        set_tracked_pid(&pids, 2, 4242);
        assert_eq!(*pids.lock().unwrap(), vec![0, 0, 4242]);
        terminate_pids(&[0]);

        // sleep_interruptible exits immediately when running is false
        let running = AtomicBool::new(false);
        assert!(!sleep_interruptible(&running, Duration::from_secs(5)));

        // Empty mic/speaker rejects AEC sidecar spawn safely
        assert!(spawn_webrtc_aec_sidecar("", "alsa_output.test").is_none());
        assert!(spawn_webrtc_aec_sidecar("alsa_input.test", "").is_none());

        // Bluetooth/USB default mic takes precedence over wired headset detection
        let mics = vec![
            mk_dev("alsa_input.pci.HiFi__Headset__source", false, false),
            mk_dev("bluez_input.00_11_22_33_44_55.0", true, false),
        ];
        let spks = vec![mk_dev(
            "alsa_output.pci.HiFi__Headphones__sink",
            true,
            false,
        )];
        assert_eq!(
            pick_preferred_physical_mic(&mics, &spks).unwrap().name,
            "bluez_input.00_11_22_33_44_55.0"
        );

        // Config mapping & stopped AudioEngine meter reporting
        let mut cfg = BroadcastConfig {
            audio_backend: "pyrnnoise".to_string(),
            ..Default::default()
        };
        cfg.microphone.effects.studio_voice.enabled = true;
        cfg.microphone.effects.studio_voice.mic_profile = "bright".to_string();
        cfg.speaker.effects.speaker_noise_removal.enabled = true;
        let mic_cfg = mic_config_from_broadcast(&cfg);
        assert!(mic_cfg.studio_voice_enabled);
        assert_eq!(mic_cfg.studio_voice_profile, "bright");
        let spk_cfg = spk_config_from_broadcast(&cfg);
        assert!(spk_cfg.noise_removal_enabled);
        assert!(!spk_cfg.auto_gain_enabled);

        let engine = AudioEngine::new(Arc::new(RwLock::new(cfg)));
        assert!(!engine.mic_running());
        assert!(!engine.speaker_running());
        assert_eq!(engine.active_backend(), "nnnoiseless");
        assert_eq!(engine.mic_meter().backend, "nnnoiseless");
        assert_eq!(engine.speaker_meter().backend, "nnnoiseless");
    }

    #[test]
    fn stop_on_idle_engine_is_idempotent_and_keeps_meters_stopped() {
        // Processors live inside the mic/speaker engine threads and are dropped
        // when those threads exit; stop_* joins them. Stopping an idle engine
        // must stay a no-op (no threads to join) and leave meters reporting the
        // configured backend rather than live levels.
        let cfg = BroadcastConfig {
            audio_backend: "pyrnnoise".to_string(),
            ..Default::default()
        };
        let engine = AudioEngine::new(Arc::new(RwLock::new(cfg)));
        engine.stop_microphone();
        engine.stop_speakers();
        engine.stop_microphone();
        engine.stop_speakers();
        assert!(!engine.mic_running());
        assert!(!engine.speaker_running());
        assert_eq!(engine.mic_meter().backend, "nnnoiseless");
        assert_eq!(engine.speaker_meter().backend, "nnnoiseless");
        assert_eq!(engine.mic_meter().input_rms_db, -90.0);
        assert_eq!(engine.speaker_meter().input_rms_db, -90.0);
    }
}
