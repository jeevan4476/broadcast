//! PipeWire virtual device manager and real-time Rust audio bridge engine.
//!
//! Uses typed `PhysicalDevice` / `VirtualDevice` invariants from `nvb-core` plus
//! isolated `pw-cat` (`node.autoconnect = false`, `node.dont-reconnect = true`)
//! and explicit `pw-link` routing to guarantee zero acoustic/digital feedback loops.

use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use nvb_core::config::BroadcastConfig;
use nvb_core::devices::{list_audio_devices, run_cmd, AudioDevice};
use serde_json::{json, Value};

use crate::{
    build_isolated_pw_cat_args, compute_rms_db, compute_waveform_peaks, generate_sample_clip,
    is_pw_link_active, is_virtual_broadcast_node, parse_pw_links, pcm16_to_f32,
    select_port_pairs, write_wav_mono16, AudioBackend, AudioMeterReading, AudioProcessConfig,
    AudioProcessor, PhysicalDevice, PwCatMode, DEFAULT_LATENCY_MS, RNNOISE_FRAME_SAMPLES,
    SAMPLE_RATE, VIRTUAL_MIC_SINK_NAME, VIRTUAL_MIC_SOURCE_NAME, VIRTUAL_SPEAKER_SINK_NAME,
};

const MIC_CAPTURE_NODE: &str = "nvb_mic_cap";
const MIC_PLAYBACK_NODE: &str = "nvb_mic_feed";
const SPK_CAPTURE_NODE: &str = "nvb_spk_cap";
const SPK_PLAYBACK_NODE: &str = "nvb_spk_out";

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
        json!({
            "virtual_mic_source": src_out.contains(VIRTUAL_MIC_SOURCE_NAME),
            "virtual_mic_sink": sink_out.contains(VIRTUAL_MIC_SINK_NAME),
            "virtual_speaker_sink": sink_out.contains(VIRTUAL_SPEAKER_SINK_NAME),
        })
    }

    pub fn ensure_virtual_mic(&mut self) -> Result<(), String> {
        let nodes = Self::find_existing_virtual_nodes();
        if !nodes["virtual_mic_source"].as_bool().unwrap_or(false) {
            let (ok, out, err) = run_cmd(
                "pactl",
                &[
                    "load-module",
                    "module-null-sink",
                    "media.class=Audio/Source/Virtual",
                    &format!("sink_name={VIRTUAL_MIC_SOURCE_NAME}"),
                    "sink_properties=device.description=\"NVIDIA\\ Broadcast\\ (Microphone)\"",
                    "channel_map=mono",
                    "rate=48000",
                ],
            );
            if !ok {
                return Err(format!("Failed to create virtual mic source: {err}"));
            }
            self.mic_src_mod = Some(out);
        }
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
                    "sink_properties=device.description=\"NVIDIA\\ Broadcast\\ (Speakers)\"",
                    "rate=48000",
                    "channels=2",
                ],
            );
            if !ok {
                return Err(format!("Failed to create virtual speaker sink: {err}"));
            }
            self.spk_sink_mod = Some(out);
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
            return Err(format!("No matching PipeWire ports for {src_node} -> {dst_node}"));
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
                (true, "Set NVIDIA Broadcast (Microphone) as default".to_string())
            } else {
                (false, format!("Failed setting default mic: {err}"))
            }
        } else {
            let (mics, _, _, _) = list_audio_devices(false, false);
            if let Some(phys) = pick_preferred_physical_device(&mics) {
                let (ok, _, err) = run_cmd("pactl", &["set-default-source", &phys.name]);
                if ok {
                    (true, format!("Restored default microphone to {}", phys.description))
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
                (true, "Set NVIDIA Broadcast (Speakers) as default".to_string())
            } else {
                (false, format!("Failed setting default speaker: {err}"))
            }
        } else {
            let (_, spks, _, _) = list_audio_devices(false, false);
            if let Some(phys) = pick_preferred_physical_device(&spks) {
                let (ok, _, err) = run_cmd("pactl", &["set-default-sink", &phys.name]);
                if ok {
                    (true, format!("Restored default speaker to {}", phys.description))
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

        // Also sweep any leftover modules matching our virtual node names
        let (_, mods, _) = run_cmd("pactl", &["list", "short", "modules"]);
        for line in mods.lines() {
            if line.contains(VIRTUAL_MIC_SOURCE_NAME)
                || line.contains(VIRTUAL_MIC_SINK_NAME)
                || line.contains(VIRTUAL_SPEAKER_SINK_NAME)
            {
                if let Some(id) = line.split_whitespace().next() {
                    let _ = run_cmd("pactl", &["unload-module", id]);
                }
            }
        }
    }
}

fn link_with_retry(src: &str, dst: &str) {
    for _ in 0..12 {
        if PipeWireVirtualManager::link_nodes(src, dst).is_ok() {
            return;
        }
        thread::sleep(Duration::from_millis(80));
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
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

fn spawn_pw_cat(mode: PwCatMode, node_name: &str, channels: u32) -> Result<Child, String> {
    // Playback streams get a 60 ms jitter buffer so ALSA capture clock <-> PipeWire virtual
    // clock phase jitter never causes periodic 512-sample underruns (ERR=0 in pw-top).
    let latency_ms = match mode {
        PwCatMode::Record => DEFAULT_LATENCY_MS,
        PwCatMode::Playback => 60,
    };
    let args = build_isolated_pw_cat_args(mode, node_name, SAMPLE_RATE, channels, latency_ms);
    let mut cmd = Command::new(&args[0]);
    cmd.args(&args[1..]).stderr(Stdio::null());
    match mode {
        PwCatMode::Record => {
            cmd.stdin(Stdio::null()).stdout(Stdio::piped());
        }
        PwCatMode::Playback => {
            cmd.stdin(Stdio::piped()).stdout(Stdio::null());
        }
    }
    cmd.spawn()
        .map_err(|e| format!("Failed to spawn pw-cat ({node_name}): {e}"))
}

fn mic_config_from_broadcast(cfg: &BroadcastConfig) -> AudioProcessConfig {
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
    // 1. If user's active default mic is an external Bluetooth or USB headset/mic, use it
    if let Some(ext_def) = mics.iter().find(|d| {
        d.is_default && !d.is_virtual && {
            let low = d.name.to_ascii_lowercase();
            low.contains("bluez") || low.contains("usb")
        }
    }) {
        return Some(ext_def);
    }

    // 2. Auto-switch between 3.5mm headset mic (Mic2/Headset) and built-in laptop mic (Mic1)
    let wired_hp_plugged = spks
        .iter()
        .any(|s| !s.is_virtual && s.name.contains("HiFi__Headphones"));
    if wired_hp_plugged {
        if let Some(hs) = mics
            .iter()
            .find(|d| !d.is_virtual && (d.name.contains("HiFi__Headset") || d.name.contains("HiFi__Mic2")))
        {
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

fn deinterleave_stereo_s16(interleaved: &[u8], left: &mut [u8], right: &mut [u8]) {
    for (i, frame) in interleaved.as_chunks::<4>().0.iter().enumerate() {
        let off = i * 2;
        left[off] = frame[0];
        left[off + 1] = frame[1];
        right[off] = frame[2];
        right[off + 1] = frame[3];
    }
}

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
                backend: "nnnoiseless".to_string(),
                ..AudioMeterReading::default()
            })),
            spk_meter: Arc::new(RwLock::new(AudioMeterReading {
                backend: "nnnoiseless".to_string(),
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
            .unwrap_or("deepfilternet3_pf")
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
        if configured != "auto" && !configured.is_empty() {
            return PhysicalDevice::try_new(configured).map_err(|e| e.to_string());
        }
        let (mics, spks, _, _) = list_audio_devices(false, false);
        let chosen = pick_preferred_physical_mic(&mics, &spks)
            .ok_or_else(|| "No physical microphone detected".to_string())?;
        PhysicalDevice::try_new(chosen.name.clone()).map_err(|e| e.to_string())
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
        if let Ok(mut pw) = self.pw.lock() {
            if let Err(e) = pw.ensure_virtual_mic() {
                return (false, e);
            }
        }

        let backend = self
            .config
            .read()
            .map(|c| AudioBackend::from_config_str(&c.audio_backend))
            .unwrap_or(AudioBackend::DeepFilterNetPostFilter);
        let backend_label = backend.as_str();
        let running = Arc::clone(&self.mic_running);
        let cfg_arc = Arc::clone(&self.config);
        let meter_arc = Arc::clone(&self.mic_meter);
        let pids_arc = Arc::clone(&self.mic_pids);
        let phys_name = phys.as_str().to_string();
        running.store(true, Ordering::SeqCst);

        let handle = thread::spawn(move || {
            let mut active_backend = backend;
            let mut proc = AudioProcessor::with_backend(SAMPLE_RATE, active_backend);
            let mut rec = match spawn_pw_cat(PwCatMode::Record, MIC_CAPTURE_NODE, 1) {
                Ok(c) => c,
                Err(_) => {
                    running.store(false, Ordering::SeqCst);
                    return;
                }
            };
            let mut play = match spawn_pw_cat(PwCatMode::Playback, MIC_PLAYBACK_NODE, 1) {
                Ok(c) => c,
                Err(_) => {
                    let _ = rec.kill();
                    let _ = rec.wait();
                    running.store(false, Ordering::SeqCst);
                    return;
                }
            };
            if let Ok(mut slot) = pids_arc.lock() {
                *slot = vec![rec.id(), play.id()];
            }

            link_with_retry(&phys_name, MIC_CAPTURE_NODE);
            link_with_retry(MIC_PLAYBACK_NODE, VIRTUAL_MIC_SOURCE_NAME);

            // Independent self-healing & headset hot-plug watchdog so links recover after
            // suspend/resume and automatically switch Mic1 <-> Mic2 when headphones are plugged/unplugged.
            let wd_running = Arc::clone(&running);
            let wd_cfg = Arc::clone(&cfg_arc);
            let mut wd_phys = phys_name.clone();
            let wd = thread::spawn(move || {
                while sleep_interruptible(&wd_running, Duration::from_secs(2)) {
                    let is_auto = wd_cfg
                        .read()
                        .map(|c| c.microphone.device.is_empty() || c.microphone.device == "auto")
                        .unwrap_or(true);
                    if is_auto {
                        let (mics, spks, _, _) = list_audio_devices(false, false);
                        if let Some(pref) = pick_preferred_physical_mic(&mics, &spks) {
                            if pref.name != wd_phys {
                                PipeWireVirtualManager::unlink_nodes(&wd_phys, MIC_CAPTURE_NODE);
                                wd_phys = pref.name.clone();
                                let _ = PipeWireVirtualManager::link_nodes(&wd_phys, MIC_CAPTURE_NODE);
                            }
                        }
                    }
                    let (_, raw_links, _) = run_cmd("pw-link", &["-l"]);
                    let links = parse_pw_links(&raw_links);
                    if !is_pw_link_active(&wd_phys, MIC_CAPTURE_NODE, &links) {
                        let _ = PipeWireVirtualManager::link_nodes(&wd_phys, MIC_CAPTURE_NODE);
                    }
                    if !is_pw_link_active(MIC_PLAYBACK_NODE, VIRTUAL_MIC_SOURCE_NAME, &links) {
                        let _ = PipeWireVirtualManager::link_nodes(
                            MIC_PLAYBACK_NODE,
                            VIRTUAL_MIC_SOURCE_NAME,
                        );
                    }
                }
            });

            let mut buf = [0u8; RNNOISE_FRAME_SAMPLES * 2];

            if let (Some(mut stdout), Some(mut stdin)) = (rec.stdout.take(), play.stdin.take()) {
                // Pre-fill 30 ms of silence into the 60 ms playback ring so PipeWire never underruns
                let prefill = vec![0u8; RNNOISE_FRAME_SAMPLES * 2 * 3];
                let _ = stdin.write_all(&prefill);
                let _ = stdin.flush();
                while running.load(Ordering::Relaxed) {
                    if stdout.read_exact(&mut buf).is_err() {
                        break;
                    }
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
                    let out = proc.process_pcm16(&buf, &dsp_cfg);
                    if stdin.write_all(&out).is_err() {
                        break;
                    }
                    let _ = stdin.flush();
                    if let Ok(mut m) = meter_arc.write() {
                        *m = proc.last_meter.clone();
                    }
                }
            }

            running.store(false, Ordering::SeqCst);
            let _ = wd.join();
            let _ = rec.kill();
            let _ = rec.wait();
            let _ = play.kill();
            let _ = play.wait();
            if let Ok(mut slot) = pids_arc.lock() {
                slot.clear();
            }
            running.store(false, Ordering::SeqCst);
        });

        if let Ok(mut slot) = self.mic_thread.lock() {
            *slot = Some(handle);
        }
        (
            true,
            format!(
                "Started virtual microphone from {} ({backend_label})",
                phys.as_str()
            ),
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
            .unwrap_or(AudioBackend::DeepFilterNetPostFilter);
        let spk_backend_label = spk_backend.as_str();
        let running = Arc::clone(&self.spk_running);
        let cfg_arc = Arc::clone(&self.config);
        let meter_arc = Arc::clone(&self.spk_meter);
        let pids_arc = Arc::clone(&self.spk_pids);
        let phys_name = phys.as_str().to_string();
        running.store(true, Ordering::SeqCst);

        let handle = thread::spawn(move || {
            // Lazy-allocate stereo neural processors ONLY when speaker effects are actually enabled
            // so bit-exact stereo passthrough uses 0 MB of extra neural memory.
            let mut active_backend = spk_backend;
            let mut proc_pair: Option<(AudioProcessor, AudioProcessor)> = None;
            let mut rec = match spawn_pw_cat(PwCatMode::Record, SPK_CAPTURE_NODE, 2) {
                Ok(c) => c,
                Err(_) => {
                    running.store(false, Ordering::SeqCst);
                    return;
                }
            };
            let mut play = match spawn_pw_cat(PwCatMode::Playback, SPK_PLAYBACK_NODE, 2) {
                Ok(c) => c,
                Err(_) => {
                    let _ = rec.kill();
                    let _ = rec.wait();
                    running.store(false, Ordering::SeqCst);
                    return;
                }
            };
            if let Ok(mut slot) = pids_arc.lock() {
                *slot = vec![rec.id(), play.id()];
            }

            link_with_retry(VIRTUAL_SPEAKER_SINK_NAME, SPK_CAPTURE_NODE);
            link_with_retry(SPK_PLAYBACK_NODE, &phys_name);

            // Independent self-healing & hot-plug watchdog (runs even when idle/suspended)
            let wd_running = Arc::clone(&running);
            let wd_cfg = Arc::clone(&cfg_arc);
            let mut wd_phys = phys_name.clone();
            let wd = thread::spawn(move || {
                while sleep_interruptible(&wd_running, Duration::from_secs(2)) {
                    let is_auto = wd_cfg
                        .read()
                        .map(|c| c.speaker.device.is_empty() || c.speaker.device == "auto")
                        .unwrap_or(true);
                    if is_auto {
                        let (_, spks, _, _) = list_audio_devices(false, false);
                        if let Some(pref) = pick_preferred_physical_device(&spks) {
                            if pref.name != wd_phys {
                                PipeWireVirtualManager::unlink_nodes(SPK_PLAYBACK_NODE, &wd_phys);
                                wd_phys = pref.name.clone();
                                let _ = PipeWireVirtualManager::link_nodes(SPK_PLAYBACK_NODE, &wd_phys);
                            }
                        }
                    }
                    let (_, raw_links, _) = run_cmd("pw-link", &["-l"]);
                    let links = parse_pw_links(&raw_links);
                    if !is_pw_link_active(VIRTUAL_SPEAKER_SINK_NAME, SPK_CAPTURE_NODE, &links) {
                        let _ = PipeWireVirtualManager::link_nodes(
                            VIRTUAL_SPEAKER_SINK_NAME,
                            SPK_CAPTURE_NODE,
                        );
                    }
                    if !is_pw_link_active(SPK_PLAYBACK_NODE, &wd_phys, &links) {
                        let _ = PipeWireVirtualManager::link_nodes(SPK_PLAYBACK_NODE, &wd_phys);
                    }
                }
            });

            let mut buf = [0u8; RNNOISE_FRAME_SAMPLES * 4];
            let mut left_in = vec![0u8; RNNOISE_FRAME_SAMPLES * 2];
            let mut right_in = vec![0u8; RNNOISE_FRAME_SAMPLES * 2];
            let mut stereo_out = vec![0u8; RNNOISE_FRAME_SAMPLES * 4];

            if let (Some(mut stdout), Some(mut stdin)) = (rec.stdout.take(), play.stdin.take()) {
                let prefill = vec![0u8; RNNOISE_FRAME_SAMPLES * 4 * 3];
                let _ = stdin.write_all(&prefill);
                let _ = stdin.flush();
                while running.load(Ordering::Relaxed) {
                    if stdout.read_exact(&mut buf).is_err() {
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
                        // Release neural models when speaker effects are off (0 MB extra RAM)
                        if proc_pair.is_some() {
                            proc_pair = None;
                        }
                        // Bit-exact stereo passthrough when speaker effects are off
                        if stdin.write_all(&buf).is_err() {
                            break;
                        }
                        let _ = stdin.flush();
                        let samples = pcm16_to_f32(&buf);
                        let (rms_db, peak_db) = compute_rms_db(&samples);
                        if let Ok(mut m) = meter_arc.write() {
                            m.input_rms_db = rms_db;
                            m.output_rms_db = rms_db;
                            m.input_peak_db = peak_db;
                            m.output_peak_db = peak_db;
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
                            deinterleave_stereo_s16(&buf, &mut left_in, &mut right_in);
                            let left_out = proc_l.process_pcm16(&left_in, &dsp_cfg);
                            let right_out = proc_r.process_pcm16(&right_in, &dsp_cfg);
                            interleave_stereo_s16(&left_out, &right_out, &mut stereo_out);
                            if stdin.write_all(&stereo_out).is_err() {
                                break;
                            }
                            let _ = stdin.flush();
                            if let Ok(mut m) = meter_arc.write() {
                                *m = proc_l.last_meter.clone();
                            }
                        }
                    }
                }
            }

            running.store(false, Ordering::SeqCst);
            let _ = wd.join();
            let _ = rec.kill();
            let _ = rec.wait();
            let _ = play.kill();
            let _ = play.wait();
            if let Ok(mut slot) = pids_arc.lock() {
                slot.clear();
            }
            running.store(false, Ordering::SeqCst);
        });

        if let Ok(mut slot) = self.spk_thread.lock() {
            *slot = Some(handle);
        }
        (
            true,
            format!(
                "Started virtual speakers -> {} ({spk_backend_label})",
                phys.as_str()
            ),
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
            .unwrap_or_else(|_| (AudioProcessConfig::default(), AudioBackend::DeepFilterNetPostFilter));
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
        let child = Command::new("pw-play")
            .args(["--target", &sink, path])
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
        // Internal pw-cat bridge streams must never trip the virtual-node anti-loop guard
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

        // Stereo s16 deinterleave -> interleave must be bit-exact
        let orig: Vec<u8> = (0..64u8).collect();
        let mut left = vec![0u8; 32];
        let mut right = vec![0u8; 32];
        let mut roundtrip = vec![0u8; 64];
        deinterleave_stereo_s16(&orig, &mut left, &mut right);
        interleave_stereo_s16(&left, &right, &mut roundtrip);
        assert_eq!(roundtrip, orig);

        // Smart mic auto-switching: built-in Mic1 when headphones unplugged, Mic2 when plugged
        let mics = vec![
            mk_dev("alsa_input.pci.HiFi__Mic2__source", false, false),
            mk_dev("alsa_input.pci.HiFi__Mic1__source", true, false),
        ];
        let spks_unplugged = vec![mk_dev("alsa_output.pci.HiFi__Speaker__sink", true, false)];
        let spks_plugged = vec![mk_dev("alsa_output.pci.HiFi__Headphones__sink", true, false)];
        assert_eq!(
            pick_preferred_physical_mic(&mics, &spks_unplugged).unwrap().name,
            "alsa_input.pci.HiFi__Mic1__source"
        );
        assert_eq!(
            pick_preferred_physical_mic(&mics, &spks_plugged).unwrap().name,
            "alsa_input.pci.HiFi__Mic2__source"
        );
    }
}
