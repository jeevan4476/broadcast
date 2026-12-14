# Changelog

All notable changes, root-cause engineering notes, and audio/video fixes for **Broadcast (Linux)** are documented in this file.

---

## [Unreleased] — Rust-only runtime

### Removed
- **Legacy Python backend (`nv_broadcast/`, `requirements.txt`) removed.** The runtime is now Rust-only; `NVB_ENGINE=python` prints one line ("the Python engine was removed") and continues with Rust. Python 3 is needed only for the optional bench harness (`bench/` replays the frozen final Python numbers in `bench/reference/python_reference.json`). `rust/fixtures/` are frozen golden outputs of the retired backend and must not be regenerated.

### Added
- **`rnnoise_c` audio backend: RNNoise 0.2 through a vendored C FFI crate (`rust/crates/nvb-rnnoise`).** Same net the frozen Python chain used via `pyrnnoise` (RNNoise `main` @ `70f1d25`, BSD-3), built statically with `cc` (x86_64 runtime SSE4.1/AVX2 dispatch), weights embedded, no system library needed. Opt-in via `nvb-cli bench audio-* --backend rnnoise_c` (aliases `rnnoise2`, `librnnoise`); falls back to `nnnoiseless` if the model cannot load. `typing_echo` Voice-SNR gain +6.3 → +9.8 dB (Python +12.0); NR-only stage at parity. Costs ~0.7 ms p50 per 10 ms frame (cheaper than DFN3), so `nnnoiseless` remains the bench default and DFN3 the product default. Golden-tested against `pyrnnoise` probabilities; a vendored-source `fclose(garbage)` bug was patched (see `rust/crates/nvb-rnnoise/VENDOR.md`).

### Changed
- **Electron UI spawns `nvb-daemon`** (`ui/daemon.js`: `$NVB_DAEMON_BIN` → release → debug → PATH) instead of `python -m nv_broadcast.server`; the running-daemon attach path is unchanged.
- **Benchmark harness replays the frozen Python reference** (`PythonReferenceAdapter`) instead of running live Python; gates compare Rust against the frozen numbers and reports label the column "Python (frozen 2026-12-06)".
- Full-profile benchmark results refreshed in `bench/RESULTS.md` (see that file for current Rust numbers vs frozen Python, and known audio gaps).

### Fixed
- **Audio config routes no longer panic on a poisoned config lock** (`POST /api/audio/mic/config`, `POST /api/audio/speaker/config`): both now return a graceful 500 `config lock poisoned`, mirroring the camera-config route (581602d), with a live-HTTP poisoned-lock test.
- **Audio quality vs the frozen Python chain** (reproduced locally by running the old code with `pyrnnoise`): spectral dereverb coefficient 0.60 → 0.72 and floor 0.25 → 0.10, RNNoise hang time 14 → 18 frames, VAD arming threshold 0.35 → 0.7 (`nnnoiseless` over-reports speech on key clicks), neural AGC only boosts under active VAD. Measured Voice-SNR gain: `typing_echo` +3.2 → +6.3 dB (Python +12.0; the remaining gap is isolated to the RNNoise stage, see `docs/audit-2026-12.md`), `echo` +1.0 → +6.2, `fan_echo` +20.1 → +23.8, `fan` unchanged at +12.1, `pure_noise` floor −13 → −17.5 dB.
- **`nvb-cli bench audio-file|audio-loop --backend deepfilternet_raw|dfn3_raw` silently benchmarked `nnnoiseless`**; the selector now accepts the names `from_config_str` and this changelog already advertised.
- **Dependency advisories**: `cargo audit` is clean. `nnnoiseless` is consumed with `default-features = false` (drops clap 3 → `atty`, 26 packages pruned from `Cargo.lock`); serde_json 1.0.154 → 1.0.157 (RUSTSEC-2026-0649/0650/0659, untrusted-JSON stack overflow) and serde 1.0.229 (yanked) → 1.0.230; unmaintained `chrono` removed (snapshot stamp now uses `localtime_r`).
- **Idle memory after audio** (daemon PSS 33 MB → 3–7 MB after `/api/audio/speaker/sample`): the retained memory was ~27 MB of the daemon binary's own `.rodata`/text paged in by the embedded DeepFilterNet3 model, not heap, so `malloc_trim` alone did not help. A new `reclaim_idle_memory()` also `MADV_PAGEOUT`s the daemon's read-only file mappings after mic/speaker stop and after the sample call; the sample route now runs on `spawn_blocking` instead of blocking the async executor.
- **Camera deferred-build fallback**: the stream worker swallowed background-build channel errors, which could leave backends deferred forever; a dead build thread now falls back to lazy loading.

> Verification: compiled and run locally — `cargo test/clippy/fmt/audit`, full-profile bench (11/11 gates PASS), `scripts/e2e_camera.sh` on the real webcam/GPU, Python (30) and Bun (42) tests. Not measured: face lock-rate (no face in front of the camera), the live mic/speaker start/stop path, shellcheck (CI).

### Upgrading from the Python engine
- **Run `nv-broadcast download-models --runtime` once to keep GPU effects.** The Rust runtime no longer discovers ONNX Runtime inside the old Python `.venv`; on a machine with an NVIDIA GPU but no provisioned CUDA runtime, segmentation silently fell back to `fast_portrait` with only a generic doctor warning. `doctor`, `status`, `start`, the camera worker, and daemon telemetry now print: `Run: nv-broadcast download-models --runtime (downloads the CUDA ONNX Runtime, ~1-2 GB)`. No auto-download is performed.

---

## [0.3.0] — 5-Stage Broadcast Voice Pipeline (WebRTC AEC3 + Continuous DFN3 + Clarity EQ/AGC2)

### Added
- **PipeWire WebRTC AEC3 (`monitor.mode = true`) upstream of neural denoising (`rust/crates/nvb-audio/src/engine.rs`, `rust/crates/nvb-core/src/devices.rs`):**
  - Follows the industry-standard VoIP pipeline order (`HPF → Reference-Based AEC3 → Neural Noise Removal → Broadcast Clarity EQ → Smooth Compressor/AGC2 + Limiter`).
  - Spawns a lightweight, daemon-managed PipeWire `libpipewire-module-echo-cancel` (`aec/libspa-aec-webrtc`) sidecar in `monitor.mode = true` with `webrtc.high_pass_filter = true`, `webrtc.noise_suppression = false`, `webrtc.gain_control = false`, and `webrtc.mobile_mode = false`.
  - Taps the active speaker/headphone sink monitor as a read-only far-end reference (zero impact on playback routing) to cancel 3.5 mm TRRS headset ground-return crosstalk and speaker bleed before DeepFilterNet3 runs, while automatically re-targeting on 3.5 mm jack plug/unplug (`Headset ↔ Mic1` and `Headphones ↔ Speaker`) and hiding internal `nvb_aec_*` nodes from physical device pickers.
- **3-Band Broadcast Parametric EQ (`StudioVoiceEq` in `rust/crates/nvb-audio/src/dsp.rs`):**
  - Upgraded from a 1st-order 1100 Hz tilt filter to a 3-band RBJ Audio EQ Cookbook 2nd-order biquad cascade tuned for laptop and 3.5 mm headset microphones:
    - Room-mud cut at `280 Hz` (`-2.5 dB`, `Q = 1.0` default) to eliminate hollow/boxy room resonance.
    - Vocal presence boost at `3.2 kHz` (`+3.5 dB`, `Q = 0.9`) to restore consonant intelligibility.
    - High-shelf air lift at `7.0 kHz` (`+2.5 dB`, `S = 0.7`) to compensate inline headset high-frequency roll-off.
  - Stopped `studio_voice` from forcibly enabling the secondary 512/256 STFT `room_echo_removal` subtraction pass.
- **Smooth Broadcast Leveler & 2.5:1 Soft-Knee Vocal Compressor (`dsp.rs`):**
  - Replaced binary VAD-gated AGC switching with a continuous RMS level-confidence ramp (`-48` to `-34 dBFS`), 2.5:1 soft-knee compression above `-24 dBFS`, peak-headroom guard (`0.72 / peak`), and soft-knee `tanh` limiter (`-1.4 dBFS`), keeping voice upfront and consistent with zero noise-floor pumping or mid-sentence drops.

### Fixed
- **Eliminated DeepFilterNet3 mid-word hard-zero chopping (`dsp.rs`):**
  - *Root cause:* `deep-filter-rt`'s `RuntimeParams::default_with_ch(1)` enables `min_db_thresh = -10.0 dB`, which skips the neural ERB/DF decoders and applies `Tensor::zero` across entire 10 ms frames whenever local SNR dips below `-10 dB` (causing 16–75 ms digital silence holes on soft syllables and pauses).
  - *Fix:* Configured `.with_thresholds(-100.0, 100.0, 100.0)` so ERB + DF run continuously on every frame (matching `torchDF` streaming ONNX behavior; `0.91 ms` mean / `1.45 ms` max per 10 ms hop, `0` budget misses, `zero_runs = 0` live).
  - Set `audio_backend: "auto"` to clean `DeepFilterNet` (`pf_beta = 0`) so weak speech harmonics stay natural, keeping `deepfilternet_pf` (`pf_beta = 0.02`) opt-in, and extended the zero-allocation DFN3 fast path to arbitrary exact multiples of 480 samples (e.g., 20 ms / 960-sample blocks).
- **Browser-safe stereo virtual mic & async float32 transport (`lib.rs`, `engine.rs`):**
  - Replaced the mono `Audio/Source/Virtual` null-sink + synchronous `pw-cat` `s16` bridge with a stereo 48 kHz `module-null-sink` (`nv_broadcast_mic_bus`) + `module-remap-source` (`nv_broadcast_mic`, `front-left,front-right`) with explicit stereo `100% / unmuted` volume reset (preventing WirePlumber from carrying over a muted right channel after mono→stereo upgrade).
  - Switched capture/playback to end-to-end `float32le` 48 kHz via `build_pulse_record_args` (`parec`, 20 ms blocks) and a dedicated async output worker with a bounded 200 ms freshness queue feeding `build_pulse_playback_args` (`pacat`, `40 ms` latency / `10 ms` process time), eliminating `pw-top` xruns (`ERR = 0`).
  - Pinned every `parec`/`pacat` stream with `--property=node.dont-reconnect=true`, `--property=target.object=<device>`, and per-stream `--property=node.name` so WirePlumber stream-restore cannot hijack `nvb_mic_cap` onto `nv_broadcast_mic` when the default source changes.
- **Recommended live mic configuration (`~/.config/nv-broadcast/config.json`) & hardware headroom:**
  - Enabled `highpass` (`85 Hz`), `noise_removal` (`1.0`), `studio_voice` (`default`), and `auto_gain` (`-18 dBFS`), with `room_echo_removal` and `noise_gate` off.
  - Tuned Realtek ALC245 `HiFi__Headset__source` to `55%` (`Headset Mic Boost = +10 dB`, `Capture = +30 dB`) and set `NVIDIA Broadcast (Microphone)` as the default input source so browsers/Discord cannot drag hardware mic gain down via WebRTC AGC.

---

## [0.2.0] — Pure-Rust DeepFilterNet3 & Reliability Upgrades

### Added
- **Pure-Rust DeepFilterNet3 denoiser (`deep-filter-rt` via `tract-onnx`):**
  - Integrated embedded 48 kHz / 480-sample DeepFilterNet3 into `nvb-audio` (`rust/crates/nvb-audio/src/dsp.rs`, `engine.rs`, `file_processor.rs`) with **0 MiB GPU VRAM** and zero external `.so` or model download dependencies.
  - Enabled DeepFilterNet3's official post-filter (`pf_beta = 0.02`, `deepfilternet3_pf`) by default for `"auto"` / `"deepfilternet"` (cuts pure-noise floor to `-64` to `-85 dBFS` and eliminates residual laptop fan noise during speech; `0.21 ms` p50 / `0.65 ms` p99 per 10 ms frame = `~3.1%` of one CPU core).
  - Kept `"nnnoiseless"` (RNNoise, 10 ms latency, ~10 MB RAM) and `"deepfilternet_raw"` (`pf_beta = 0.0`) selectable with live hot-switching, plus `--backend` support on `nvb-cli bench audio-file` and `audio-loop`.
- **Automatic built-in ↔ 3.5mm headset microphone switching (`engine.rs`):**
  - When `microphone.device == "auto"`, automatically uses the built-in laptop DMIC (`HiFi__Mic1__source`) when headphones are unplugged and switches to the 3.5mm wired headset mic (`HiFi__Headset__source` / `HiFi__Mic2__source`) when `HiFi__Headphones__sink` is plugged in, while respecting active USB/Bluetooth default mics.
- **Daemon `--autostart` boot-race recovery (`rust/crates/nvb-daemon/src/main.rs`):**
  - *Root cause:* On desktop login, `nvb-daemon` booted in ~2 ms before WirePlumber finished probing ALSA microphones, causing one-shot `start_microphone()` to fail silently and leaving `NVIDIA Broadcast (Microphone)` missing in Discord/browsers until manual restart.
  - *Fix:* Added a cancellable 60-second background retry loop (every 2 s) when initial mic or speaker autostart is deferred at boot.

### Fixed
- **Fast-attack AGC headroom guard (`dsp.rs`):**
  - *Root cause:* AGC ramped gain using only RMS error without checking transient peak headroom, pushing strong headset mics (`-4.8 dBFS` peaks) into the `0.85` `tanh` limiter (`-0.1 dBFS`) on loud syllables.
  - *Fix:* Added a peak-headroom ceiling (`0.72 / chunk_peak_lin`) with fast downward attack (`0.35 * prev + 0.65 * desired`, hard-clamped) and smooth upward boost (`0.88 * prev + 0.12 * desired`), preserving `-1.7 dBFS` clean peaks while still boosting quiet built-in mics.
- **Lazy stereo speaker neural allocation (`engine.rs`):**
  - Stereo speaker neural processors are allocated only when speaker effects are enabled and dropped when toggled off, keeping active daemon memory at **~30 MB** (0 MB extra RAM for bit-exact stereo speaker passthrough).
- **Audio DSP artifact & PipeWire routing fixes:**
  - Added 480-sample (`10 ms`) dry-delay ring buffer in RNNoise blending to eliminate 100 Hz comb-filtering / metallic voice.
  - Switched STFT Room Echo Removal to symmetric `sqrt(Hann)` analysis + synthesis windows and pre-seeded `stft_out_buf` with 512 zeros, dropping 256-sample frame-boundary discontinuities from `1.57x` → `1.06x` and eliminating 187.5 Hz crackling and mid-stream silence gaps.
  - Added per-sample linear gain ramping for VAD attenuation, Noise Gate, and AGC.
  - Renamed internal `pw-cat` bridge streams to `nvb_mic_cap` / `nvb_mic_feed` / `nvb_spk_cap` / `nvb_spk_out` (avoiding substring collision with `is_virtual_broadcast_node`), fixed escaped `pactl` descriptions (`"NVIDIA Broadcast (Microphone)"` / `"(Speakers)"`), added `exec()` in `nvb-cli serve`, and implemented ~51 ms graceful daemon shutdown.
  - Added distinct device labels for `HiFi__Mic1` (Built-in), `HiFi__Mic2` (3.5mm Stereo/Headset), and `HiFi__Headset` (3.5mm Wired Headset).

### Hardware Notes (Linux / Realtek ALC245 Combo Jack)
- On SOF HDA laptops with Realtek ALC245 (`10ec:0245`) combo jacks where the 3.5mm headset microphone records flat static (`Pin 0x19` sense = `0x00000000`):
  - Kernel quirk `options snd-sof-intel-hda-generic hda_model=dell-headset-multi` exposes `HiFi__Headset__source`, but `Node 0x20 COEF 0x45` can still reset to `0xc689` (headphone-only) on boot or resume.
  - Writing `COEF 0x45 = 0xd489` (CTIA headset mode) via HDA hwdep `HDA_IOCTL_VERB_WRITE` (`nid << 24` ioctl format) flips `Pin 0x19` sense to `0x80000000` (present) and unlocks clean 3.5mm headset mic capture; setting `Headset Mic Boost` to `+20 dB` (`amixer -c 1 sset 'Headset Mic Boost' 20dB` — note: bare `2` is parsed by `amixer` as `2%` = `0 dB`) provides optimal headroom.

---

## [0.1.0] — Native Rust Workspace Port & Benchmarks
- Full incremental Rust port (`nvb-core`, `nvb-audio`, `nvb-video`, `nvb-camera-worker`, `nvb-daemon`, `nvb-cli`) with process-isolated CUDA video matting (`0 MiB` idle VRAM, `~3–5 MB` idle daemon PSS), native offline `FileProcessor`, unified 7-suite **Baseline vs Python vs Rust** benchmark harness (`bench/RESULTS.md`, 11/11 gates PASS), module READMEs, and GitHub Actions CI/Release pipelines.
