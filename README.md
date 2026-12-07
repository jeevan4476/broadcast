# Broadcast (Linux)

Native Rust + GPU-accelerated Linux recreation of NVIDIA Broadcast 2.3.0 for PipeWire audio, V4L2 webcams, and NVIDIA CUDA GPUs — with a Bun-managed Electron desktop UI. Rust-only runtime; no Python is required at runtime.

## Key Capabilities

- **Virtual Microphone (`NVIDIA Broadcast (Microphone)`)**
  - PipeWire native `Audio/Source/Virtual` visible directly in Discord, Google Meet, Zoom, Chrome, Brave, and OBS.
  - Pure-Rust real-time neural Noise Removal (`nnnoiseless` RNNoise GRU, 48 kHz, 10 ms frames, `0.071 ms p99`, zero dropouts), `realfft` STFT Room Echo Removal, Studio Voice EQ (`default`, `bright`, `full`, `warm`), 85 Hz fan-rumble HPF, Noise Gate, and neural-VAD-gated Auto-Gain.
  - Anti-loop routing invariants prevent virtual nodes from ever looping back into themselves.
- **Virtual Speakers (`NVIDIA Broadcast (Speakers)`)**
  - 48 kHz stereo PipeWire virtual sink routing cleanly to speakers or headphones (3.5mm, USB, Bluetooth) with automatic hot-plug reconnection and Bluetooth HFP/A2DP profile switching.
- **Virtual Camera (`NVIDIA Broadcast Camera`)**
  - Isolated short-lived `nvb-camera-worker` process running **Robust Video Matting (`rvm_mobilenetv3_fp32.onnx`)** via dynamic ONNX Runtime CUDA (`rvm_cuda`), CPU (`rvm_cpu`), or pure-Rust `fast_portrait` fallback.
  - Background Blur (`performance` / `quality`), Background Replacement (custom image or 4 studio presets), Background Removal (chroma key), Auto Frame, edge-preserving Video Noise Removal, Virtual Key Light, Vignette, Mirror, and Split Preview.
  - **Worker-exit VRAM reclamation:** exiting the isolated camera worker returns GPU VRAM to **0 MiB** immediately after a video call ends (daemon idle PSS is 8.0 MB; see the post-CUDA RAM known gap in [bench/RESULTS.md](bench/RESULTS.md)).
- **Offline File & Screen-Recording Processor (`Files` tab & `process-file` CLI)**
  - Clean audio/video recordings (`.wav`, `.mp3`, `.m4a`, `.flac`, `.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`) using your active Broadcast effects.
  - Supports lossless `-c:v copy` video pass-through (`--no-video`) for ultra-fast voice cleanup on screen recordings, plus isolated GPU video effect rendering (`h264_nvenc` → `libx264` → `libopenh264` → `mpeg4`).
- **Desktop UI & Always-On Service**
  - Frameless dark Electron UI modeled on NVIDIA Broadcast 2.3.0 (62px icon rail, audio meters, waveform preview, live camera stage, system tray), plus `nv-broadcast.service` so virtual devices stay alive after closing the window.

## Benchmark Snapshot (Baseline vs Python (frozen 2026-12-06) vs Rust)

Measured 2026-12-06 with the unified 7-suite harness on Linux (`--profile full --rust-release`, RTX CUDA; Python column = frozen 2026-12-06 reference) — **10 / 11 acceptance gates PASS** (post-CUDA-call idle RAM gate fails at 45.9 MB vs the ≤25 MB target; see Known gaps in [bench/RESULTS.md](bench/RESULTS.md)). See [bench/RESULTS.md](bench/RESULTS.md) for the complete 7-suite tables.

| Metric | Baseline | Python (frozen 2026-12-06) | Rust | Result |
| --- | ---: | ---: | ---: | --- |
| Idle daemon RAM (PSS) | 0.0 MB | 117.7 MB | **8.0 MB** | **15x less RAM** |
| Post-CUDA-call idle RAM / VRAM | 0.0 MB / 0 MiB | 1,292.1 MB / 0 MiB | **45.9 MB / 0 MiB** | **28x less, 0 MiB VRAM (gate FAIL vs ≤25 MB)** |
| Active CPU video RAM (PSS) | 0.0 MB | 530.3 MB | **647.1 MB** | Worker RSS while active (reclaimed on exit) |
| Audio 10 ms frame `p99` latency | 0.000 ms | 1.083 ms | **0.102 ms** | **10.6x lower (0 dropouts)** |
| Audio `fan` Voice-SNR gain | 0.0 dB | +12.0 dB | **+12.1 dB** | **Parity** |
| CLI cold start (`--version` `p50`) | N/A | 1,414.4 ms | **3.3 ms** | **429x faster** |
| Daemon cold boot to `READY` | N/A | 1,399.5 ms | **14.9 ms** | **94x faster** |
| HTTP `GET /api/state` `p95` | N/A | 553.56 ms | **1.88 ms** | **294x lower `p95`** |
| Idle background wakeups | 0.0 /s | 2.0 /s | **0.0 /s** | **Zero idle wakeups** |
| 720p RTX CUDA `video_noise_removal` | 1000 fps | 15.8 fps | **150.4 fps** | **9.5x faster** |
| 720p RTX CUDA `background_blur_quality` | 1000 fps | 29.4 fps | **60.2 fps** | **PASS (`>= 28 fps`)** |
| Reliability & anti-loop invariants | N/A | 5/5 | **5/5** | **100% PASS** |

## Repository & Module Documentation

| Module | Path | Purpose |
| --- | --- | --- |
| **Rust Workspace** | [rust/README.md](rust/README.md) | Native default backend architecture, crate graph, and build instructions |
| `nvb-core` | [rust/crates/nvb-core/README.md](rust/crates/nvb-core/README.md) | Config schema, anti-loop routing types, `CameraState`, `/proc` scanner, models, devices, doctor |
| `nvb-audio` | [rust/crates/nvb-audio/README.md](rust/crates/nvb-audio/README.md) | Pure-Rust RNNoise + STFT DSP, PipeWire audio engine, and offline `FileProcessor` |
| `nvb-video` | [rust/crates/nvb-video/README.md](rust/crates/nvb-video/README.md) | Dynamic ONNX Runtime RVM CUDA/CPU matting and pure-Rust video effects |
| `nvb-camera-worker` | [rust/crates/nvb-camera-worker/README.md](rust/crates/nvb-camera-worker/README.md) | Isolated short-lived camera/video worker (`stream`, `hold`, `bench`, `process-video`) |
| `nvb-daemon` | [rust/crates/nvb-daemon/README.md](rust/crates/nvb-daemon/README.md) | `axum` HTTP/SSE daemon with cached telemetry and worker supervision |
| `nvb-cli` | [rust/crates/nvb-cli/README.md](rust/crates/nvb-cli/README.md) | Drop-in `clap` CLI (`doctor`, `status`, `devices`, `mic`, `speaker`, `camera`, `serve`, `process-file`, `bench`) |
| **Frozen Python reference** | [bench/reference/README.md](bench/reference/README.md) | Final Python benchmark numbers (`bench/reference/python_reference.json`), replayed by the bench harness; the Python backend is no longer shipped |
| **Offline dev tools** | `scripts/convert_face_mesh.py`, `bench/` | Face-mesh release-asset production (maintainer-only; users get the model via `download-models`) and the Python 3 bench harness (dev only, not runtime) |
| **Electron UI** | [ui/README.md](ui/README.md) | Broadcast 2.3.0 frameless desktop UI and system tray (Bun-only) |
| **Benchmark Suite** | [bench/README.md](bench/README.md) | Unified 7-suite Baseline vs Python vs Rust harness & [full results](bench/RESULTS.md) |

## Upgrading from the Python engine

The Python backend (and its `.venv`) is no longer searched for ONNX Runtime. If you have an NVIDIA GPU and want GPU camera effects (RVM CUDA segmentation), run once:

```bash
nv-broadcast download-models --runtime
```

This downloads the CUDA ONNX Runtime (~1–2 GB) into the provisioned runtime directory. Until then, GPU hosts fall back to the pure-Rust `fast_portrait` matte and `doctor` / `status` / `start` / the UI will tell you to run that command. Machines without an NVIDIA GPU are unaffected.

## Quick Start

### 1. Build the native Rust binaries (recommended default)

```bash
cd rust
cargo build --release -p nvb-cli -p nvb-daemon -p nvb-camera-worker
cd ..
```

`./nv-broadcast` uses the Rust binaries when built. The runtime is Rust-only — no Python interpreter, venv, or `requirements.txt` is needed. (If `NVB_ENGINE=python` is still set in your environment, the launcher prints one line saying the Python engine was removed and continues with Rust.)

### 2. Optional GPU AI runtime & neural models

For ONNX Runtime CUDA shared libraries (`libonnxruntime.so*`) and `rvm_mobilenetv3_fp32.onnx`. Discovery order at runtime: `$ORT_DYLIB_PATH`, the provisioned runtime dir (`nvb-cli download-models --runtime`, see `rust/crates/nvb-core/src/runtime_wheels.rs`), `$LD_LIBRARY_PATH`, `ldconfig`, then system library dirs — no Python venv is searched at runtime:

```bash
./install-deps.sh --models
```

The optional `face_landmarks_with_iris.onnx` face-mesh model (eye contact / landmark effects, with a skin-tracker fallback when absent) is downloaded and SHA-256-verified by the same `download-models` flow; the release asset itself is produced by maintainers with `scripts/convert_face_mesh.py`. The optional `face_detection_yunet_2023mar.onnx` YuNet detector (from `opencv/opencv_zoo`, pinned by commit and SHA-256) seeds face tracking on real backgrounds and is fetched by the same flow.

### 3. Electron desktop UI dependencies (Bun only)

Install [Bun](https://bun.sh), then install UI dependencies (never use `npm`, `yarn`, or `pnpm`):

```bash
cd ui && bun install && cd ..
```

### 4. Virtual webcam (`v4l2loopback`)

On Fedora (with RPM Fusion Free):

```bash
sudo dnf install -y akmod-v4l2loopback v4l2loopback v4l-utils
echo 'v4l2loopback' | sudo tee /etc/modules-load.d/v4l2loopback.conf
echo 'options v4l2loopback devices=1 video_nr=10 card_label="NVIDIA Broadcast Camera" exclusive_caps=1' | sudo tee /etc/modprobe.d/98-v4l2loopback.conf
sudo modprobe -r v4l2loopback 2>/dev/null || true
sudo modprobe v4l2loopback
```

### 5. Enable always-on user service (optional)

```bash
mkdir -p ~/.local/bin ~/.config/systemd/user
ln -sf "$(pwd)/nv-broadcast" ~/.local/bin/nv-broadcast
cp nv-broadcast.service ~/.config/systemd/user/nv-broadcast.service
systemctl --user daemon-reload
systemctl --user enable --now nv-broadcast.service
```

Only one daemon runs per user session: `nvb-daemon` takes an exclusive lock on `$XDG_RUNTIME_DIR/nv-broadcast/daemon.lock` (falling back to the `daemon.json` directory) and a second instance exits with status 75, printing the running daemon's URL. The unit sets `RestartPreventExitStatus=75` so `Restart=on-failure` does not loop. Temp daemons with their own `XDG_RUNTIME_DIR` (bench, e2e) are separate sessions for locking purposes.

### 6. CLI & Offline Screen-Recording Usage

```bash
./nv-broadcast gui
./nv-broadcast doctor
./nv-broadcast status
./nv-broadcast devices

# Clean noisy voice in a screen recording (lossless video stream-copy + RNNoise audio)
./nv-broadcast process-file recording.mp4 -o recording_clean.mp4 --no-video

# Clean both voice and active video effects
./nv-broadcast process-file recording.mp4 -o recording_fx.mp4

# Rust-only: NVB_ENGINE=python now just prints a notice and continues with Rust
NVB_ENGINE=python ./nv-broadcast status
```

## Running Tests & Benchmarks

```bash
# Rust workspace tests & Clippy
(cd rust && cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings)

# Bench-harness & CI-script tests (Python 3 needed only for the optional bench harness)
python3 -m unittest discover -s tests -p 'test_*.py' -v

# UI Bun tests
bun test ./tests/*.test.js

# Fast CI-safe benchmark comparison
python3 bench/run_suite.py --targets baseline,python,rust --suites all --profile quick --rust-release
```

## CI/CD

- **CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)):** Runs the Python bench-harness tests, Bun syntax & unit tests, Bun-only lockfile enforcement, `bash -n` + `shellcheck`, `ffmpeg`-backed Rust workspace tests, Clippy `-D warnings`, release builds, benchmark contract smoke checks (Python target replays the frozen reference), and uploads Linux x86_64 binaries.
- **CD ([.github/workflows/release.yml](.github/workflows/release.yml)):** Triggered on `v*` tags (or manual `workflow_dispatch`); re-verifies all gates, builds `--locked --release` binaries, packages `nv-broadcast-<tag>-linux-x86_64.tar.gz` + `SHA256SUMS.txt`, and publishes a GitHub Release.

## License

MIT
