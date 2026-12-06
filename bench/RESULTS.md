# Broadcast Linux — Reference Benchmark Results (`--profile full --rust-release`)

- **Captured:** 2026-12-06T14:20:59Z, git `a8ae227` on `feat/rust-port`
- **Profile:** `full` (10,000 audio frames per workload, 720p30 RTX CUDA video, 5-state memory/VRAM lifecycle with post-CUDA reclaim, live HTTP/SSE load, 15s idle system impact, and fault-injection chaos matrix)
- **Targets:** `baseline` (No Broadcast), `python` (**frozen** final Python numbers, captured 2026-12-06T13:32:55Z at git `ce58834` — see `reference/python_reference.json`), `rust` (`nvb-cli` / `nvb-daemon` / `nvb-camera-worker` release builds)
- **Hardware:** Linux x86_64 host (13th Gen Intel Core i7-13700HX, NVIDIA GeForce RTX 4050 Laptop GPU, CUDA `rvm_cuda` for Rust video), PipeWire audio. An `nv-broadcast.service` daemon was live on the host during the run; all suites used temp dirs + ephemeral ports.
- **Command:** `ORT_DYLIB_PATH=<onnxruntime capi>/libonnxruntime.so LD_LIBRARY_PATH=<capi>:<nvidia cuda/cudnn/cublas libs> /home/.../.venv/bin/python bench/run_suite.py --targets baseline,python,rust --suites all --profile full --rust-release`
  - Ruling: the full-profile run used the venv Python (NumPy) as the harness interpreter, not system `python3`. System `python3` here has no NumPy, so `bench/metrics/audio_metrics.py` falls back to a different pure-Python corpus synthesis than the one the frozen Python reference was captured with (verified: fan input RMS -21.0 dB (system) vs -20.8 dB (venv), and the fallback corpus flipped the audio gates). With the NumPy corpus the inputs are identical to the frozen run and the Rust-vs-frozen-Python gates are comparable. A system-`python3` quick smoke (`api_cli,reliability`) was verified in the bench-harness task. ORT env vars were exported so the Rust worker used the CUDA backend (`rvm_cuda`) comparable to the frozen Python backend; without ORT discoverable it falls back to `fast_portrait`.
- **Result:** **10 / 11 gates PASS.** The failing gate is reported honestly below — thresholds were not tuned.

---


- **Generated:** `2026-12-06T14:20:59Z` | **Profile:** `full` | **Git:** `feat/rust-port@a8ae227`
- **Host:** `fedora` | **Targets:** `baseline`, `python`, `rust`
- **Python Runtime:** `python3` (audio backend: `pyrnnoise`)
- **Rust Binary:** `rust/target/release/nvb-cli` (phase: `R4`)

## Target Acceptance Gates

| Gate | Baseline | Python (frozen 2026-12-06) | Rust | Target | Status |
| --- | ---: | ---: | ---: | --- | --- |
| Idle daemon RAM (PSS) | 0.0 MB | 117.7 MB | 8.0 MB | Rust <= 25 MB | **PASS** |
| Post-CUDA-call idle RAM (PSS) | 0.0 MB | 1292.1 MB | 45.9 MB | Rust <= 25 MB (100% worker reclaim) | **FAIL** |
| Idle GPU VRAM / P-state | 0 MiB | 0 MiB (P8) | 0 MiB | 0 MiB / P8 | **PASS** |
| Audio 10 ms frame latency (p99) | 0.000 ms | 1.083 ms | 0.102 ms | Rust <= 0.500 ms (0 misses > 10 ms) | **PASS** |
| Audio `fan` Voice-SNR gain vs raw | 0.0 dB | +12.0 dB | +12.1 dB | Within +/-1.5 dB of Python (or better) | **PASS** |
| Zero-speech AGC safety (`pure_noise`) | 0.0 dB | SAFE | SAFE | Never boosts pure noise (<= +0.5 dB) | **PASS** |
| CLI cold start (`--version` p50) | N/A | 1414.4 ms | 3.3 ms | Rust <= 25.0 ms | **PASS** |
| HTTP `/api/state` p95 latency | N/A | 553.56 ms | 1.88 ms | Rust <= 5.0 ms | **PASS** |
| Idle background wakeups (ctxt/s) | 0.0 /s | 2.0 /s | 0.0 /s | Rust <= 50 /s | **PASS** |
| 720p video FPS (`background_blur_quality`) | 30.0 fps | 29.4 fps | 60.2 fps | Rust >= 28.0 fps | **PASS** |
| Reliability & anti-loop invariants | N/A | 5/5 | 5/5 | 100% checks passing | **PASS** |

## Suite 1: Audio Signal Quality & Noise Reduction (`audio_quality`)

| Scenario | Baseline SNR / Voice-SNR | Python (frozen 2026-12-06) Voice-SNR Gain (Sil Atten) | Rust Voice-SNR Gain (Sil Atten) | Python (frozen 2026-12-06) vs Rust Parity |
| --- | ---: | ---: | ---: | ---: |
| `fan` | 3.8 dB / 7.5 dB | +12.0 dB (+9.9 dB) | +12.1 dB (+13.6 dB) | Δvoice-SNR +0.19 dB (metric) |
| `typing` | 14.3 dB / 17.4 dB | +4.2 dB (+0.2 dB) | +3.4 dB (+3.8 dB) | Δvoice-SNR -0.81 dB (metric) |
| `echo` | 5.5 dB / 22.8 dB | +4.0 dB (+2.1 dB) | +1.0 dB (+2.7 dB) | Δvoice-SNR -2.98 dB (metric) |
| `fan_echo` | 1.6 dB / 8.4 dB | +17.4 dB (+17.7 dB) | +20.1 dB (+22.8 dB) | Δvoice-SNR +2.71 dB (metric) |
| `pure_noise` | RMS -26.1 dB | -20.2 dB (SAFE) | -13.0 dB (SAFE) | Δvoice-SNR -7.21 dB (metric) |
| `studio_voice_warm` | 1.6 dB / 8.4 dB | +16.0 dB (+15.2 dB) | +9.3 dB (+11.8 dB) | Δvoice-SNR -6.76 dB (metric) |
| `typing_echo` | 5.0 dB / 17.2 dB | +12.0 dB (+10.3 dB) | +3.2 dB (+4.9 dB) | Δvoice-SNR -8.79 dB (metric) |
| `studio_voice_bright` | 3.8 dB / 7.5 dB | +16.9 dB (+17.1 dB) | +12.3 dB (+13.6 dB) | Δvoice-SNR -4.57 dB (metric) |
| `studio_voice_full` | 3.8 dB / 7.5 dB | +16.1 dB (+14.9 dB) | +12.1 dB (+13.4 dB) | Δvoice-SNR -4.05 dB (metric) |

> **Rust `nvb-audio` peak RSS during WAV processing:** `11.41 MB` (`nnnoiseless`)

## Suite 2: Real-Time Audio Latency & Jitter (`audio_latency`, 10 ms budget)

| Workload | Metric | Baseline | Python (frozen 2026-12-06) | Rust |
| --- | --- | ---: | ---: | ---: |
| `noise_removal` | p50 / p99 / max (us) | 0.3 / 0.4 / 16.5 | 990.1 / 1082.8 / 1371.9 | 63.4 / 102.4 / 713.7 |
| `noise_removal` | RTF (1x CPU%) | 0.0000 (0.00%) | 0.0998 (9.98%) | 0.0065 (0.65%) |
| `noise_removal` | Misses >2ms / >10ms | 0 / 0 | 0 / 0 | 0 / 0 |
| `room_echo_removal` | p50 / p99 / max (us) | 0.3 / 0.4 / 16.5 | 1446.4 / 1920.8 / 3761.7 | 67.9 / 88.5 / 238.4 |
| `room_echo_removal` | RTF (1x CPU%) | 0.0000 (0.00%) | 0.1462 (14.62%) | 0.0068 (0.68%) |
| `room_echo_removal` | Misses >2ms / >10ms | 0 / 0 | 68 / 0 | 0 / 0 |
| `studio_voice` | p50 / p99 / max (us) | 0.3 / 0.4 / 16.5 | 1490.9 / 1637.9 / 20685.0 | 60.4 / 76.0 / 108.2 |
| `studio_voice` | RTF (1x CPU%) | 0.0000 (0.00%) | 0.1488 (14.88%) | 0.0061 (0.60%) |
| `studio_voice` | Misses >2ms / >10ms | 0 / 0 | 4 / 1 | 0 / 0 |

### Phase R0 Live Primitive: 480-sample PCM16 <-> Float + RMS (`pcm_primitive`)

| Target | p50 (us) | p95 (us) | p99 (us) | max (us) | Total Wall (ms) | Speedup vs Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `python` | 352.39 | 360.85 | 366.78 | 409.69 | 3531.15 | **1.0x** |
| `rust` | 1.40 | 1.55 | 1.56 | 12.99 | 14.39 | **251.7x** |

## Suite 3: Process-Tree RAM/PSS & GPU VRAM Lifecycle (`memory`)

| Lifecycle Checkpoint | Baseline (PSS / VRAM) | Python (frozen 2026-12-06) (PSS / RSS / VRAM) | Rust (PSS / VRAM) |
| --- | ---: | ---: | ---: |
| `idle_standby` | 0.0 MB / 0 MiB | 117.7 MB / 130.9 MB / 0 MiB | 8.0 MB / 0 MiB |
| `active_audio_call` | 0.0 MB / 0 MiB | 124.8 MB / 136.9 MB / 0 MiB | 45.9 MB / 0 MiB |
| `active_video_cpu` | 0.0 MB / 0 MiB | 530.3 MB / 547.0 MB / 0 MiB | 647.0 MB / 102 MiB |
| `active_video_cuda` | 0.0 MB / 0 MiB | 1298.2 MB / 1332.0 MB / 232 MiB | 1194.9 MB / 250 MiB |
| `post_call_idle` | 0.0 MB / 0 MiB | 1292.1 MB / 1326.3 MB / 88 MiB | 45.9 MB / 0 MiB |

> **Live `nv-broadcast.service` snapshot (read-only):** 8 procs, **60.9 MB PSS** (103.8 MB RSS), 65 threads, 105 open FDs, 0 MiB VRAM (`P8`).

## Suite 4: Video Quality, FPS & Frame Jitter (`video`)

- **Python Video Backends:** segmentation=`rvm_cuda`, face=`mediapipe_face_landmarker`, resolution=`1280x720`
- **Python Matte vs Synthetic GT:** IoU=`0.3009`, MAE=`0.1699`
- **Rust Video Backends:** segmentation=`rvm_cuda`, face=`onnx_face_mesh_cuda`, resolution=`1280x720`, worker peak RSS=`1557.9 MB`
- **Rust Matte vs Synthetic GT:** IoU=`0.3011`, MAE=`0.169`

| Effect | Baseline FPS | Python (frozen 2026-12-06) FPS (p50/p95 ms) | Rust FPS (p50/p95 ms) | Speedup | Rust Quality |
| --- | ---: | ---: | ---: | ---: | ---: |
| `background_blur_perf` | 1000.0 | 38.0 (24.2/38.0) | 85.6 (10.8/17.4) | **2.25x** | +55.7% grad |
| `background_blur_quality` | 1000.0 | 29.4 (28.9/46.3) | 60.2 (15.8/21.5) | **2.05x** | +57.1% grad |
| `background_replace` | 1000.0 | 43.8 (22.8/23.2) | 78.4 (12.7/16.7) | **1.79x** | +93.9% grad |
| `background_remove` | 1000.0 | 35.0 (28.5/29.2) | 76.8 (13.0/17.0) | **2.20x** | +93.7% grad |
| `video_noise_removal` | 1000.0 | 15.8 (55.6/80.4) | 150.4 (7.5/9.8) | **9.54x** | +10.91 dB PSNR |
| `combo_blur_keylight_autoframe` | 1000.0 | 12.6 (71.2/114.1) | 44.1 (21.3/31.6) | **3.51x** | +59.3% grad |

## Suite 5: Control Plane, CLI Startup & HTTP/SSE API (`api_cli`)

| Metric | Python (frozen 2026-12-06) | Rust | Speedup / Delta |
| --- | ---: | ---: | ---: |
| Config sanitize + conflict toggle throughput | 3293 ops/s | 53783 ops/s | **16.3x faster** |
| Config toggle `p50` latency | 294.5 us | 17.9 us | **16.5x lower** |
| CLI cold start `--version` (`p50`) | 1414.4 ms | 3.3 ms | **434.9x faster** |
| CLI cold start `status` (`p50` / `p95`) | 1485.6 / 1532.2 ms | 42.6 / 58.9 ms | **34.9x faster** |
| CLI cold start `devices` (`p50` / `p95`) | 1501.9 / 1570.8 ms | 95.5 / 117.4 ms | **15.7x faster** |
| CLI cold start `effects` (`p50` / `p95`) | 1427.7 / 1491.7 ms | 7.6 / 9.7 ms | **188.3x faster** |
| CLI cold start `doctor` (`p50` / `p95`) | 1691.1 / 1939.8 ms | 690.8 / 775.3 ms | **2.4x faster** |
| Daemon cold boot to `READY` | 1399.5 ms | 14.9 ms | **94.2x faster** |
| HTTP `GET /api/health` (`p50` / `p95` ms, req/s) | 1.78 / 2.14 ms (552 req/s) | 0.20 / 0.87 ms (3059 req/s) | **2.4x lower p95** |
| HTTP `GET /api/state` (`p50` / `p95` ms, req/s) | 435.01 / 553.56 ms (2 req/s) | 0.57 / 1.88 ms (1296 req/s) | **295.1x lower p95** |
| HTTP `GET /api/devices` (`p50` / `p95` ms, req/s) | 145.70 / 159.59 ms (7 req/s) | 1.64 / 1.82 ms (626 req/s) | **87.7x lower p95** |
| HTTP `POST /api/effect` (`p50` / `p95` ms, req/s) | 2.73 / 3.08 ms (363 req/s) | 1.29 / 2.35 ms (709 req/s) | **1.3x lower p95** |
| SSE `/api/events` (1_clients) | 0.0 CPU-ms/s, 2.4 ctxt/s, 129.4 MB | 0.0 CPU-ms/s, 0.0 ctxt/s, 10.3 MB | — |
| SSE `/api/events` (5_clients) | 24.1 CPU-ms/s, 2.4 ctxt/s, 129.6 MB | 16.3 CPU-ms/s, 0.0 ctxt/s, 10.4 MB | — |

> **Differential API Contract Parity (Python vs Rust):** **EXACT MATCH** (status codes, auth rejection, JSON keys, and effect conflict results identical).

## Suite 6: Background System, Power & Idle Wakeup Overhead (`system_impact`)

| Metric | Baseline (No Broadcast) | Python (frozen 2026-12-06) (Idle Daemon) | Rust |
| --- | ---: | ---: | ---: |
| Process tree PSS (MB) | 0.0 MB | 114.9 MB | 7.8 MB |
| CPU time (ms / wall-sec) | 0.00 ms/s | 0.00 ms/s | 0.00 ms/s |
| CPU (% of 1 core) | 0.00 % | 0.00 % | 0.00 % |
| Threads / Open FDs | 0 / 0 | 47 / 4 | 4 / 10 |
| Context switches / sec (wakeups) | 0.0 /s | 2.0 /s | 0.0 /s |
| GPU P-state / Power (W) | `P8` / 4.73 W | `P8` / 4.83 W | `P8` / 4.70 W |
| Process GPU VRAM (MiB) | 0 MiB | 0 MiB | 0 MiB |

## Suite 7: Reliability, Anti-Loop & Recovery Chaos Matrix (`reliability`)

| Check | Baseline | Python (frozen 2026-12-06) | Rust |
| --- | --- | --- | --- |
| `feedback_loop_rejection` | N/A | **PASS** | **PASS** |
| `isolated_stream_properties` | N/A | **PASS** | **PASS** |
| `dropped_link_detection` | N/A | **PASS** | **PASS** |
| `corrupt_config_recovery` | N/A | **PASS** | **PASS** |
| `camera_standby_state_machine` | N/A | **PASS** | **PASS** |


---

## Known gaps / follow-ups

- **Post-CUDA-call idle RAM gate: FAIL.** Rust measured **45.9 MB PSS** after the CUDA worker exited (target ≤ 25 MB; idle standby before any call is 8.0 MB, and GPU VRAM returns to 0 MiB). The frozen Python number is 1,292.1 MB, so Rust is still ~28x lower, but the ≤25 MB gate is not met in this run. The same failure occurred in the 2026-12-06 frozen-reference capture run (46.2 MB), so it is reproducible, not a one-off spike. Follow-up: investigate what the temp daemon retains after the active-audio/video checkpoints in the memory suite (allocator arenas / cached models in the daemon process) and reclaim or avoid retaining it. Threshold unchanged.
- **Audio `typing_echo` gap (report only — no `nvb-audio` changes made).** Rust Voice-SNR gain **+3.2 dB** vs frozen Python **+12.0 dB** (Δ -8.8 dB); silence attenuation +4.9 dB vs +10.3 dB. Other audio scenarios are closer (e.g. `fan` +12.1 vs +12.0 dB PASS, `pure_noise` SAFE on both, though Rust pure-noise attenuation is weaker: -13.0 dB RMS vs Python -20.2 dB). Follow-up belongs to the audio workstream.
- **Audio latency gate passes** (Rust p99 0.102 ms) but the frozen Python p99 in this reference is 1.083 ms (higher than older snapshots); treat cross-snapshot Python latency comparisons cautiously.

*Raw artifacts from this run (report.json/md/html, WAVs, strips) are gitignored under `bench/results/` and are not committed; this file is the committed summary.*
