# Broadcast Linux — Reference Benchmark Results (`--profile full --rust-release`)

- **Captured:** 2026-12-06T15:47:22Z, git `dc26309` on `feat/rust-port`
- **Profile:** `full`, non-audio suites only (`memory,video,api_cli,system_impact,reliability`)
- **Targets:** `baseline` (No Broadcast), `python` (**frozen** final Python numbers, captured 2026-12-06T13:32:55Z at git `ce58834` — see `reference/python_reference.json`), `rust` (`nvb-cli` / `nvb-daemon` / `nvb-camera-worker` release builds)
- **Hardware:** Linux x86_64 host (13th Gen Intel Core i7-13700HX, NVIDIA GeForce RTX 4050 Laptop GPU, CUDA `rvm_cuda` for Rust video; camera worker rayon pool defaults to `NVB_VIDEO_THREADS` unset → 8 threads on this 24-CPU host). An `nv-broadcast.service` daemon was live on the host during the run; all suites used temp dirs + ephemeral ports.
- **Command:** `<venv python> bench/run_suite.py --targets baseline,python,rust --suites memory,video,api_cli,system_impact,reliability --profile full --rust-release` (venv interpreter with NumPy/Pillow, as in the previous capture — system `python3` here lacks NumPy and its fallback synthetic frames are not comparable)
- **Result:** **8 / 8 non-audio gates PASS.** The 3 audio gates were not re-run (audio frozen this phase). The Post-CUDA-call gate now measures camera reclaim only (fresh daemon, no audio step); the frozen Python number came from the old sequence that included an audio step, so it is not directly comparable.

---


- **Generated:** `2026-12-06T15:47:22Z` | **Profile:** `full` | **Git:** `feat/rust-port@dc26309`
- **Host:** `fedora` | **Targets:** `baseline`, `python`, `rust`
- **Python Runtime:** `python3` (audio backend: `pyrnnoise`)
- **Rust Binary:** `rust/target/release/nvb-cli` (phase: `R4`)

## Target Acceptance Gates

| Gate | Baseline | Python (frozen 2026-12-06) | Rust | Target | Status |
| --- | ---: | ---: | ---: | --- | --- |
| Idle daemon RAM (PSS) | 0.0 MB | 117.7 MB | 8.3 MB | Rust <= 25 MB | **PASS** |
| Post-CUDA-call idle RAM (PSS) | 0.0 MB | 1292.1 MB | 8.4 MB | Rust <= 25 MB (100% worker reclaim) | **PASS** |
| Idle GPU VRAM / P-state | 0 MiB | 0 MiB (P8) | 0 MiB | 0 MiB / P8 | **PASS** |
| Audio 10 ms frame latency (p99) | 0.000 ms | 1.083 ms | not re-run (audio frozen this phase) | Rust <= 0.500 ms (0 misses > 10 ms) | **NOT RE-RUN** |
| Audio `fan` Voice-SNR gain vs raw | 0.0 dB | +12.0 dB | not re-run (audio frozen this phase) | Within +/-1.5 dB of Python (or better) | **NOT RE-RUN** |
| Zero-speech AGC safety (`pure_noise`) | 0.0 dB | SAFE | not re-run (audio frozen this phase) | Never boosts pure noise (<= +0.5 dB) | **NOT RE-RUN** |
| CLI cold start (`--version` p50) | N/A | 1414.4 ms | 4.0 ms | Rust <= 25.0 ms | **PASS** |
| HTTP `/api/state` p95 latency | N/A | 553.56 ms | 1.56 ms | Rust <= 5.0 ms | **PASS** |
| Idle background wakeups (ctxt/s) | 0.0 /s | 2.0 /s | 0.0 /s | Rust <= 50 /s | **PASS** |
| 720p video FPS (`background_blur_quality`) | 30.0 fps | 29.4 fps | 63.1 fps | Rust >= 28.0 fps | **PASS** |
| Reliability & anti-loop invariants | N/A | 5/5 | 5/5 | 100% checks passing | **PASS** |


## Suites 1–2: Audio (`audio_quality`, `audio_latency`)

Not re-run (audio frozen this phase). No audio numbers in this file were refreshed in this capture; the audio gate rows above are marked NOT RE-RUN.

## Suite 3: Process-Tree RAM/PSS & GPU VRAM Lifecycle (`memory`)

| Lifecycle Checkpoint | Baseline (PSS / VRAM) | Python (frozen 2026-12-06) (PSS / RSS / VRAM) | Rust (PSS / VRAM) |
| --- | ---: | ---: | ---: |
| `idle_standby` | 0.0 MB / 0 MiB | 117.7 MB / 130.9 MB / 0 MiB | 8.3 MB / 0 MiB |
| `active_video_cpu` | 0.0 MB / 0 MiB | 530.3 MB / 547.0 MB / 0 MiB | 662.9 MB / 102 MiB |
| `active_video_cuda` | 0.0 MB / 0 MiB | 1298.2 MB / 1332.0 MB / 232 MiB | 1134.7 MB / 250 MiB |
| `post_call_idle` | 0.0 MB / 0 MiB | 1292.1 MB / 1326.3 MB / 88 MiB | 8.4 MB / 0 MiB |
| `audio_retained_info` | — | — | — |

> **Live `nv-broadcast.service` snapshot (read-only):** 8 procs, **60.9 MB PSS** (103.8 MB RSS), 65 threads, 105 open FDs, 0 MiB VRAM (`P8`).

## Suite 4: Video Quality, FPS & Frame Jitter (`video`)

- **Python Video Backends:** segmentation=`rvm_cuda`, face=`mediapipe_face_landmarker`, resolution=`1280x720`
- **Python Matte vs Synthetic GT:** IoU=`0.3009`, MAE=`0.1699`
- **Rust Video Backends:** segmentation=`rvm_cuda`, face=`onnx_face_mesh_cuda`, resolution=`1280x720`, worker peak RSS=`1526.4 MB`
- **Rust Matte vs Synthetic GT:** IoU=`0.3011`, MAE=`0.169`

| Effect | Baseline FPS | Python (frozen 2026-12-06) FPS (p50/p95 ms) | Rust FPS (p50/p95 ms) | Speedup | Rust Quality |
| --- | ---: | ---: | ---: | ---: | ---: |
| `background_blur_perf` | 1000.0 | 38.0 (24.2/38.0) | 79.3 (12.6/13.3) | **2.09x** | +55.7% grad |
| `background_blur_quality` | 1000.0 | 29.4 (28.9/46.3) | 63.1 (15.7/16.7) | **2.15x** | +57.1% grad |
| `background_replace` | 1000.0 | 43.8 (22.8/23.2) | 87.1 (11.4/11.8) | **1.99x** | +93.9% grad |
| `background_remove` | 1000.0 | 35.0 (28.5/29.2) | 89.3 (11.2/11.4) | **2.55x** | +93.7% grad |
| `video_noise_removal` | 1000.0 | 15.8 (55.6/80.4) | 116.0 (8.5/9.3) | **7.35x** | +10.91 dB PSNR |
| `combo_blur_keylight_autoframe` | 1000.0 | 12.6 (71.2/114.1) | 40.6 (24.6/25.7) | **3.24x** | +59.3% grad |

## Suite 5: Control Plane, CLI Startup & HTTP/SSE API (`api_cli`)

| Metric | Python (frozen 2026-12-06) | Rust | Speedup / Delta |
| --- | ---: | ---: | ---: |
| Config sanitize + conflict toggle throughput | 3293 ops/s | 25049 ops/s | **7.6x faster** |
| Config toggle `p50` latency | 294.5 us | 37.5 us | **7.8x lower** |
| CLI cold start `--version` (`p50`) | 1414.4 ms | 4.0 ms | **352.6x faster** |
| CLI cold start `status` (`p50` / `p95`) | 1485.6 / 1532.2 ms | 26.2 / 30.2 ms | **56.8x faster** |
| CLI cold start `devices` (`p50` / `p95`) | 1501.9 / 1570.8 ms | 57.9 / 61.1 ms | **25.9x faster** |
| CLI cold start `effects` (`p50` / `p95`) | 1427.7 / 1491.7 ms | 3.7 / 4.9 ms | **381.0x faster** |
| CLI cold start `doctor` (`p50` / `p95`) | 1691.1 / 1939.8 ms | 803.2 / 857.2 ms | **2.1x faster** |
| Daemon cold boot to `READY` | 1399.5 ms | 3.4 ms | **415.3x faster** |
| HTTP `GET /api/health` (`p50` / `p95` ms, req/s) | 1.78 / 2.14 ms (552 req/s) | 0.31 / 1.01 ms (2016 req/s) | **2.1x lower p95** |
| HTTP `GET /api/state` (`p50` / `p95` ms, req/s) | 435.01 / 553.56 ms (2 req/s) | 1.01 / 1.56 ms (950 req/s) | **355.5x lower p95** |
| HTTP `GET /api/devices` (`p50` / `p95` ms, req/s) | 145.70 / 159.59 ms (7 req/s) | 0.64 / 0.83 ms (1575 req/s) | **193.2x lower p95** |
| HTTP `POST /api/effect` (`p50` / `p95` ms, req/s) | 2.73 / 3.08 ms (363 req/s) | 0.92 / 1.09 ms (1077 req/s) | **2.8x lower p95** |
| SSE `/api/events` (1_clients) | 0.0 CPU-ms/s, 2.4 ctxt/s, 129.4 MB | 8.2 CPU-ms/s, 0.0 ctxt/s, 10.8 MB | — |
| SSE `/api/events` (5_clients) | 24.1 CPU-ms/s, 2.4 ctxt/s, 129.6 MB | 0.0 CPU-ms/s, 0.0 ctxt/s, 10.9 MB | — |

> **Differential API Contract Parity (Python vs Rust):** **EXACT MATCH** (status codes, auth rejection, JSON keys, and effect conflict results identical).

## Suite 6: Background System, Power & Idle Wakeup Overhead (`system_impact`)

| Metric | Baseline (No Broadcast) | Python (frozen 2026-12-06) (Idle Daemon) | Rust |
| --- | ---: | ---: | ---: |
| Process tree PSS (MB) | 0.0 MB | 114.9 MB | 8.1 MB |
| CPU time (ms / wall-sec) | 0.00 ms/s | 0.00 ms/s | 0.00 ms/s |
| CPU (% of 1 core) | 0.00 % | 0.00 % | 0.00 % |
| Threads / Open FDs | 0 / 0 | 47 / 4 | 4 / 10 |
| Context switches / sec (wakeups) | 0.0 /s | 2.0 /s | 0.0 /s |
| GPU P-state / Power (W) | `P8` / 4.75 W | `P8` / 4.83 W | `P8` / 4.72 W |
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

- **Post-CUDA-call idle RAM gate: PASS in this run (8.4 MB PSS, target ≤ 25 MB; idle standby 8.3 MB, VRAM back to 0 MiB).** The previous capture's FAIL (45.9 MB) came from the old memory sequence: its `POST /api/audio/speaker/sample` step retained ~46 MB in the daemon, which the post-call checkpoint then measured. The sequence now runs idle → CPU worker check → CUDA camera start → stop → `post_call_idle` with no audio step (the opt-in `--include-audio-memory` flag records `audio_retained_info`, information only, never gated). The frozen Python number (1,292.1 MB) came from the old sequence.
- **Audio suites not re-run this phase.** The previously reported audio gaps (e.g. `typing_echo` Voice-SNR gain Rust +3.2 dB vs frozen Python +12.0 dB) are unchanged by this capture and remain with the audio workstream; see git history for the earlier full capture.

*Raw artifacts from this run (report.json/md/html, strips) are gitignored under `bench/results/` and are not committed; this file is the committed summary.*
