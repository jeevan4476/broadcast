# Broadcast Linux — Reference Benchmark Results (`--profile full --rust-release`)

- **Captured:** 2026-12-14T05:27:15Z, git `ba9fa08` on `feat/rust-port`
- **Profile:** `full`, all seven suites, with the opt-in audio-memory probe (`--include-audio-memory`)
- **Targets:** `baseline` (No Broadcast), `python` (**frozen** final Python numbers, captured 2026-12-06T13:32:55Z at git `ce58834` — see `reference/python_reference.json`), `rust` (`nvb-cli` / `nvb-daemon` / `nvb-camera-worker` release builds)
- **Hardware:** Linux x86_64 host (13th Gen Intel Core i7-13700HX, NVIDIA GeForce RTX 4050 Laptop GPU, CUDA `rvm_cuda` for Rust video). An `nv-broadcast.service` daemon was live on the host during the run; all suites used temp dirs + ephemeral ports.
- **Command:** `python3 bench/run_suite.py --targets baseline,python,rust --suites all --profile full --rust-release --include-audio-memory`
- **Result:** **11 / 11 gates PASS**, including the three audio gates that the 2026-12-06 capture left "not re-run". The Post-CUDA-call gate measures camera reclaim only (fresh daemon, no audio step) in the default sequence; the frozen Python number came from the old sequence that included an audio step, so it is not directly comparable.

---

## Target Acceptance Gates

| Gate | Baseline | Python (frozen 2026-12-06) | Rust | Target | Status |
| --- | ---: | ---: | ---: | --- | --- |
| Idle daemon RAM (PSS) | 0.0 MB | 117.7 MB | 8.1 MB | Rust <= 25 MB | **PASS** |
| Post-CUDA-call idle RAM (PSS) | 0.0 MB | 1292.1 MB | 3.8 MB | Rust <= 25 MB (100% worker reclaim) | **PASS** |
| Idle GPU VRAM / P-state | 0 MiB | 0 MiB (P8) | 0 MiB | 0 MiB / P8 | **PASS** |
| Audio 10 ms frame latency (p99) | 0.000 ms | 1.083 ms | 0.283 ms | Rust <= 0.500 ms (0 misses > 10 ms) | **PASS** |
| Audio `fan` Voice-SNR gain vs raw | 0.0 dB | +12.0 dB | +12.1 dB | Within +/-1.5 dB of Python (or better) | **PASS** |
| Zero-speech AGC safety (`pure_noise`) | 0.0 dB | SAFE | SAFE | Never boosts pure noise (<= +0.5 dB) | **PASS** |
| CLI cold start (`--version` p50) | N/A | 1414.4 ms | 3.8 ms | Rust <= 25.0 ms | **PASS** |
| HTTP `/api/state` p95 latency | N/A | 553.56 ms | 1.51 ms | Rust <= 5.0 ms | **PASS** |
| Idle background wakeups (ctxt/s) | 0.0 /s | 2.0 /s | 0.0 /s | Rust <= 50 /s | **PASS** |
| 720p video FPS (`background_blur_quality`) | 30.0 fps | 29.4 fps | 70.6 fps | Rust >= 28.0 fps | **PASS** |
| Reliability & anti-loop invariants | N/A | 5/5 | 5/5 | 100% checks passing | **PASS** |

## Suite 1: Audio Signal Quality & Noise Reduction (`audio_quality`)

| Scenario | Baseline SNR / Voice-SNR | Python (frozen 2026-12-06) Voice-SNR Gain (Sil Atten) | Rust Voice-SNR Gain (Sil Atten) | Python (frozen 2026-12-06) vs Rust Parity |
| --- | ---: | ---: | ---: | ---: |
| `fan` | 3.8 dB / 7.5 dB | +12.0 dB (+9.9 dB) | +12.1 dB (+13.6 dB) | Δvoice-SNR +0.15 dB (metric) |
| `typing` | 14.3 dB / 17.4 dB | +4.2 dB (+0.2 dB) | +2.7 dB (+3.1 dB) | Δvoice-SNR -1.47 dB (metric) |
| `echo` | 5.5 dB / 22.8 dB | +4.0 dB (+2.1 dB) | +6.2 dB (+8.3 dB) | Δvoice-SNR +2.28 dB (metric) |
| `fan_echo` | 1.6 dB / 8.4 dB | +17.4 dB (+17.7 dB) | +23.8 dB (+26.9 dB) | Δvoice-SNR +6.40 dB (metric) |
| `pure_noise` | RMS -26.1 dB | -20.2 dB (SAFE) | -17.5 dB (SAFE) | Δvoice-SNR -2.65 dB (metric) |
| `studio_voice_warm` | 1.6 dB / 8.4 dB | +16.0 dB (+15.2 dB) | +9.3 dB (+11.9 dB) | Δvoice-SNR -6.75 dB (metric) |
| `typing_echo` | 5.0 dB / 17.2 dB | +12.0 dB (+10.3 dB) | +6.3 dB (+8.1 dB) | Δvoice-SNR -5.71 dB (metric) |
| `studio_voice_bright` | 3.8 dB / 7.5 dB | +16.9 dB (+17.1 dB) | +12.3 dB (+13.6 dB) | Δvoice-SNR -4.61 dB (metric) |
| `studio_voice_full` | 3.8 dB / 7.5 dB | +16.1 dB (+14.9 dB) | +12.0 dB (+13.4 dB) | Δvoice-SNR -4.10 dB (metric) |

> **Rust `nvb-audio` peak RSS during WAV processing:** `11.57 MB` (`nnnoiseless`)

## Suite 2: Real-Time Audio Latency & Jitter (`audio_latency`, 10 ms budget)

| Workload | Metric | Baseline | Python (frozen 2026-12-06) | Rust |
| --- | --- | ---: | ---: | ---: |
| `noise_removal` | p50 / p99 / max (us) | 0.3 / 0.4 / 9.1 | 990.1 / 1082.8 / 1371.9 | 116.5 / 282.9 / 721.9 |
| `noise_removal` | RTF (1x CPU%) | 0.0001 (0.01%) | 0.0998 (9.98%) | 0.0123 (1.23%) |
| `noise_removal` | Misses >2ms / >10ms | 0 / 0 | 0 / 0 | 0 / 0 |
| `room_echo_removal` | p50 / p99 / max (us) | 0.3 / 0.4 / 9.1 | 1446.4 / 1920.8 / 3761.7 | 129.7 / 155.3 / 676.7 |
| `room_echo_removal` | RTF (1x CPU%) | 0.0001 (0.01%) | 0.1462 (14.62%) | 0.0130 (1.30%) |
| `room_echo_removal` | Misses >2ms / >10ms | 0 / 0 | 68 / 0 | 0 / 0 |
| `studio_voice` | p50 / p99 / max (us) | 0.3 / 0.4 / 9.1 | 1490.9 / 1637.9 / 20685.0 | 120.3 / 220.5 / 308.5 |
| `studio_voice` | RTF (1x CPU%) | 0.0001 (0.01%) | 0.1488 (14.88%) | 0.0126 (1.26%) |
| `studio_voice` | Misses >2ms / >10ms | 0 / 0 | 4 / 1 | 0 / 0 |

### Phase R0 Live Primitive: 480-sample PCM16 <-> Float + RMS (`pcm_primitive`)

| Target | p50 (us) | p95 (us) | p99 (us) | max (us) | Total Wall (ms) | Speedup vs Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `python` | 352.39 | 360.85 | 366.78 | 409.69 | 3531.15 | **1.0x** |
| `rust` | 2.57 | 2.59 | 2.64 | 7.66 | 26.41 | **137.1x** |

## Suite 3: Process-Tree RAM/PSS & GPU VRAM Lifecycle (`memory`)

| Lifecycle Checkpoint | Baseline (PSS / VRAM) | Python (frozen 2026-12-06) (PSS / RSS / VRAM) | Rust (PSS / VRAM) |
| --- | ---: | ---: | ---: |
| `idle_standby` | 0.0 MB / 0 MiB | 117.7 MB / 130.9 MB / 0 MiB | 8.1 MB / 0 MiB |
| `active_video_cpu` | 0.0 MB / 0 MiB | 530.3 MB / 547.0 MB / 0 MiB | 500.5 MB / 0 MiB |
| `active_video_cuda` | 0.0 MB / 0 MiB | 1298.2 MB / 1332.0 MB / 232 MiB | 1107.2 MB / 262 MiB |
| `post_call_idle` | 0.0 MB / 0 MiB | 1292.1 MB / 1326.3 MB / 88 MiB | 3.8 MB / 0 MiB |
| `audio_retained_info` | 0.0 MB / 0 MiB | — | 3.0 MB / 0 MiB |

> **Live `nv-broadcast.service` snapshot (read-only):** 8 procs, **60.9 MB PSS** (103.8 MB RSS), 65 threads, 105 open FDs, 0 MiB VRAM (`P8`).

## Suite 4: Video Quality, FPS & Frame Jitter (`video`)

- **Python Video Backends:** segmentation=`rvm_cuda`, face=`mediapipe_face_landmarker`, resolution=`1280x720`
- **Python Matte vs Synthetic GT:** IoU=`0.3009`, MAE=`0.1699`
- **Rust Video Backends:** segmentation=`rvm_cuda`, face=`onnx_face_mesh_cuda`, resolution=`1280x720`, worker peak RSS=`1544.0 MB`
- **Rust Matte vs Synthetic GT:** IoU=`0.3011`, MAE=`0.169`

| Effect | Baseline FPS | Python (frozen 2026-12-06) FPS (p50/p95 ms) | Rust FPS (p50/p95 ms) | Speedup | Rust Quality |
| --- | ---: | ---: | ---: | ---: | ---: |
| `background_blur_perf` | 1000.0 | 38.0 (24.2/38.0) | 95.2 (10.4/11.3) | **2.51x** | +55.7% grad |
| `background_blur_quality` | 1000.0 | 29.4 (28.9/46.3) | 70.6 (13.8/14.6) | **2.40x** | +57.1% grad |
| `background_replace` | 1000.0 | 43.8 (22.8/23.2) | 92.7 (10.7/11.3) | **2.12x** | +93.9% grad |
| `background_remove` | 1000.0 | 35.0 (28.5/29.2) | 91.4 (11.0/11.5) | **2.61x** | +93.7% grad |
| `video_noise_removal` | 1000.0 | 15.8 (55.6/80.4) | 115.7 (8.6/9.1) | **7.34x** | +10.91 dB PSNR |
| `combo_blur_keylight_autoframe` | 1000.0 | 12.6 (71.2/114.1) | 45.6 (21.7/23.9) | **3.64x** | +58.8% grad |

## Suite 5: Control Plane, CLI Startup & HTTP/SSE API (`api_cli`)

| Metric | Python (frozen 2026-12-06) | Rust | Speedup / Delta |
| --- | ---: | ---: | ---: |
| Config sanitize + conflict toggle throughput | 3293 ops/s | 19385 ops/s | **5.9x faster** |
| Config toggle `p50` latency | 294.5 us | 49.6 us | **5.9x lower** |
| CLI cold start `--version` (`p50`) | 1414.4 ms | 3.8 ms | **374.2x faster** |
| CLI cold start `status` (`p50` / `p95`) | 1485.6 / 1532.2 ms | 35.4 / 39.7 ms | **41.9x faster** |
| CLI cold start `devices` (`p50` / `p95`) | 1501.9 / 1570.8 ms | 79.1 / 82.4 ms | **19.0x faster** |
| CLI cold start `effects` (`p50` / `p95`) | 1427.7 / 1491.7 ms | 4.5 / 5.1 ms | **320.8x faster** |
| CLI cold start `doctor` (`p50` / `p95`) | 1691.1 / 1939.8 ms | 927.6 / 937.0 ms | **1.8x faster** |
| Daemon cold boot to `READY` | 1399.5 ms | 22.6 ms | **62.0x faster** |
| HTTP `GET /api/health` (`p50` / `p95` ms, req/s) | 1.78 / 2.14 ms (552 req/s) | 0.55 / 0.93 ms (1796 req/s) | **2.3x lower p95** |
| HTTP `GET /api/state` (`p50` / `p95` ms, req/s) | 435.01 / 553.56 ms (2 req/s) | 1.06 / 1.51 ms (890 req/s) | **365.6x lower p95** |
| HTTP `GET /api/devices` (`p50` / `p95` ms, req/s) | 145.70 / 159.59 ms (7 req/s) | 0.80 / 0.98 ms (1284 req/s) | **163.5x lower p95** |
| HTTP `POST /api/effect` (`p50` / `p95` ms, req/s) | 2.73 / 3.08 ms (363 req/s) | 0.93 / 1.20 ms (1059 req/s) | **2.6x lower p95** |
| SSE `/api/events` (1_clients) | 0.0 CPU-ms/s, 2.4 ctxt/s, 129.4 MB | 8.2 CPU-ms/s, 0.0 ctxt/s, 10.3 MB | — |
| SSE `/api/events` (5_clients) | 24.1 CPU-ms/s, 2.4 ctxt/s, 129.6 MB | 8.1 CPU-ms/s, 0.0 ctxt/s, 10.5 MB | — |

> **Differential API Contract Parity (Python vs Rust):** **EXACT MATCH** (status codes, auth rejection, JSON keys, and effect conflict results identical).

## Suite 6: Background System, Power & Idle Wakeup Overhead (`system_impact`)

| Metric | Baseline (No Broadcast) | Python (frozen 2026-12-06) (Idle Daemon) | Rust |
| --- | ---: | ---: | ---: |
| Process tree PSS (MB) | 0.0 MB | 114.9 MB | 7.7 MB |
| CPU time (ms / wall-sec) | 0.00 ms/s | 0.00 ms/s | 0.00 ms/s |
| CPU (% of 1 core) | 0.00 % | 0.00 % | 0.00 % |
| Threads / Open FDs | 0 / 0 | 47 / 4 | 4 / 11 |
| Context switches / sec (wakeups) | 0.0 /s | 2.0 /s | 0.0 /s |
| GPU P-state / Power (W) | `P0` / 590.01 W | `P8` / 4.83 W | `P8` / 2.08 W |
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

- **`typing_echo` Voice-SNR gain: Rust +6.3 dB vs frozen Python +12.0 dB** (was +3.2 dB). The Python chain was re-run locally from git history to confirm the reference; the remaining gap is isolated to the RNNoise stage on reverberant input (`nnnoiseless` embeds an older net than the `pyrnnoise` the Python chain used), not the surrounding DSP. The opt-in `--backend rnnoise_c` (vendored RNNoise 0.2 over C FFI, same net as `pyrnnoise`) scores **+9.8 dB** with the NR-only stage at parity; the rest is AGC2 shaping. The product default backend (DeepFilterNet3) scores +20.3 dB on the same clip. Details and ablations in [docs/audit-2026-12.md](../docs/audit-2026-12.md).
- **`studio_voice_*` rows trail Python by 4–7 dB by design:** the Python chain forced the echo pass on with Studio Voice; the Rust chain deliberately does not (forcing it in the bench config gives +18.7 to +20.8 dB).
- **`audio_retained_info` (opt-in, informational):** 3.0 MB after `/api/audio/speaker/sample` (was 33.3 MB before `reclaim_idle_memory()`; the retained memory was file-backed `.rodata`/text from the embedded model, not heap).
- Face lock-rate is not part of this harness and was not measured in this capture.

*Raw artifacts from this run (report.json/md/html, strips) are gitignored under `bench/results/` and are not committed; this file is the committed summary.*
