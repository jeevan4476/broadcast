# Vendored RNNoise

`vendor/rnnoise/` is a trimmed copy of [xiph/rnnoise](https://github.com/xiph/rnnoise)
(BSD-3-Clause, see `vendor/rnnoise/COPYING`):

| Item | Value |
| --- | --- |
| Source | `main` @ `70f1d256acd4b34a572f999a05c87bf00b67730d` (2025-02-22) |
| Model | `model_version` `0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37` |
| Why `main`, not the `v0.2` tag | `pyrnnoise` 0.4.6 (the retired Python backend that produced the frozen reference) ships `main` with this model. The `v0.2` tag pins an older model (`0b50c45`) whose output differs from `pyrnnoise` (mean probability diff 0.17); `main` + this model matches `pyrnnoise` to < 0.002. |
| Only the files needed to build `librnnoise` are kept | no training/examples/docs |

## Weights

The upstream `rnnoise_data.c` is 78 MB of C float literals. Instead the weights are the
binary blob the upstream tool (`dump_weights_blob`, built from `src/write_weights.c` with
`-DDUMP_BINARY_WEIGHTS`) writes from that file: `vendor/rnnoise/weights_blob.bin`
(15 MB, sha256 `1b99898350e75656c77d068162fea402afe51eff15dc751989b1e9f53b98bf91`),
embedded with `include_bytes!` and loaded via `rnnoise_model_from_buffer`
(`USE_WEIGHTS_FILE`). `vendor/rnnoise/src/rnnoise_data_init.c` is `rnnoise_data.c` with the
weight arrays dropped, keeping only `init_rnnoise()`.

To regenerate: download `rnnoise_data-<model_version>.tar.gz` from
`https://media.xiph.org/rnnoise/models/`, extract `src/rnnoise_data.c`, compile
`gcc -O1 -DDUMP_BINARY_WEIGHTS -Iinclude -Isrc src/write_weights.c -o dump_weights_blob -lm`
and run it (writes `weights_blob.bin`); check the sha256 above.

## Local patch

`src/denoise.c`: `rnnoise_model_from_buffer()` now sets `model->file = NULL`. Upstream
mallocs the struct without initialising it, and `rnnoise_model_free()` then `fclose()`s the
garbage pointer (observed as a segfault in release builds).

## Build

`build.rs` compiles the C with the `cc` crate (no system library). On x86_64 the AVX2 and
SSE4.1 dot-product kernels are separate objects chosen at runtime by CPUID
(`RNN_ENABLE_X86_RTCD`), so the binary still runs on baseline x86-64.

## Golden test

`matches_pyrnnoise_reference_probabilities` in `src/lib.rs` compares against probabilities
from `pyrnnoise`'s `librnnoise.so` on a deterministic signal (200 Hz tone + LCG noise).
Regenerate with ctypes: create the state with `rnnoise_create(None)`, feed the same 16-bit
range `f32` frames, record `rnnoise_process_frame` return values.
