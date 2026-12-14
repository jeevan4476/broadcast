//! Compiles the vendored RNNoise C sources (no system library required).
//!
//! The model weights are NOT compiled in as C arrays (78 MB of source); they
//! are loaded at runtime from `vendor/rnnoise/weights_blob.bin` (embedded with
//! `include_bytes!`), hence `USE_WEIGHTS_FILE`. On x86_64 the AVX2/SSE4.1 dot
//! products are compiled as separate objects and selected by CPUID at runtime
//! (RNN_ENABLE_X86_RTCD), so the binary still runs on baseline x86-64.

use std::path::Path;

const CORE: &[&str] = &[
    "denoise.c",
    "kiss_fft.c",
    "pitch.c",
    "celt_lpc.c",
    "rnn.c",
    "nnet.c",
    "nnet_default.c",
    "parse_lpcnet_weights.c",
    "rnnoise_tables.c",
    "rnnoise_data_init.c",
];

fn base(root: &Path, x86_rtcd: bool) -> cc::Build {
    let mut b = cc::Build::new();
    b.include(root.join("include"))
        .include(root.join("src"))
        .define("USE_WEIGHTS_FILE", None)
        .warnings(false)
        .extra_warnings(false)
        // Debug builds would otherwise run the network at -O0 (~20x slower),
        // which makes the unit tests and `cargo run` unusably slow.
        .opt_level(3);
    if x86_rtcd {
        b.define("RNN_ENABLE_X86_RTCD", None)
            .define("CPU_INFO_BY_ASM", None);
    }
    b
}

fn main() {
    let root = Path::new("vendor/rnnoise");
    println!("cargo:rerun-if-changed=vendor/rnnoise");
    println!("cargo:rerun-if-changed=build.rs");

    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let x86 = arch == "x86_64";

    let mut core = base(root, x86);
    for f in CORE {
        core.file(root.join("src").join(f));
    }
    if x86 {
        core.file(root.join("src/x86/x86_dnn_map.c"));
        core.file(root.join("src/x86/x86cpu.c"));
    }
    core.compile("nvb_rnnoise_core");

    if x86 {
        base(root, true)
            .flag("-msse4.1")
            .file(root.join("src/x86/nnet_sse4_1.c"))
            .compile("nvb_rnnoise_sse41");
        base(root, true)
            .flag("-mavx")
            .flag("-mfma")
            .flag("-mavx2")
            .file(root.join("src/x86/nnet_avx2.c"))
            .compile("nvb_rnnoise_avx2");
    }
}
