//! Hardware, PipeWire, V4L2, and Neural AI environment doctor.
//!
//! Port of `nv_broadcast/doctor.py`.

use crate::devices::{build_devices_payload, probe_capabilities};
use crate::APP_VERSION;
use serde_json::{json, Value};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// How to install the CUDA ONNX Runtime when a GPU is present but no
/// `libonnxruntime.so*` is discoverable (GPU segmentation would otherwise
/// silently fall back to the pure-Rust `fast_portrait` matte). Single shared
/// text used by doctor, daemon telemetry, camera worker, and CLI.
pub const CUDA_RUNTIME_HINT: &str =
    "Run: nv-broadcast download-models --runtime (downloads the CUDA ONNX Runtime, ~1-2 GB)";

/// The hint applies only with an NVIDIA GPU present and no ONNX Runtime found.
pub fn cuda_runtime_hint(gpu_available: bool, ort_found: bool) -> Option<&'static str> {
    if gpu_available && !ort_found {
        Some(CUDA_RUNTIME_HINT)
    } else {
        None
    }
}

/// Pure selection for the doctor `neural_ai_runtime` check from injected probe
/// results: `(ok, detail)`. `segmentation` is `None` when the camera worker
/// probe itself was unavailable.
pub fn neural_ai_runtime_check(
    gpu_available: bool,
    ort_found: bool,
    segmentation: Option<&str>,
) -> (bool, String) {
    let video = match segmentation {
        Some(seg) => format!("{seg} (verified)"),
        None => "not verified (camera worker unavailable)".to_string(),
    };
    let ok = match segmentation {
        None => false,
        Some(seg) => seg == "rvm_cuda" || !gpu_available,
    };
    let mut detail =
        format!("audio: deepfilternet3 (pure Rust, nnnoiseless fallback), segmentation: {video}");
    if let Some(hint) = cuda_runtime_hint(gpu_available, ort_found) {
        detail.push_str(". ");
        detail.push_str(hint);
    }
    (ok, detail)
}

pub const FACE_LANDMARKS_HINT: &str = "Run: nv-broadcast download-models";

/// Pure selection for the doctor face-mesh check: `(status, detail)`.
/// The model is optional (eye contact / landmark effects fall back to the
/// skin tracker), so a missing file is a warning, never a failure.
pub fn face_landmarks_check(installed: bool) -> (&'static str, String) {
    if installed {
        (
            "ok",
            "face_landmarks_with_iris.onnx installed (eye contact / face mesh available)"
                .to_string(),
        )
    } else {
        (
            "warn",
            format!(
                "face_landmarks_with_iris.onnx missing (eye contact uses the skin-tracker fallback). {FACE_LANDMARKS_HINT}"
            ),
        )
    }
}

/// Ask the camera worker which backends really load (it is the only process that links
/// ONNX Runtime). `None` if it is missing, fails or takes over 30 s.
fn probe_camera_worker() -> Option<Value> {
    let worker = std::env::current_exe()
        .ok()?
        .with_file_name("nvb-camera-worker");
    let mut child = Command::new(worker)
        .arg("probe")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + Duration::from_secs(30);
    while child.try_wait().ok()?.is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    // The report is a few hundred bytes, far below the pipe buffer.
    serde_json::from_reader(child.stdout.take()?).ok()
}

pub fn run_doctor() -> Value {
    let caps = probe_capabilities();
    let devs = build_devices_payload(false);
    let mut checks: Vec<Value> = Vec::new();
    let mut next_steps: Vec<String> = Vec::new();

    let gpu = &caps["gpu"];
    if gpu["available"].as_bool().unwrap_or(false) {
        checks.push(json!({
            "name": "nvidia_gpu",
            "status": "ok",
            "detail": format!(
                "{} (driver {}, {} MiB VRAM, CC {})",
                gpu["name"].as_str().unwrap_or("NVIDIA GPU"),
                gpu["driver_version"].as_str().unwrap_or(""),
                gpu["vram_mib"].as_u64().unwrap_or(0),
                gpu["compute_capability"].as_str().unwrap_or(""),
            ),
        }));
    } else {
        checks.push(json!({
            "name": "nvidia_gpu",
            "status": "warn",
            "detail": "No NVIDIA GPU detected via nvidia-smi",
        }));
    }

    let pw_ver = caps["pipewire_version"].as_str().unwrap_or("");
    let has_pactl = caps["has_pactl"].as_bool().unwrap_or(false);
    let has_pw_cat = caps["has_pw_cat"].as_bool().unwrap_or(false);
    if !pw_ver.is_empty() && has_pactl && has_pw_cat {
        checks.push(json!({
            "name": "pipewire_audio",
            "status": "ok",
            "detail": format!("PipeWire {pw_ver} ready (pure-Rust DeepFilterNet3 + RNNoise active)"),
        }));
    } else {
        checks.push(json!({
            "name": "pipewire_audio",
            "status": "fail",
            "detail": "PipeWire / pactl / pw-cat missing",
        }));
    }

    let n_mics = devs.microphones.len();
    let n_spks = devs.speakers.len();
    checks.push(json!({
        "name": "audio_devices",
        "status": if n_mics > 0 { "ok" } else { "warn" },
        "detail": format!("{n_mics} microphone(s), {n_spks} speaker output(s)"),
    }));

    if let Some(first_cam) = devs.cameras.first() {
        checks.push(json!({
            "name": "physical_camera",
            "status": "ok",
            "detail": format!(
                "{} ({})",
                first_cam["path"].as_str().unwrap_or("/dev/video0"),
                first_cam["card"].as_str().unwrap_or("webcam"),
            ),
        }));
    } else {
        checks.push(json!({
            "name": "physical_camera",
            "status": "warn",
            "detail": "No physical V4L2 camera detected",
        }));
    }

    let lb_loaded = caps["v4l2loopback_loaded"].as_bool().unwrap_or(false);
    let has_lb_mod = caps["has_v4l2loopback_module"].as_bool().unwrap_or(false);
    if lb_loaded && !devs.loopback_cameras.is_empty() {
        let paths: Vec<&str> = devs
            .loopback_cameras
            .iter()
            .filter_map(|c| c["path"].as_str())
            .collect();
        checks.push(json!({
            "name": "virtual_camera",
            "status": "ok",
            "detail": format!("v4l2loopback active at {}", paths.join(", ")),
        }));
    } else if has_lb_mod {
        checks.push(json!({
            "name": "virtual_camera",
            "status": "warn",
            "detail": "v4l2loopback installed but not loaded",
        }));
        next_steps.push("Load virtual camera: sudo modprobe v4l2loopback devices=1 video_nr=10 card_label=\"NVIDIA Broadcast Camera\" exclusive_caps=1".to_string());
    } else {
        checks.push(json!({
            "name": "virtual_camera",
            "status": "warn",
            "detail": "v4l2loopback kernel module not installed",
        }));
    }

    let probe = probe_camera_worker();
    let gpu_available = gpu["available"].as_bool().unwrap_or(false);
    let ort_found = probe.as_ref().is_some_and(|p| {
        p["onnxruntime"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty())
    });
    let segmentation = probe
        .as_ref()
        .map(|p| p["segmentation"].as_str().unwrap_or("fast_portrait"));
    let (ok, detail) = neural_ai_runtime_check(gpu_available, ort_found, segmentation);
    if let Some(hint) = cuda_runtime_hint(gpu_available, ort_found) {
        next_steps.push(format!("GPU effects unavailable: {hint}"));
    }
    checks.push(json!({
        "name": "neural_ai_runtime",
        "status": if ok { "ok" } else { "warn" },
        "detail": detail,
    }));

    let models_status = crate::models::get_models_status_in(&crate::models::models_dir(), false);
    let face_installed = models_status
        .get("face_landmarks_with_iris")
        .is_some_and(|s| s.installed);
    let yunet_installed = models_status
        .get("face_detection_yunet")
        .is_some_and(|s| s.installed);
    let (face_status, mut face_detail) = face_landmarks_check(face_installed);
    let face_status = if yunet_installed {
        face_status
    } else {
        face_detail
            .push_str("; face_detection_yunet_2023mar.onnx missing (skin-cluster seed fallback)");
        "warn"
    };
    if !face_installed {
        next_steps.push(format!(
            "Face mesh model missing (optional): {FACE_LANDMARKS_HINT}"
        ));
    }
    if !yunet_installed {
        next_steps.push(format!(
            "YuNet face detector missing (optional): {FACE_LANDMARKS_HINT}"
        ));
    }
    checks.push(json!({
        "name": "face_landmarks",
        "status": face_status,
        "detail": face_detail,
    }));

    json!({
        "engine": "rust",
        "version": APP_VERSION,
        "capabilities": caps,
        "audio_devices": {
            "microphones": devs.microphones,
            "speakers": devs.speakers,
        },
        "cameras": devs.cameras,
        "loopback_cameras": devs.loopback_cameras,
        "checks": checks,
        "next_steps": next_steps,
    })
}

pub fn format_doctor_text(report: &Value) -> String {
    let mut lines = vec!["=== NVIDIA Broadcast (Linux) Doctor [Rust] ===".to_string()];
    if let Some(checks) = report["checks"].as_array() {
        for chk in checks {
            let status = chk["status"].as_str().unwrap_or("info");
            let badge = match status {
                "ok" => "[OK]  ",
                "warn" => "[WARN]",
                "fail" => "[FAIL]",
                _ => "[INFO]",
            };
            lines.push(format!(
                "  {badge} {}: {}",
                chk["name"].as_str().unwrap_or(""),
                chk["detail"].as_str().unwrap_or(""),
            ));
        }
    }
    if let Some(steps) = report["next_steps"].as_array() {
        if !steps.is_empty() {
            lines.push("\nRecommended next steps:".to_string());
            for step in steps {
                if let Some(s) = step.as_str() {
                    lines.push(format!("  - {s}"));
                }
            }
        }
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_landmarks_check_reports_availability_and_hint() {
        let (status, detail) = face_landmarks_check(true);
        assert_eq!(status, "ok");
        assert!(
            detail.contains("face_landmarks_with_iris.onnx installed"),
            "{detail}"
        );
        let (status, detail) = face_landmarks_check(false);
        assert_eq!(status, "warn");
        assert!(
            detail.contains("face_landmarks_with_iris.onnx missing"),
            "{detail}"
        );
        assert!(detail.contains("nv-broadcast download-models"), "{detail}");
    }

    #[test]
    fn gpu_without_ort_gets_download_hint() {
        assert_eq!(
            cuda_runtime_hint(true, false),
            Some("Run: nv-broadcast download-models --runtime (downloads the CUDA ONNX Runtime, ~1-2 GB)")
        );
        let (ok, detail) = neural_ai_runtime_check(true, false, Some("fast_portrait"));
        assert!(!ok);
        assert!(detail.contains(CUDA_RUNTIME_HINT), "{detail}");
        assert!(
            detail.contains("segmentation: fast_portrait (verified)"),
            "{detail}"
        );
    }

    #[test]
    fn gpu_with_ort_gets_no_hint() {
        assert_eq!(cuda_runtime_hint(true, true), None);
        let (ok, detail) = neural_ai_runtime_check(true, true, Some("rvm_cuda"));
        assert!(ok);
        assert!(!detail.contains("download-models"), "{detail}");
        let (ok, detail) = neural_ai_runtime_check(true, true, Some("rvm_cpu"));
        assert!(!ok, "non-CUDA segmentation on a GPU host still warns");
        assert!(!detail.contains("download-models"), "{detail}");
    }

    #[test]
    fn no_gpu_keeps_current_message_without_hint() {
        assert_eq!(cuda_runtime_hint(false, false), None);
        let (ok, detail) = neural_ai_runtime_check(false, false, Some("fast_portrait"));
        assert!(ok);
        assert_eq!(
            detail,
            "audio: deepfilternet3 (pure Rust, nnnoiseless fallback), segmentation: fast_portrait (verified)"
        );
    }
}
