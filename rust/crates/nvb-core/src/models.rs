//! Neural model registry, XDG path resolution, and SHA-256 verification.
//!
//! Port of `nv_broadcast/models.py` with added SHA-256 integrity checking.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub key: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub purpose: &'static str,
    pub size_mb: f64,
    pub expected_sha256: Option<&'static str>,
    /// Optional models (only used by specific effects) may fail to download
    /// without failing the whole `download-models` run.
    pub optional: bool,
}

pub const MODEL_REGISTRY: &[ModelSpec] = &[
    ModelSpec {
        key: "rvm_mobilenetv3",
        filename: "rvm_mobilenetv3_fp32.onnx",
        url: "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
        purpose: "Recurrent neural video matting (CUDA/CPU) for Background Blur/Replace/Remove & Key Light",
        size_mb: 14.4,
        expected_sha256: Some("88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828"),
        optional: false,
    },
    ModelSpec {
        key: "selfie_segmenter",
        filename: "selfie_segmenter.tflite",
        url: "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
        purpose: "MediaPipe fast portrait segmentation fallback",
        size_mb: 0.25,
        expected_sha256: Some("191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b"),
        optional: false,
    },
    ModelSpec {
        key: "face_landmarker",
        filename: "face_landmarker.task",
        url: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        purpose: "MediaPipe 478-point face & iris landmarker for Auto Frame, Eye Contact, Key Light & Vignette",
        size_mb: 3.6,
        expected_sha256: Some("64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
        optional: false,
    },
    ModelSpec {
        key: "face_landmarks_with_iris",
        filename: "face_landmarks_with_iris.onnx",
        url: "https://github.com/jeevan4476/broadcast/releases/download/models-v1/face_landmarks_with_iris.onnx",
        purpose: "ONNX face mesh + iris landmarker for Eye Contact and landmark-based face effects (optional; skin-tracker fallback otherwise)",
        size_mb: 4.9,
        expected_sha256: Some("9b656c6301b484b103e522ae70acb1443f9818f3c65fdb51265c83711fde09be"),
        optional: true,
    },
    ModelSpec {
        key: "face_detection_yunet",
        filename: "face_detection_yunet_2023mar.onnx",
        url: "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        purpose: "YuNet face detector seeding the face-mesh ROI on real backgrounds (optional; skin-cluster fallback otherwise)",
        size_mb: 0.22,
        expected_sha256: Some("8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
        optional: true,
    },
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatus {
    pub path: String,
    pub installed: bool,
    pub size_bytes: u64,
    pub purpose: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256_verified: Option<bool>,
    /// True only for optional registry entries (additive; required models
    /// keep their previous serialized shape).
    #[serde(default, skip_serializing_if = "is_false")]
    pub optional: bool,
}

fn is_false(v: &bool) -> bool {
    !*v
}

pub fn find_model_spec(key: &str) -> Option<&'static ModelSpec> {
    MODEL_REGISTRY.iter().find(|spec| spec.key == key)
}

pub fn models_dir() -> PathBuf {
    let base = env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            home.join(".local").join("share")
        });
    base.join("nv-broadcast").join("models")
}

/// Provisioned ONNX Runtime directory (`<data>/nv-broadcast/ort`, with `lib/` inside).
pub fn ort_dir() -> PathBuf {
    models_dir()
        .parent()
        .map_or_else(|| PathBuf::from("ort"), |p| p.join("ort"))
}

pub fn model_path(key: &str) -> Option<PathBuf> {
    find_model_spec(key).map(|spec| models_dir().join(spec.filename))
}

/// Compute lowercase hexadecimal SHA-256 digest of a file on disk.
pub fn compute_file_sha256(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

/// Verify a file against an expected lowercase hex SHA-256 digest.
pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> io::Result<bool> {
    let actual = compute_file_sha256(path)?;
    Ok(actual.eq_ignore_ascii_case(expected_hex.trim()))
}

pub fn get_models_status_in(dir: &Path, include_hash: bool) -> BTreeMap<String, ModelStatus> {
    let mut out = BTreeMap::new();
    for spec in MODEL_REGISTRY {
        let path = dir.join(spec.filename);
        let meta = fs::metadata(&path).ok();
        let size_bytes = meta.as_ref().filter(|m| m.is_file()).map_or(0, |m| m.len());
        let installed = size_bytes > 1024;
        let sha256 = if installed && include_hash {
            compute_file_sha256(&path).ok()
        } else {
            None
        };
        let sha256_verified = match (&sha256, spec.expected_sha256) {
            (Some(actual), Some(expected)) => Some(actual.eq_ignore_ascii_case(expected)),
            _ => None,
        };
        out.insert(
            spec.key.to_string(),
            ModelStatus {
                path: path.to_string_lossy().into_owned(),
                installed,
                size_bytes: if installed { size_bytes } else { 0 },
                purpose: spec.purpose.to_string(),
                sha256,
                sha256_verified,
                optional: spec.optional,
            },
        );
    }
    out
}

pub fn get_models_status() -> BTreeMap<String, ModelStatus> {
    get_models_status_in(&models_dir(), false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn every_registry_entry_pins_a_sha256() {
        for spec in MODEL_REGISTRY {
            let h = spec
                .expected_sha256
                .unwrap_or_else(|| panic!("{} unpinned", spec.key));
            assert_eq!(h.len(), 64, "{}", spec.key);
            assert!(h
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
        }
    }

    #[test]
    fn face_landmarks_with_iris_is_registered_as_optional() {
        let spec = find_model_spec("face_landmarks_with_iris").expect("face mesh spec");
        assert_eq!(spec.filename, "face_landmarks_with_iris.onnx");
        assert_eq!(
            spec.url,
            "https://github.com/jeevan4476/broadcast/releases/download/models-v1/face_landmarks_with_iris.onnx"
        );
        assert_eq!(
            spec.expected_sha256,
            Some("9b656c6301b484b103e522ae70acb1443f9818f3c65fdb51265c83711fde09be")
        );
        assert!(spec.optional, "face mesh must not fail download-models");
        for other in MODEL_REGISTRY
            .iter()
            .filter(|s| s.key != spec.key && s.key != "face_detection_yunet")
        {
            assert!(!other.optional, "{} stays required", other.key);
        }
    }

    #[test]
    fn face_detection_yunet_is_registered_as_optional_and_pinned() {
        let spec = find_model_spec("face_detection_yunet").expect("yunet spec");
        assert_eq!(spec.filename, "face_detection_yunet_2023mar.onnx");
        assert_eq!(
            spec.url,
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        );
        assert_eq!(
            spec.expected_sha256,
            Some("8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4")
        );
        assert!(spec.optional, "yunet must not fail download-models");
    }

    #[test]
    fn sha256_verification_and_registry_status() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("nvb_models_test_{nonce}"));
        fs::create_dir_all(&dir).unwrap();

        let sample_path = dir.join("selfie_segmenter.tflite");
        let payload = vec![b'A'; 2048];
        fs::write(&sample_path, &payload).unwrap();

        let digest = compute_file_sha256(&sample_path).unwrap();
        assert_eq!(digest.len(), 64);
        assert!(verify_file_sha256(&sample_path, &digest).unwrap());
        assert!(!verify_file_sha256(&sample_path, "0000").unwrap());

        let status = get_models_status_in(&dir, true);
        assert_eq!(status.len(), 5);
        assert!(status.contains_key("face_landmarks_with_iris"));
        assert!(!status["face_landmarks_with_iris"].installed);
        assert!(status["selfie_segmenter"].installed);
        assert_eq!(status["selfie_segmenter"].size_bytes, 2048);
        assert_eq!(
            status["selfie_segmenter"].sha256.as_deref(),
            Some(digest.as_str())
        );
        assert!(!status["rvm_mobilenetv3"].installed);

        let _ = fs::remove_dir_all(&dir);
    }
}
