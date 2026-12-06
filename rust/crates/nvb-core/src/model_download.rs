//! SHA-256-verified model downloads.
//!
//! Streams to `<file>.part`, verifies the digest, then atomically renames.
//! A mismatching download is never installed. Messages follow
//! `nv_broadcast/models.py::download_model`.

use crate::models::{compute_file_sha256, find_model_spec, ModelSpec};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Per-operation (connect / read) timeout, as in Python's `urlopen(timeout=45)`.
pub const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(45);

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// True when `path` is an installed copy of `spec` (hash-checked when pinned).
fn is_installed(spec: &ModelSpec, path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.len() <= 1024 {
        return false;
    }
    match spec.expected_sha256 {
        Some(want) => compute_file_sha256(path).is_ok_and(|got| got.eq_ignore_ascii_case(want)),
        None => true,
    }
}

/// Download `spec` into `dir`, verifying SHA-256. Returns the final path.
pub fn download_model(
    spec: &ModelSpec,
    dir: &Path,
    progress: &dyn Fn(u64, Option<u64>),
) -> Result<PathBuf, String> {
    download_from_url(spec, spec.url, dir, progress, DOWNLOAD_TIMEOUT)
}

pub(crate) fn download_from_url(
    spec: &ModelSpec,
    url: &str,
    dir: &Path,
    progress: &dyn Fn(u64, Option<u64>),
    timeout: Duration,
) -> Result<PathBuf, String> {
    fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let dest = dir.join(spec.filename);
    let part = dir.join(format!("{}.part", spec.filename));
    let result = fetch_to_part(spec, url, &part, progress, timeout)
        .and_then(|()| fs::rename(&part, &dest).map_err(|e| format!("install {}: {e}", spec.key)));
    if let Err(e) = result {
        let _ = fs::remove_file(&part);
        return Err(e);
    }
    Ok(dest)
}

fn fetch_to_part(
    spec: &ModelSpec,
    url: &str,
    part: &Path,
    progress: &dyn Fn(u64, Option<u64>),
    timeout: Duration,
) -> Result<(), String> {
    if spec.expected_sha256.is_none() {
        return Err(format!(
            "refusing to download {} without a pinned SHA-256",
            spec.key
        ));
    }
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(timeout)
        .timeout_read(timeout)
        .timeout_write(timeout)
        .user_agent("nv-broadcast-linux/2.3")
        .build();
    let resp = agent.get(url).call().map_err(|e| e.to_string())?;
    let total = resp
        .header("Content-Length")
        .and_then(|v| v.parse::<u64>().ok());
    let mut reader = resp.into_reader();
    let mut out = File::create(part).map_err(|e| format!("create {}: {e}", part.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    let mut done = 0u64;
    progress(0, total);
    loop {
        let n = reader.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        done += n as u64;
        progress(done, total);
    }
    out.flush().map_err(|e| e.to_string())?;
    drop(out);
    if let Some(want) = spec.expected_sha256 {
        let got = hex(&hasher.finalize());
        if !got.eq_ignore_ascii_case(want) {
            return Err(format!(
                "SHA-256 mismatch for {} (expected {want}, got {got})",
                spec.key
            ));
        }
    }
    Ok(())
}

/// Large wheels can stall briefly; this is a per-read timeout, not a total one.
const RUNTIME_TIMEOUT: Duration = Duration::from_secs(120);

/// Download and verify one runtime wheel, then extract only its shared libraries:
/// ONNX Runtime into `<ort_dir>/lib`, CUDA/cuDNN into `<ort_dir>/cuda`.
pub fn install_runtime_wheel(
    spec: &ModelSpec,
    url: &str,
    ort_dir: &Path,
    progress: &dyn Fn(u64, Option<u64>),
) -> Result<(), String> {
    let marker = ort_dir.join(format!(".installed-{}", spec.key));
    if fs::read_to_string(&marker).is_ok_and(|v| Some(v.trim()) == spec.expected_sha256) {
        return Ok(());
    }
    let wheel = download_from_url(spec, url, ort_dir, progress, RUNTIME_TIMEOUT)?;
    let (pattern, sub) = if spec.key == "onnxruntime_gpu" {
        ("onnxruntime/capi/*.so*", "lib")
    } else {
        ("nvidia/*/lib/*.so*", "cuda")
    };
    let dest = ort_dir.join(sub);
    fs::create_dir_all(&dest).map_err(|e| e.to_string())?;
    // -j drops the archive's directory structure; -o overwrites older copies.
    let status = std::process::Command::new("unzip")
        .args(["-q", "-o", "-j"])
        .arg(&wheel)
        .arg(pattern)
        .arg("-d")
        .arg(&dest)
        .status()
        .map_err(|e| format!("unzip unavailable: {e}"));
    let _ = fs::remove_file(&wheel);
    if !status?.success() {
        return Err(format!(
            "could not extract libraries from {}",
            spec.filename
        ));
    }
    fs::write(&marker, spec.expected_sha256.unwrap_or_default()).map_err(|e| e.to_string())
}

/// Python `download_model` semantics: `(ok, message)`.
pub fn ensure_model(key: &str, dir: &Path, progress: &dyn Fn(u64, Option<u64>)) -> (bool, String) {
    let Some(spec) = find_model_spec(key) else {
        return (false, format!("Unknown model key: {key}"));
    };
    ensure_spec(spec, spec.url, dir, progress, DOWNLOAD_TIMEOUT)
}

pub(crate) fn ensure_spec(
    spec: &ModelSpec,
    url: &str,
    dir: &Path,
    progress: &dyn Fn(u64, Option<u64>),
    timeout: Duration,
) -> (bool, String) {
    let dest = dir.join(spec.filename);
    if is_installed(spec, &dest) {
        return (
            true,
            format!("{} already installed at {}", spec.key, dest.display()),
        );
    }
    match download_from_url(spec, url, dir, progress, timeout) {
        Ok(p) => (true, format!("Downloaded {} to {}", spec.key, p.display())),
        Err(e) => (false, format!("Failed to download {}: {e}", spec.key)),
    }
}

/// Overall success for a download run: every *required* entry succeeded.
/// Optional registry entries (e.g. `face_landmarks_with_iris`) may fail
/// without failing the run; keys not in the model registry (runtime
/// wheels) always count as required.
pub fn all_required_succeeded(results: &[(&str, bool, String)]) -> bool {
    results
        .iter()
        .all(|(key, ok, _)| *ok || find_model_spec(key).is_some_and(|s| s.optional))
}

/// Python `ensure_models()`: every registry key in order.
pub fn ensure_all_models(
    dir: &Path,
    progress: &dyn Fn(&str, u64, Option<u64>),
) -> Vec<(&'static str, bool, String)> {
    crate::models::MODEL_REGISTRY
        .iter()
        .map(|s| {
            let (ok, msg) = ensure_model(s.key, dir, &|d, t| progress(s.key, d, t));
            (s.key, ok, msg)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::thread;

    fn tempdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("nvb_dl_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn sha(data: &[u8]) -> &'static str {
        Box::leak(hex(&Sha256::digest(data)).into_boxed_str())
    }

    fn spec(data: &[u8]) -> ModelSpec {
        ModelSpec {
            key: "t",
            filename: "t.bin",
            url: "",
            purpose: "",
            size_mb: 0.0,
            expected_sha256: Some(sha(data)),
            optional: false,
        }
    }

    /// Serve `body` for `n` requests; returns base URL.
    fn serve(body: Vec<u8>, n: usize) -> String {
        let srv = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let url = format!("http://{}/m", srv.server_addr().to_ip().unwrap());
        thread::spawn(move || {
            for _ in 0..n {
                let Ok(rq) = srv.recv() else { return };
                let _ = rq.respond(tiny_http::Response::from_data(body.clone()));
            }
        });
        url
    }

    fn payload() -> Vec<u8> {
        (0..200_000u32).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn correct_hash_installs_atomically() {
        let data = payload();
        let dir = tempdir("ok");
        let url = serve(data.clone(), 1);
        let s = spec(&data);
        let last = Cell::new((0, None));
        let p =
            download_from_url(&s, &url, &dir, &|d, t| last.set((d, t)), DOWNLOAD_TIMEOUT).unwrap();
        assert_eq!(fs::read(&p).unwrap(), data);
        assert!(!dir.join("t.bin.part").exists());
        assert_eq!(last.get().0, data.len() as u64);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn wrong_hash_is_refused_and_leaves_nothing() {
        let data = payload();
        let dir = tempdir("bad");
        let url = serve(data.clone(), 1);
        let s = spec(b"something else");
        let e = download_from_url(&s, &url, &dir, &|_, _| {}, DOWNLOAD_TIMEOUT).unwrap_err();
        assert!(e.contains("SHA-256 mismatch"), "{e}");
        assert!(!dir.join("t.bin").exists());
        assert!(!dir.join("t.bin.part").exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn existing_good_file_is_not_redownloaded() {
        let data = payload();
        let dir = tempdir("have");
        fs::write(dir.join("t.bin"), &data).unwrap();
        let s = spec(&data);
        // Unroutable URL: any fetch attempt would fail.
        let (ok, msg) = ensure_spec(
            &s,
            "http://127.0.0.1:1/x",
            &dir,
            &|_, _| {},
            DOWNLOAD_TIMEOUT,
        );
        assert!(ok, "{msg}");
        assert!(msg.starts_with("t already installed at "), "{msg}");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn mismatched_existing_file_is_replaced_and_failure_keeps_it_absent_of_part() {
        let data = payload();
        let dir = tempdir("repl");
        fs::write(dir.join("t.bin"), vec![7u8; 4096]).unwrap();
        let url = serve(data.clone(), 1);
        let s = spec(&data);
        let (ok, msg) = ensure_spec(&s, &url, &dir, &|_, _| {}, DOWNLOAD_TIMEOUT);
        assert!(ok, "{msg}");
        assert!(msg.starts_with("Downloaded t to "), "{msg}");
        assert_eq!(fs::read(dir.join("t.bin")).unwrap(), data);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn http_error_and_unknown_key_report_failure() {
        let dir = tempdir("err");
        let (ok, msg) = ensure_spec(
            &spec(b"x"),
            "http://127.0.0.1:1/x",
            &dir,
            &|_, _| {},
            Duration::from_secs(2),
        );
        assert!(!ok);
        assert!(msg.starts_with("Failed to download t: "), "{msg}");
        assert!(!dir.join("t.bin.part").exists());
        assert_eq!(
            ensure_model("nope", &dir, &|_, _| {}),
            (false, "Unknown model key: nope".to_string())
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn runtime_wheel_extracts_only_libraries_and_checks_hash() {
        let src = tempdir("rt_src");
        fs::create_dir_all(src.join("onnxruntime/capi")).unwrap();
        fs::write(src.join("onnxruntime/capi/libonnxruntime.so.1"), b"elf").unwrap();
        fs::write(src.join("onnxruntime/capi/helper.py"), b"py").unwrap();
        let ok = std::process::Command::new("zip")
            .current_dir(&src)
            .args(["-q", "-r", "w.whl", "onnxruntime"])
            .status()
            .unwrap()
            .success();
        assert!(ok);
        let data = fs::read(src.join("w.whl")).unwrap();
        let base = &crate::runtime_wheels::RUNTIME_WHEELS[0];

        let bad = ModelSpec {
            filename: "w.whl",
            expected_sha256: Some(sha(b"something else")),
            ..*base
        };
        let dir = tempdir("rt_bad");
        let url = serve(data.clone(), 1);
        assert!(install_runtime_wheel(&bad, &url, &dir, &|_, _| {}).is_err());
        assert!(!dir.join("lib").exists());

        let good = ModelSpec {
            filename: "w.whl",
            expected_sha256: Some(sha(&data)),
            ..*base
        };
        let url = serve(data, 1);
        install_runtime_wheel(&good, &url, &dir, &|_, _| {}).unwrap();
        assert_eq!(
            fs::read(dir.join("lib/libonnxruntime.so.1")).unwrap(),
            b"elf"
        );
        assert!(!dir.join("lib/helper.py").exists());
        // Second run is a no-op (no server needed).
        install_runtime_wheel(&good, "http://127.0.0.1:1/x", &dir, &|_, _| {}).unwrap();
        for d in [dir, src] {
            let _ = fs::remove_dir_all(d);
        }
    }

    fn face_spec_with_hash_of(data: &[u8]) -> ModelSpec {
        let mut s = *crate::models::find_model_spec("face_landmarks_with_iris")
            .expect("face_landmarks_with_iris registered");
        s.expected_sha256 = Some(sha(data));
        s
    }

    #[test]
    fn face_mesh_good_hash_installs_under_registry_filename() {
        let data = payload();
        let dir = tempdir("face_ok");
        let url = serve(data.clone(), 1);
        let s = face_spec_with_hash_of(&data);
        let p = download_from_url(&s, &url, &dir, &|_, _| {}, DOWNLOAD_TIMEOUT).unwrap();
        assert_eq!(p, dir.join("face_landmarks_with_iris.onnx"));
        assert_eq!(fs::read(&p).unwrap(), data);
        assert!(!dir.join("face_landmarks_with_iris.onnx.part").exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn face_mesh_bad_hash_is_rejected_and_not_left_behind() {
        let data = payload();
        let dir = tempdir("face_bad");
        let url = serve(data.clone(), 1);
        let s = face_spec_with_hash_of(b"not the face mesh");
        let e = download_from_url(&s, &url, &dir, &|_, _| {}, DOWNLOAD_TIMEOUT).unwrap_err();
        assert!(e.contains("SHA-256 mismatch"), "{e}");
        assert!(!dir.join("face_landmarks_with_iris.onnx").exists());
        assert!(!dir.join("face_landmarks_with_iris.onnx.part").exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn face_mesh_already_installed_is_skipped() {
        let data = payload();
        let dir = tempdir("face_have");
        fs::write(dir.join("face_landmarks_with_iris.onnx"), &data).unwrap();
        let s = face_spec_with_hash_of(&data);
        let (ok, msg) = ensure_spec(
            &s,
            "http://127.0.0.1:1/x",
            &dir,
            &|_, _| {},
            DOWNLOAD_TIMEOUT,
        );
        assert!(ok, "{msg}");
        assert!(
            msg.starts_with("face_landmarks_with_iris already installed at "),
            "{msg}"
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn optional_face_mesh_failure_does_not_fail_required_run() {
        let ok_run: Vec<(&str, bool, String)> = vec![
            ("rvm_mobilenetv3", true, "ok".into()),
            ("face_landmarks_with_iris", false, "404".into()),
        ];
        assert!(all_required_succeeded(&ok_run));
        let bad_run: Vec<(&str, bool, String)> = vec![
            ("rvm_mobilenetv3", false, "404".into()),
            ("face_landmarks_with_iris", false, "404".into()),
        ];
        assert!(!all_required_succeeded(&bad_run));
        // Runtime-wheel keys are not in the model registry: always required.
        let wheel_run: Vec<(&str, bool, String)> = vec![("onnxruntime_gpu", false, "boom".into())];
        assert!(!all_required_succeeded(&wheel_run));
    }

    #[test]
    fn every_runtime_wheel_is_pinned() {
        for w in crate::runtime_wheels::RUNTIME_WHEELS {
            assert_eq!(w.expected_sha256.map(str::len), Some(64), "{}", w.key);
        }
    }
}
