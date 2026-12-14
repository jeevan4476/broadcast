//! Camera routes: `GET /api/camera/stream.mjpeg` live preview, `POST /api/camera/snapshot`.

use std::collections::HashMap;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, HeaderValue};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::{unauthorized, AppState};

const BOUNDARY: &str = "nvbframe";
const SLATE_INTERVAL: Duration = Duration::from_secs(1);

/// Dark "camera off" slate, encoded once on first use.
fn standby_slate() -> &'static Arc<Vec<u8>> {
    static SLATE: OnceLock<Arc<Vec<u8>>> = OnceLock::new();
    SLATE.get_or_init(|| {
        let (w, h) = (640u32, 360u32);
        let rgb = vec![24u8; (w * h * 3) as usize];
        let mut out = Vec::new();
        let _ = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 70).encode(
            &rgb,
            w,
            h,
            image::ExtendedColorType::Rgb8,
        );
        Arc::new(out)
    })
}

fn part(jpeg: &[u8]) -> Bytes {
    let mut v = format!(
        "--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
        jpeg.len()
    )
    .into_bytes();
    v.extend_from_slice(jpeg);
    v.extend_from_slice(b"\r\n");
    Bytes::from(v)
}

pub async fn get_stream_mjpeg(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let mut rx = st.preview.subscribe();
    let mut shutdown_rx = st.shutdown_receiver();
    let (tx, out) = mpsc::channel::<Result<Bytes, Infallible>>(1);
    tokio::spawn(async move {
        loop {
            if *shutdown_rx.borrow() {
                return;
            }
            let current = rx.borrow_and_update().clone();
            let jpeg = current.unwrap_or_else(|| Arc::clone(standby_slate()));
            tokio::select! {
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        return;
                    }
                    continue;
                }
                sent = tx.send(Ok(part(&jpeg))) => {
                    if sent.is_err() {
                        return; // client disconnected
                    }
                }
            }
            // Wait for the next frame; on each 1 s timeout detect a gone client. In standby
            // the timeout also re-sends the slate (loop top).
            loop {
                if *shutdown_rx.borrow() {
                    return;
                }
                tokio::select! {
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            return;
                        }
                    }
                    waited = tokio::time::timeout(SLATE_INTERVAL, rx.changed()) => {
                        match waited {
                            Ok(Err(_)) => return,
                            Ok(Ok(())) => break,
                            Err(_) if tx.is_closed() => return,
                            Err(_) if rx.borrow().is_none() => break,
                            Err(_) => {}
                        }
                    }
                }
            }
        }
    });
    let mut resp = Body::from_stream(ReceiverStream::new(out)).into_response();
    let h = resp.headers_mut();
    h.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("multipart/x-mixed-replace; boundary=nvbframe"),
    );
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

/// `NVB_SNAPSHOT_DIR` if set, else `$HOME/Pictures/NVIDIA Broadcast` (as the Python backend).
pub fn default_snapshot_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("NVB_SNAPSHOT_DIR").filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    home.join("Pictures").join("NVIDIA Broadcast")
}

/// Local wall-clock time as `YYYYmmdd_HHMMSS` (replaces `chrono`, which is
/// flagged unmaintained, RUSTSEC-2026-0543). Falls back to epoch seconds if
/// the C library cannot break the time down.
fn local_timestamp() -> String {
    // SAFETY: `time(NULL)` has no preconditions; `localtime_r` writes only into
    // the zero-initialised `tm` we own and is thread-safe (unlike `localtime`).
    let (secs, tm) = unsafe {
        let secs = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        let ok = !libc::localtime_r(&secs, &mut tm).is_null();
        (secs, ok.then_some(tm))
    };
    match tm {
        Some(tm) => format_stamp(
            i64::from(tm.tm_year) + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec,
        ),
        None => secs.to_string(),
    }
}

fn format_stamp(year: i64, mon: i32, day: i32, hour: i32, min: i32, sec: i32) -> String {
    format!("{year:04}{mon:02}{day:02}_{hour:02}{min:02}{sec:02}")
}

/// Writes `jpeg` to a timestamped file in `dir` (created if missing); returns the path.
fn write_snapshot(dir: &Path, jpeg: &[u8]) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let stamp = local_timestamp();
    let path = dir.join(format!("NBX_Snapshot_{stamp}.jpg"));
    std::fs::write(&path, jpeg)?;
    Ok(path)
}

pub async fn post_snapshot(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let frame = st.preview.borrow().clone();
    let Some(jpeg) = frame else {
        return Json(json!({
            "ok": false,
            "path": "",
            "error": "No camera frame available yet (start the camera first)",
        }))
        .into_response();
    };
    let dir = st.snapshot_dir.clone();
    let res = tokio::task::spawn_blocking(move || write_snapshot(&dir, &jpeg)).await;
    match res {
        Ok(Ok(path)) => Json(json!({
            "ok": true,
            "path": path.to_string_lossy(),
            "error": "",
        }))
        .into_response(),
        Ok(Err(e)) => {
            Json(json!({"ok": false, "path": "", "error": e.to_string()})).into_response()
        }
        Err(e) => Json(json!({"ok": false, "path": "", "error": e.to_string()})).into_response(),
    }
}

/// Resolves `""`/`"auto"` to the first real capture camera (like Python `list_cameras`),
/// falling back to `/dev/video0`.
fn resolve_device(dev: &str) -> String {
    if !dev.is_empty() && dev != "auto" {
        return dev.to_string();
    }
    nvb_core::devices::list_v4l2_sysfs_devices()
        .into_iter()
        .find(|c| c.is_capture && !c.is_metadata && !c.is_loopback)
        .map(|c| c.path)
        .unwrap_or_else(|| "/dev/video0".to_string())
}

pub async fn get_camera_v4l2(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let requested = q.get("device").cloned().unwrap_or_default();
    let res = tokio::task::spawn_blocking(move || {
        let dev = resolve_device(&requested);
        // Python returns an empty list when the device cannot be opened.
        let controls = nvb_video::v4l2_controls::list_controls(&dev).unwrap_or_default();
        (dev, controls)
    })
    .await;
    match res {
        Ok((dev, controls)) => Json(json!({"device": dev, "controls": controls})).into_response(),
        Err(e) => {
            Json(json!({"device": "", "controls": [], "error": e.to_string()})).into_response()
        }
    }
}

/// Python `int(body.get("value", 0))`: accepts numbers (truncated) and numeric strings.
fn body_value(body: &serde_json::Value) -> i64 {
    match body.get("value") {
        Some(serde_json::Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().map(|f| f as i64))
            .unwrap_or(0),
        Some(serde_json::Value::String(s)) => s.trim().parse().unwrap_or(0),
        Some(serde_json::Value::Bool(b)) => i64::from(*b),
        _ => 0,
    }
}

pub async fn post_camera_v4l2(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let dev = body
        .get("device")
        .and_then(|v| v.as_str())
        .unwrap_or("/dev/video0")
        .to_string();
    let ctrl = body
        .get("control")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    let val = body_value(&body);
    let (ctrl2, dev2) = (ctrl.clone(), dev.clone());
    let res = tokio::task::spawn_blocking(move || {
        let dev = resolve_device(&dev2);
        nvb_video::v4l2_controls::set_control_named(&dev, &ctrl2, val)
    })
    .await;
    match res {
        Ok(Ok((name, applied))) => {
            persist_control(&st, &ctrl, val);
            Json(json!({"ok": true, "message": format!("Set {name} = {applied}")})).into_response()
        }
        Ok(Err(msg)) => Json(json!({"ok": false, "message": msg})).into_response(),
        Err(e) => Json(json!({"ok": false, "message": e.to_string()})).into_response(),
    }
}

/// Remembers the requested value under `camera.v4l2_controls[<control as sent>]` (as Python does).
fn persist_control(st: &AppState, ctrl: &str, val: i64) {
    if let Ok(mut cfg) = st.config.write() {
        cfg.camera
            .v4l2_controls
            .insert(ctrl.to_string(), json!(val));
        let _ = cfg.save_to_path(&st.config_path);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn snapshot_stamp_matches_strftime_layout() {
        assert_eq!(super::format_stamp(2026, 12, 7, 9, 5, 3), "20261207_090503");
        let s = super::local_timestamp();
        assert_eq!(s.len(), 15, "{s}");
        assert_eq!(s.as_bytes()[8], b'_');
        assert!(s
            .bytes()
            .enumerate()
            .all(|(i, b)| i == 8 || b.is_ascii_digit()));
    }

    use super::*;
    use crate::{build_router, AppState};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    async fn serve(token: &str) -> (std::net::SocketAddr, Arc<AppState>) {
        let cfg = std::env::temp_dir().join(format!("nvb_cam_route_{}.json", std::process::id()));
        let st = AppState::new(cfg, token.to_string());
        let app = build_router(Arc::clone(&st));
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(l, app).await;
        });
        (addr, st)
    }

    async fn post_snapshot_req(addr: std::net::SocketAddr) -> String {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(b"POST /api/camera/snapshot?token=tok HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut resp = String::new();
        tokio::time::timeout(Duration::from_secs(5), s.read_to_string(&mut resp))
            .await
            .expect("timeout")
            .unwrap();
        resp
    }

    fn json_body(resp: &str) -> serde_json::Value {
        let body = &resp[resp.find("\r\n\r\n").unwrap() + 4..];
        // Tolerate chunked framing: take from first '{' to last '}'.
        let (a, b) = (body.find('{').unwrap(), body.rfind('}').unwrap());
        serde_json::from_str(&body[a..=b]).unwrap()
    }

    #[tokio::test]
    async fn snapshot_reports_error_without_frame_and_writes_file_with_frame() {
        let dir = std::env::temp_dir().join(format!("nvb_snap_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = std::env::temp_dir().join(format!("nvb_snap_cfg_{}.json", std::process::id()));
        let st = AppState::with_snapshot_dir(cfg, "tok".into(), dir.join("nested"));
        let app = build_router(Arc::clone(&st));
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(l, app).await;
        });

        // Unauthorized without token.
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(b"POST /api/camera/snapshot HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).await.unwrap();
        assert!(resp.starts_with("HTTP/1.1 401"), "{resp}");

        // No frame -> ok:false, nothing written.
        let v = json_body(&post_snapshot_req(addr).await);
        assert_eq!(v["ok"], false);
        assert_eq!(v["path"], "");
        assert_eq!(
            v["error"],
            "No camera frame available yet (start the camera first)"
        );
        assert!(!dir.exists());

        // With a frame -> file written with identical bytes.
        let jpeg = b"\xff\xd8FAKE\xff\xd9".to_vec();
        st.preview.send_replace(Some(Arc::new(jpeg.clone())));
        let v = json_body(&post_snapshot_req(addr).await);
        assert_eq!(v["ok"], true, "{v}");
        let path = PathBuf::from(v["path"].as_str().unwrap());
        assert!(path.starts_with(dir.join("nested")));
        let name = path.file_name().unwrap().to_str().unwrap();
        assert!(
            name.starts_with("NBX_Snapshot_") && name.ends_with(".jpg"),
            "{name}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), jpeg);
        let _ = std::fs::remove_dir_all(&dir);
    }

    async fn read_until(s: &mut TcpStream, needle: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        while !buf.windows(needle.len()).any(|w| w == needle) {
            let n = tokio::time::timeout(Duration::from_secs(5), s.read(&mut chunk))
                .await
                .expect("timeout")
                .unwrap();
            assert!(n > 0, "eof before needle");
            buf.extend_from_slice(&chunk[..n]);
        }
        buf
    }

    #[tokio::test]
    async fn mjpeg_stream_serves_live_frame_with_auth() {
        let (addr, st) = serve("tok").await;

        // Unauthorized without token.
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(
            b"GET /api/camera/stream.mjpeg HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        .await
        .unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).await.unwrap();
        assert!(resp.starts_with("HTTP/1.1 401"), "{resp}");

        // Live frame is delivered as the first part.
        st.preview
            .send_replace(Some(Arc::new(b"\xff\xd8FAKE\xff\xd9".to_vec())));
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(b"GET /api/camera/stream.mjpeg?token=tok HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .await
            .unwrap();
        let got = read_until(&mut s, b"\xff\xd9\r\n").await;
        let head_end = got.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let head = String::from_utf8_lossy(&got[..head_end]).to_lowercase();
        assert!(head.starts_with("http/1.1 200"), "{head}");
        assert!(head.contains("content-type: multipart/x-mixed-replace; boundary=nvbframe"));
        let body = &got[head_end..];
        // Chunked transfer framing may precede the part; locate it.
        let want: &[u8] = b"--nvbframe\r\nContent-Type: image/jpeg\r\nContent-Length: 8\r\n\r\n\xff\xd8FAKE\xff\xd9\r\n";
        assert!(body.windows(want.len()).any(|w| w == want));
    }

    #[tokio::test]
    async fn mjpeg_stream_serves_standby_slate_when_camera_off() {
        let (addr, _st) = serve("tok").await;
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(b"GET /api/camera/stream.mjpeg?token=tok HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .await
            .unwrap();
        let got = read_until(&mut s, b"\xff\xd8").await;
        assert!(String::from_utf8_lossy(&got).contains("image/jpeg"));
    }

    #[tokio::test]
    async fn mjpeg_stream_returns_to_slate_after_frame_reset() {
        let (addr, st) = serve("tok").await;
        st.preview
            .send_replace(Some(Arc::new(b"\xff\xd8LIVE\xff\xd9".to_vec())));
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(b"GET /api/camera/stream.mjpeg?token=tok HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .await
            .unwrap();
        let first = read_until(&mut s, b"LIVE\xff\xd9\r\n").await;
        assert!(first.windows(4).any(|w| w == b"LIVE"));
        st.preview.send_replace(None);
        // Slate is a real JPEG (not the fake bytes); expect its JFIF/size header after reset.
        let slate = standby_slate();
        let tail = &slate[slate.len() - 16..];
        let got = read_until(&mut s, tail).await;
        assert!(got.windows(tail.len()).any(|w| w == tail));
    }

    async fn raw(addr: std::net::SocketAddr, req: String) -> String {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(req.as_bytes()).await.unwrap();
        let mut resp = String::new();
        tokio::time::timeout(Duration::from_secs(5), s.read_to_string(&mut resp))
            .await
            .expect("timeout")
            .unwrap();
        resp
    }

    #[tokio::test]
    async fn v4l2_routes_require_auth() {
        let (addr, _st) = serve("tok").await;
        let r = raw(
            addr,
            "GET /api/camera/v4l2 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n".into(),
        )
        .await;
        assert!(r.starts_with("HTTP/1.1 401"), "{r}");
        let r = raw(addr, "POST /api/camera/v4l2 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}".into()).await;
        assert!(r.starts_with("HTTP/1.1 401"), "{r}");
    }

    #[tokio::test]
    async fn v4l2_get_missing_device_returns_empty_controls() {
        let (addr, _st) = serve("tok").await;
        let r = raw(addr, "GET /api/camera/v4l2?token=tok&device=/dev/nvb-nope HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n".into()).await;
        let v = json_body(&r);
        assert_eq!(v["device"], "/dev/nvb-nope");
        assert_eq!(v["controls"], json!([]));
    }

    #[tokio::test]
    async fn v4l2_post_failure_reports_message_and_does_not_persist() {
        let (addr, st) = serve("tok").await;
        let body = r#"{"device":"/dev/nvb-nope","control":"brightness","value":"7"}"#;
        let r = raw(addr, format!("POST /api/camera/v4l2?token=tok HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())).await;
        let v = json_body(&r);
        assert_eq!(v["ok"], false);
        assert!(
            v["message"].as_str().unwrap().contains("/dev/nvb-nope"),
            "{v}"
        );
        assert!(st.config.read().unwrap().camera.v4l2_controls.is_empty());
    }

    #[test]
    fn persist_control_stores_requested_value_by_name() {
        let cfg =
            std::env::temp_dir().join(format!("nvb_v4l2_persist_{}.json", std::process::id()));
        let st = AppState::new(cfg.clone(), "t".into());
        persist_control(&st, "brightness", 12);
        assert_eq!(
            st.config.read().unwrap().camera.v4l2_controls["brightness"],
            json!(12)
        );
        assert!(std::fs::read_to_string(&cfg)
            .unwrap()
            .contains("brightness"));
        let _ = std::fs::remove_file(&cfg);
    }

    #[test]
    fn body_value_follows_python_int_coercion() {
        assert_eq!(body_value(&json!({"value": 5})), 5);
        assert_eq!(body_value(&json!({"value": 5.9})), 5);
        assert_eq!(body_value(&json!({"value": "42"})), 42);
        assert_eq!(body_value(&json!({})), 0);
    }
}
