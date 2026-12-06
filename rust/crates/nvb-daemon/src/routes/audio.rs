//! Audio routes: `POST /api/audio/mic/test` (record raw + processed mic clip).

use std::collections::HashMap;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::{unauthorized, AppState};

/// Python: `max(1.0, min(10.0, float(body.get("seconds", 5.0))))`.
pub fn clamp_seconds(body: &Value) -> Option<f32> {
    let secs = match body.get("seconds") {
        None => 5.0,
        Some(v) => v.as_f64().or_else(|| v.as_str()?.trim().parse().ok())?,
    };
    if secs.is_nan() {
        return None;
    }
    Some(secs.clamp(1.0, 10.0) as f32)
}

pub async fn post_mic_test(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    body: Bytes,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let body: Value = if body.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&body).unwrap_or_else(|_| json!({}))
    };
    let fail = |msg: String| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": msg})),
        )
            .into_response()
    };
    let Some(secs) = clamp_seconds(&body) else {
        return fail("invalid 'seconds'".to_string());
    };
    let cfg = match st.config.read() {
        Ok(c) => c.clone(),
        Err(_) => return fail("config lock poisoned".to_string()),
    };
    let dir = nvb_audio::mic_test::default_out_dir();
    let res =
        tokio::task::spawn_blocking(move || nvb_audio::record_mic_test(&cfg, secs, &dir)).await;
    match res {
        Ok(Ok(r)) => {
            let mut v = serde_json::to_value(&r).unwrap_or_else(|_| json!({}));
            if let Some(o) = v.as_object_mut() {
                o.insert("ok".to_string(), Value::Bool(true));
            }
            Json(v).into_response()
        }
        Ok(Err(e)) => fail(e),
        Err(e) => fail(format!("mic test task failed: {e}")),
    }
}

/// `POST /api/audio/install-filter`: picks the best backend (DeepFilter LADSPA,
/// then RNNoise LADSPA, else WebRTC AEC), writes the PipeWire conf, and
/// returns `{"ok": true, "backend", "path"}` (Python parity).
pub async fn post_install_filter(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let fail = |msg: String| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": msg})),
        )
            .into_response()
    };
    let target = match st.config.read() {
        Ok(c) => c.microphone.device.clone(),
        Err(_) => return fail("config lock poisoned".to_string()),
    };
    let dir = st.pw_conf_dir.clone();
    let res = tokio::task::spawn_blocking(move || {
        let (backend, plugin) = nvb_core::pw_filter::detect_filter_backend();
        let conf = nvb_core::pw_filter::render_filter_chain(backend, &target, plugin.as_deref());
        nvb_core::pw_filter::install_filter_chain(&conf, &dir).map(|p| (backend, p))
    })
    .await;
    match res {
        Ok(Ok((backend, path))) => Json(json!({
            "ok": true,
            "backend": backend.as_str(),
            "path": path.to_string_lossy(),
        }))
        .into_response(),
        Ok(Err(e)) => fail(e),
        Err(e) => fail(format!("install task failed: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_router;
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    #[test]
    fn seconds_clamped_like_python() {
        assert_eq!(clamp_seconds(&json!({})), Some(5.0));
        assert_eq!(clamp_seconds(&json!({"seconds": 0.2})), Some(1.0));
        assert_eq!(clamp_seconds(&json!({"seconds": 99})), Some(10.0));
        assert_eq!(clamp_seconds(&json!({"seconds": "2.5"})), Some(2.5));
        assert_eq!(clamp_seconds(&json!({"seconds": "x"})), None);
    }

    #[tokio::test]
    async fn mic_test_requires_auth() {
        let cfg = std::env::temp_dir().join(format!("nvb_mic_route_{}.json", std::process::id()));
        let st = AppState::new(cfg, "tok".to_string());
        let app = build_router(Arc::clone(&st));
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(l, app).await;
        });
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(b"POST /api/audio/mic/test HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut resp = String::new();
        tokio::time::timeout(Duration::from_secs(5), s.read_to_string(&mut resp))
            .await
            .expect("timeout")
            .unwrap();
        assert!(resp.starts_with("HTTP/1.1 401"), "{resp}");
    }

    #[tokio::test]
    async fn install_filter_requires_auth_and_writes_to_injected_dir() {
        let root = std::env::temp_dir().join(format!("nvb_instf_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("pw/conf.d");
        let cfg = root.join("cfg.json");
        let st = AppState::with_pw_conf_dir(cfg, "tok".to_string(), dir.clone());
        let app = build_router(Arc::clone(&st));
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(l, app).await;
        });
        let send = |req: &'static [u8]| async move {
            let mut s = TcpStream::connect(addr).await.unwrap();
            s.write_all(req).await.unwrap();
            let mut resp = String::new();
            tokio::time::timeout(Duration::from_secs(10), s.read_to_string(&mut resp))
                .await
                .expect("timeout")
                .unwrap();
            resp
        };

        let resp = send(b"POST /api/audio/install-filter HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
        assert!(resp.starts_with("HTTP/1.1 401"), "{resp}");
        assert!(!dir.exists());

        let resp = send(b"POST /api/audio/install-filter HTTP/1.1\r\nHost: 127.0.0.1\r\nX-NVB-Token: tok\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
        let (a, b) = (resp.find('{').unwrap(), resp.rfind('}').unwrap());
        let v: Value = serde_json::from_str(&resp[a..=b]).unwrap();
        assert_eq!(v["ok"], true);
        assert!(["deepfilternet", "rnnoise_ladspa", "webrtc_aec"]
            .contains(&v["backend"].as_str().unwrap()));
        let path = std::path::PathBuf::from(v["path"].as_str().unwrap());
        assert_eq!(path, dir.join("99-nv-broadcast.conf"));
        let body = std::fs::read_to_string(&path).unwrap();
        assert!(body.starts_with("# Generated by nv-broadcast"), "{body}");
        let _ = std::fs::remove_dir_all(root);
    }
}
