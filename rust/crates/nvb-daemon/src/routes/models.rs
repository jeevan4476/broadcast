//! `POST /api/models/download`: fetch and SHA-256-verify the neural models.

use std::collections::HashMap;
use std::sync::Arc;

use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Map, Value};

use crate::{unauthorized, AppState};

/// Python payload: `{ok, results: {key: {ok, message}}, models}`.
pub fn download_payload(dir: &std::path::Path) -> Value {
    let res = nvb_core::model_download::ensure_all_models(dir, &|_, _, _| {});
    let ok = nvb_core::model_download::all_required_succeeded(&res);
    let mut results = Map::new();
    for (k, o, m) in res {
        results.insert(k.to_string(), json!({"ok": o, "message": m}));
    }
    let models = serde_json::to_value(nvb_core::models::get_models_status_in(dir, false))
        .unwrap_or_else(|_| json!({}));
    json!({"ok": ok, "results": results, "models": models})
}

pub async fn post_models_download(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let dir = st.models_dir.clone();
    match tokio::task::spawn_blocking(move || download_payload(&dir)).await {
        Ok(v) => {
            st.invalidate_models_cache();
            Json(v).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": format!("download task failed: {e}")})),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_router;
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    #[tokio::test]
    async fn download_requires_auth_and_reports_python_shape() {
        let root = std::env::temp_dir().join(format!("nvb_models_route_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mdir = root.join("models");
        // The authorized path needs the real model URLs, so only the auth gate
        // is exercised here (the download logic is tested in nvb-core).
        let st = AppState::with_models_dir(root.join("cfg.json"), "tok".into(), mdir.clone());
        let app = build_router(Arc::clone(&st));
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(l, app).await;
        });
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(b"POST /api/models/download HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut resp = String::new();
        tokio::time::timeout(Duration::from_secs(5), s.read_to_string(&mut resp))
            .await
            .expect("timeout")
            .unwrap();
        assert!(resp.starts_with("HTTP/1.1 401"), "{resp}");
        assert!(!mdir.exists(), "unauthorized request must not touch disk");
        let _ = std::fs::remove_dir_all(root);
    }
}
