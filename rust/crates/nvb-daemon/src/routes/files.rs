//! `GET /api/files/thumbnail?which=input|output`: PNG keyframe of the current
//! (video) file job, for the Files tab before/after view. Paths come from the
//! job state only, never from the request.

use std::collections::HashMap;
use std::process::{Command, Stdio};
use std::sync::Arc;

use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;

use crate::{unauthorized, AppState};

/// `ffmpeg -ss 1 -i <path> -frames:v 1 -vf scale=320:-1 -f image2pipe -c:v png -`.
fn keyframe_png(path: &str) -> Result<Vec<u8>, String> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-ss", "1", "-i", path])
        .args(["-frames:v", "1", "-vf", "scale=320:-1", "-f", "image2pipe"])
        .args(["-c:v", "png", "-"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .map_err(|e| format!("ffmpeg unavailable: {e}"))?;
    if out.status.success() && !out.stdout.is_empty() {
        return Ok(out.stdout);
    }
    // Clips shorter than 1 s: retry from the first frame.
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i", path, "-frames:v", "1"])
        .args([
            "-vf",
            "scale=320:-1",
            "-f",
            "image2pipe",
            "-c:v",
            "png",
            "-",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .map_err(|e| format!("ffmpeg unavailable: {e}"))?;
    if out.status.success() && !out.stdout.is_empty() {
        Ok(out.stdout)
    } else {
        Err("could not extract a frame".to_string())
    }
}

pub async fn get_thumbnail(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let job = st.files.get_state();
    let err =
        |code: StatusCode, m: &str| (code, Json(json!({"ok": false, "error": m}))).into_response();
    if job.media_kind != "video" || job.status != "completed" {
        return err(StatusCode::NOT_FOUND, "no completed video job");
    }
    let path = match q.get("which").map(String::as_str) {
        Some("input") => job.input_path,
        Some("output") => job.output_path,
        _ => return err(StatusCode::BAD_REQUEST, "which must be input|output"),
    };
    match tokio::task::spawn_blocking(move || keyframe_png(&path)).await {
        Ok(Ok(png)) => {
            let mut r = png.into_response();
            r.headers_mut()
                .insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
            r.headers_mut()
                .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            r
        }
        Ok(Err(e)) => err(StatusCode::INTERNAL_SERVER_ERROR, &e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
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
    async fn thumbnail_requires_auth_and_a_completed_video_job() {
        let cfg = std::env::temp_dir().join(format!("nvb_thumb_{}.json", std::process::id()));
        let st = AppState::new(cfg, "tok".into());
        let app = build_router(Arc::clone(&st));
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(l, app).await;
        });
        let get = |q: &'static str| async move {
            let mut s = TcpStream::connect(addr).await.unwrap();
            s.write_all(
                format!(
                    "GET /api/files/thumbnail{q} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
                )
                .as_bytes(),
            )
            .await
            .unwrap();
            let mut r = String::new();
            tokio::time::timeout(Duration::from_secs(5), s.read_to_string(&mut r))
                .await
                .expect("timeout")
                .unwrap();
            r
        };
        assert!(get("?which=input").await.starts_with("HTTP/1.1 401"));
        assert!(get("?which=input&token=tok")
            .await
            .starts_with("HTTP/1.1 404"));
    }
}
