//! NVIDIA Broadcast (Linux) native Rust HTTP + SSE + MJPEG daemon (`nvb-daemon`).
//!
//! Drop-in `/api/*` parity with `nv_broadcast/server.py`, built on `axum` + `tokio`
//! with a 2-thread async runtime, cached hardware telemetry (<1 ms `/api/state`),
//! pure-Rust `nvb-audio` (`nnnoiseless`), and isolated short-lived camera worker
//! management so idle RAM stays <= 25 MB and GPU VRAM returns to 0 MiB after calls.

use std::collections::HashMap;
use std::convert::Infallible;
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use axum::extract::{Query, State};
use axum::http::header::{HOST, ORIGIN};
use axum::http::{HeaderMap, Request, StatusCode};
use axum::middleware::{from_fn_with_state, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use nvb_audio::{AudioEngine, FileProcessor, PipeWireVirtualManager};
use nvb_core::api_contract::{
    AppInfo, AudioStreamTelemetry, DevicesPayload, ErrorResponse, FullStatePayload, HealthResponse,
    PostEffectResponse, TelemetrySnapshot, AUTH_HEADER, AUTH_QUERY_PARAM,
};
use nvb_core::config::{clamp_float, BroadcastConfig, INCOMPATIBLE_GROUPS};
use nvb_core::devices::{
    build_devices_payload, probe_capabilities, query_gpu_live, set_bluetooth_headset_mode,
};
use nvb_core::doctor::run_doctor;
use nvb_core::models::get_models_status_in;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::signal;
use tokio::sync::watch;

mod camera;
mod pipewire_camera;
mod routes;

use camera::CameraController;

/// Latest preview JPEG published by the camera worker (`None` while the camera is off).
type PreviewTx = watch::Sender<Option<Arc<Vec<u8>>>>;

const CATALOG_ORACLE_JSON: &str = include_str!("../../../fixtures/config_oracle.json");

fn load_effect_catalog() -> Value {
    serde_json::from_str::<Value>(CATALOG_ORACLE_JSON)
        .ok()
        .and_then(|v| v.get("effect_catalog").cloned())
        .unwrap_or_else(|| json!({}))
}

fn generate_hex_token(bytes: usize) -> String {
    let mut buf = vec![0u8; bytes];
    if let Ok(mut f) = File::open("/dev/urandom") {
        let _ = f.read_exact(&mut buf);
    } else {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = ((nanos >> ((i % 16) * 8)) & 0xFF) as u8;
        }
    }
    let mut hex = String::with_capacity(bytes * 2);
    for b in buf {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn default_config_path() -> PathBuf {
    let base = env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            home.join(".config")
        });
    base.join("nv-broadcast").join("config.json")
}

fn daemon_state_path() -> PathBuf {
    default_config_path()
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("daemon.json")
}

const EXIT_ALREADY_RUNNING: i32 = 75;

fn daemon_lock_path_for(runtime_dir: Option<PathBuf>, state_dir: &Path) -> PathBuf {
    match runtime_dir {
        Some(rt) => rt.join("nv-broadcast").join("daemon.lock"),
        None => state_dir.join("daemon.lock"),
    }
}

fn daemon_lock_path() -> PathBuf {
    let runtime_dir = env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let state_dir = daemon_state_path()
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    daemon_lock_path_for(runtime_dir, &state_dir)
}

fn acquire_daemon_lock(path: &Path) -> std::io::Result<File> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(file)
}

fn running_daemon_url() -> Option<String> {
    let raw = fs::read_to_string(daemon_state_path()).ok()?;
    let value: Value = serde_json::from_str(&raw).ok()?;
    value.get("url")?.as_str().map(|s| s.to_string())
}

struct CachedSystemState {
    devices: DevicesPayload,
    capabilities: Value,
    virtual_nodes: Value,
    models: Value,
    gpu_live: Value,
    device_sig: String,
    last_refresh: Instant,
    refreshed_once: bool,
}

impl Default for CachedSystemState {
    fn default() -> Self {
        Self {
            devices: DevicesPayload {
                microphones: Vec::new(),
                speakers: Vec::new(),
                cameras: Vec::new(),
                loopback_cameras: Vec::new(),
                bluetooth_cards: Vec::new(),
                defaults: nvb_core::api_contract::DeviceDefaults {
                    default_source: String::new(),
                    default_sink: String::new(),
                    mic_is_default: false,
                    speaker_is_default: false,
                },
            },
            capabilities: json!({}),
            virtual_nodes: json!({
                "virtual_mic_source": false,
                "virtual_mic_sink": false,
                "virtual_speaker_sink": false,
            }),
            models: json!({}),
            gpu_live: json!({
                "available": false,
                "utilization_pct": 0,
                "memory_used_mib": 0,
                "memory_total_mib": 0,
                "temp_c": 0,
            }),
            device_sig: String::new(),
            last_refresh: Instant::now() - Duration::from_secs(60),
            refreshed_once: false,
        }
    }
}

struct AppState {
    config: Arc<RwLock<BroadcastConfig>>,
    config_path: PathBuf,
    auth_token: String,
    catalog: Value,
    incompatible_groups: Vec<Vec<String>>,
    audio: AudioEngine,
    camera: Mutex<CameraController>,
    preview: PreviewTx,
    /// Directory snapshots are written to (`NVB_SNAPSHOT_DIR` or `~/Pictures/NVIDIA Broadcast`).
    snapshot_dir: PathBuf,
    /// Directory the PipeWire filter-chain conf is written to
    /// (`$XDG_CONFIG_HOME` or `~/.config` + `pipewire/pipewire.conf.d`).
    pw_conf_dir: PathBuf,
    /// Directory neural models live in / are downloaded to.
    models_dir: PathBuf,
    files: FileProcessor,
    cache: RwLock<CachedSystemState>,
    /// `(time, noise_reduction_db)` samples for the rolling 1 s mic suppression readout.
    mic_nr_window: Mutex<std::collections::VecDeque<(Instant, f64)>>,
    /// Whether an offline file job was observed active (for heap reclaim on finish).
    file_job_was_active: std::sync::atomic::AtomicBool,
    bind_host: RwLock<Option<String>>,
    bind_port: RwLock<Option<u16>>,
    shutdown_tx: watch::Sender<bool>,
}

impl AppState {
    fn new(config_path: PathBuf, auth_token: String) -> Arc<Self> {
        Self::with_snapshot_dir(
            config_path,
            auth_token,
            routes::camera::default_snapshot_dir(),
        )
    }

    fn with_snapshot_dir(
        config_path: PathBuf,
        auth_token: String,
        snapshot_dir: PathBuf,
    ) -> Arc<Self> {
        let cfg = BroadcastConfig::load_from_path(&config_path);
        let config_arc = Arc::new(RwLock::new(cfg));
        let audio = AudioEngine::new(Arc::clone(&config_arc));
        let preview: PreviewTx = watch::channel(None).0;
        let incompatible_groups = INCOMPATIBLE_GROUPS
            .iter()
            .map(|g| g.iter().map(|s| (*s).to_string()).collect())
            .collect();

        let camera_controller = CameraController::new(preview.clone(), config_path.clone());
        let (shutdown_tx, _) = watch::channel(false);
        Arc::new(Self {
            config: config_arc,
            config_path,
            auth_token,
            catalog: load_effect_catalog(),
            incompatible_groups,
            audio,
            camera: Mutex::new(camera_controller),
            preview,
            snapshot_dir,
            pw_conf_dir: nvb_core::pw_filter::pipewire_user_conf_dir(),
            models_dir: nvb_core::models::models_dir(),
            files: FileProcessor::new(),
            cache: RwLock::new(CachedSystemState::default()),
            mic_nr_window: Mutex::new(std::collections::VecDeque::new()),
            file_job_was_active: std::sync::atomic::AtomicBool::new(false),
            bind_host: RwLock::new(None),
            bind_port: RwLock::new(None),
            shutdown_tx,
        })
    }

    #[cfg(test)]
    fn with_models_dir(config_path: PathBuf, auth_token: String, models_dir: PathBuf) -> Arc<Self> {
        let mut st = Self::new(config_path, auth_token);
        Arc::get_mut(&mut st)
            .expect("fresh AppState is uniquely owned")
            .models_dir = models_dir;
        st
    }

    fn shutdown_receiver(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    fn request_shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    #[cfg(test)]
    fn shutdown_requested(&self) -> bool {
        *self.shutdown_tx.borrow()
    }

    /// Force the next cache refresh to re-read model status.
    fn invalidate_models_cache(&self) {
        if let Ok(mut c) = self.cache.write() {
            c.last_refresh = Instant::now() - Duration::from_secs(60);
        }
    }

    #[cfg(test)]
    fn with_pw_conf_dir(
        config_path: PathBuf,
        auth_token: String,
        pw_conf_dir: PathBuf,
    ) -> Arc<Self> {
        let mut st = Self::new(config_path, auth_token);
        Arc::get_mut(&mut st)
            .expect("fresh AppState is uniquely owned")
            .pw_conf_dir = pw_conf_dir;
        st
    }

    fn refresh_cache_if_stale(&self, max_age: Duration, include_caps: bool) {
        let needs_refresh = self
            .cache
            .read()
            .map(|c| !c.refreshed_once || c.last_refresh.elapsed() >= max_age)
            .unwrap_or(true);
        if !needs_refresh {
            return;
        }
        let devices = build_devices_payload(false);
        let virtual_nodes = PipeWireVirtualManager::find_existing_virtual_nodes();
        let gpu_live = query_gpu_live();
        let models = serde_json::to_value(get_models_status_in(&self.models_dir, false))
            .unwrap_or_else(|_| json!({}));
        let capabilities = if include_caps {
            Some(probe_capabilities())
        } else {
            None
        };
        let sig = format!(
            "{}||{}||{}||{}",
            devices.microphones.len(),
            devices.speakers.len(),
            devices.defaults.default_source,
            devices.defaults.default_sink
        );
        if let Ok(mut c) = self.cache.write() {
            c.devices = devices;
            c.virtual_nodes = virtual_nodes;
            c.gpu_live = gpu_live;
            c.models = models;
            if let Some(caps) = capabilities {
                c.capabilities = caps;
            }
            c.device_sig = sig;
            c.last_refresh = Instant::now();
            c.refreshed_once = true;
        }
    }

    /// Mean of the last second of `noise_reduction_db` samples (0 when stopped).
    fn rolling_noise_removed(&self, running: bool, sample: f64) -> f64 {
        let Ok(mut w) = self.mic_nr_window.lock() else {
            return 0.0;
        };
        if !running {
            w.clear();
            return 0.0;
        }
        let now = Instant::now();
        w.push_back((now, sample));
        while w
            .front()
            .is_some_and(|(t, _)| now.duration_since(*t) > Duration::from_secs(1))
        {
            w.pop_front();
        }
        let mean = w.iter().map(|(_, v)| v).sum::<f64>() / w.len() as f64;
        (mean * 10.0).round() / 10.0
    }

    fn telemetry(&self) -> TelemetrySnapshot {
        let cfg = self.config.read().map(|c| c.clone()).unwrap_or_default();
        let (mic_def, spk_def, gpu, sig) = self
            .cache
            .read()
            .map(|c| {
                (
                    c.devices.defaults.mic_is_default,
                    c.devices.defaults.speaker_is_default,
                    c.gpu_live.clone(),
                    c.device_sig.clone(),
                )
            })
            .unwrap_or_else(|_| (false, false, json!({}), String::new()));

        let cam_tel = self
            .camera
            .lock()
            .map(|cam| cam.telemetry(&cfg))
            .unwrap_or_else(|e| e.into_inner().telemetry(&cfg));

        let active_backend = self.audio.active_backend().to_string();
        let mic_running = self.audio.mic_running();
        let mic_meter = self.audio.mic_meter();
        let removed = self.rolling_noise_removed(mic_running, mic_meter.noise_reduction_db);
        TelemetrySnapshot {
            mic: AudioStreamTelemetry {
                running: mic_running,
                backend: active_backend.clone(),
                is_default: mic_def,
                input_dbfs: Some(mic_meter.input_rms_db),
                output_dbfs: Some(mic_meter.output_rms_db),
                noise_removed_db: Some(removed),
                vad: Some(mic_meter.speech_prob >= 0.5),
                meter: mic_meter,
            },
            speaker: AudioStreamTelemetry {
                running: self.audio.speaker_running(),
                backend: active_backend,
                is_default: spk_def,
                meter: self.audio.speaker_meter(),
                input_dbfs: None,
                output_dbfs: None,
                noise_removed_db: None,
                vad: None,
            },
            camera: cam_tel,
            gpu,
            device_sig: sig,
            file_job: serde_json::to_value(self.files.get_state()).unwrap_or_else(|_| json!({})),
        }
    }

    fn full_state(&self) -> FullStatePayload {
        self.refresh_cache_if_stale(Duration::from_secs(5), true);
        let cfg = self.config.read().map(|c| c.clone()).unwrap_or_default();
        let (devices, virtual_nodes, capabilities, models) = self
            .cache
            .read()
            .map(|c| {
                (
                    c.devices.clone(),
                    c.virtual_nodes.clone(),
                    c.capabilities.clone(),
                    c.models.clone(),
                )
            })
            .unwrap_or_else(|_| {
                let d = CachedSystemState::default();
                (d.devices, d.virtual_nodes, d.capabilities, d.models)
            });

        FullStatePayload {
            app: AppInfo::default(),
            config: cfg,
            catalog: self.catalog.clone(),
            incompatible_groups: self.incompatible_groups.clone(),
            devices,
            virtual_nodes,
            capabilities,
            models,
            telemetry: self.telemetry(),
        }
    }

    fn save_config(&self) {
        if let Ok(mut cfg) = self.config.write() {
            let _ = cfg.save_to_path(&self.config_path);
        }
    }

    /// Trim the heap once when an offline file job transitions active -> idle.
    fn note_file_job_state(&self) {
        use std::sync::atomic::Ordering;
        if self.files.get_state().active {
            self.file_job_was_active.store(true, Ordering::Relaxed);
        } else if self.file_job_was_active.swap(false, Ordering::Relaxed) {
            camera::reclaim_heap();
        }
    }

    fn check_auth(&self, headers: &HeaderMap, query: &HashMap<String, String>) -> bool {
        if self.auth_token.is_empty() {
            return true;
        }
        if let Some(val) = headers.get(AUTH_HEADER).and_then(|v| v.to_str().ok()) {
            if constant_time_eq(val, &self.auth_token) {
                return true;
            }
        }
        query
            .get(AUTH_QUERY_PARAM)
            .is_some_and(|v| constant_time_eq(v, &self.auth_token))
    }
}

/// Constant-time byte equality for token comparison (length difference is
/// folded into the accumulator; the loop count depends only on max length).
fn constant_time_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut diff: usize = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(x ^ y);
    }
    diff == 0
}

/// Write `contents` to `path` created with mode 0600 (used for daemon.json,
/// which contains the auth token). Any stale tmp file is removed first so
/// its permissions can never widen the new file.
fn write_private_file(path: &Path, contents: &str) -> std::io::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let _ = fs::remove_file(path);
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?;
    f.write_all(contents.as_bytes())
}

fn unauthorized() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(ErrorResponse {
            error: "unauthorized".to_string(),
        }),
    )
        .into_response()
}

async fn get_health(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    Json(HealthResponse::ok()).into_response()
}

async fn get_state(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    Json(st.full_state()).into_response()
}

async fn get_devices(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    st.refresh_cache_if_stale(Duration::from_secs(3), false);
    let devs = st
        .cache
        .read()
        .map(|c| c.devices.clone())
        .unwrap_or_else(|_| build_devices_payload(false));
    Json(devs).into_response()
}

async fn get_doctor(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let report = tokio::task::spawn_blocking(run_doctor)
        .await
        .unwrap_or_else(|_| json!({"error": "doctor task failed"}));
    Json(report).into_response()
}

async fn get_files_state(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    st.note_file_job_state();
    Json(st.files.get_state()).into_response()
}

async fn post_files_start(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let input_path = body.get("input_path").and_then(Value::as_str).unwrap_or("");
    let output_path = body
        .get("output_path")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let apply_audio = body
        .get("apply_audio")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let apply_video = body
        .get("apply_video")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let cfg = st.config.read().map(|c| c.clone()).unwrap_or_default();
    let (ok, msg) = st
        .files
        .start_job(cfg, input_path, output_path, apply_audio, apply_video);
    st.note_file_job_state();
    Json(json!({"ok": ok, "message": msg, "state": st.files.get_state()})).into_response()
}

async fn post_files_cancel(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    st.files.cancel();
    st.note_file_job_state();
    Json(json!({"ok": true, "state": st.files.get_state()})).into_response()
}

async fn get_events_sse(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let mut shutdown_rx = st.shutdown_receiver();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(4);
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(80));
        loop {
            if *shutdown_rx.borrow() {
                break;
            }
            tokio::select! {
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        break;
                    }
                }
                _ = interval.tick() => {
                    let data =
                        serde_json::to_string(&st.telemetry()).unwrap_or_else(|_| "{}".to_string());
                    if tx.send(Ok(Event::default().data(data))).await.is_err() {
                        break;
                    }
                }
            }
        }
    });
    Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn post_effect(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let eid = body
        .get("effect_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let enabled = body.get("enabled").and_then(Value::as_bool);
    let params = body.get("params").and_then(Value::as_object);

    let (res, cfg_clone) = {
        let mut cfg = match st.config.write() {
            Ok(g) => g,
            Err(_) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: "config lock poisoned".to_string(),
                    }),
                )
                    .into_response();
            }
        };
        let r = cfg.set_effect(eid, enabled, params, true);
        let _ = cfg.save_to_path(&st.config_path);
        (r, cfg.clone())
    };
    if let Ok(mut cam) = st.camera.lock() {
        cam.push_camera_config(&cfg_clone);
    }

    Json(PostEffectResponse {
        ok: res.errors.is_empty(),
        applied: res.applied,
        disabled_conflicts: res.disabled_conflicts,
        errors: res.errors,
        config: cfg_clone,
    })
    .into_response()
}

async fn post_mic_start(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let (ok, msg) = st.audio.start_microphone();
    Json(json!({"ok": ok, "message": msg, "telemetry": st.telemetry()})).into_response()
}

async fn post_mic_stop(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let was_running = st.audio.mic_running();
    st.audio.stop_microphone();
    if was_running {
        // The mic thread (and its AudioProcessor/models) has been joined and
        // dropped; return the freed heap pages to the OS so idle RSS falls
        // back instead of plateauing at the audio-working-set high-water mark.
        camera::reclaim_idle_memory();
    }
    Json(json!({"ok": true, "message": "Stopped virtual microphone", "telemetry": st.telemetry()}))
        .into_response()
}

async fn post_mic_config(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let mut restart = false;
    let cfg_clone = {
        let mut cfg = match st.config.write() {
            Ok(g) => g,
            Err(_) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: "config lock poisoned".to_string(),
                    }),
                )
                    .into_response();
            }
        };
        if let Some(dev) = body.get("device").and_then(Value::as_str) {
            cfg.microphone.device = dev.to_string();
            restart = true;
        }
        if let Some(v) = body.get("highpass_enabled").and_then(Value::as_bool) {
            cfg.microphone.highpass_enabled = v;
        }
        if let Some(v) = body.get("highpass_hz").and_then(Value::as_i64) {
            cfg.microphone.highpass_hz = v;
        }
        if let Some(v) = body.get("noise_gate_enabled").and_then(Value::as_bool) {
            cfg.microphone.noise_gate_enabled = v;
        }
        if let Some(v) = body.get("noise_gate_db").and_then(Value::as_f64) {
            cfg.microphone.noise_gate_db = v;
        }
        if let Some(v) = body.get("auto_gain_enabled").and_then(Value::as_bool) {
            cfg.microphone.auto_gain_enabled = v;
        }
        if let Some(v) = body.get("auto_gain_target_db").and_then(Value::as_f64) {
            cfg.microphone.auto_gain_target_db = v;
        }
        if let Some(b) = body.get("audio_backend").and_then(Value::as_str) {
            cfg.audio_backend = b.to_string();
            restart = true;
        }
        let _ = cfg.save_to_path(&st.config_path);
        cfg.clone()
    };
    if restart && st.audio.mic_running() {
        st.audio.stop_microphone();
        let _ = st.audio.start_microphone();
    }
    Json(json!({"ok": true, "config": cfg_clone})).into_response()
}

async fn post_spk_start(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let (ok, msg) = st.audio.start_speakers();
    Json(json!({"ok": ok, "message": msg, "telemetry": st.telemetry()})).into_response()
}

async fn post_spk_stop(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let was_running = st.audio.speaker_running();
    st.audio.stop_speakers();
    if was_running {
        // See post_mic_stop: processors are dropped when the engine threads
        // are joined; trim the heap so idle RSS does not plateau.
        camera::reclaim_idle_memory();
    }
    Json(json!({"ok": true, "message": "Stopped virtual speakers", "telemetry": st.telemetry()}))
        .into_response()
}

async fn post_spk_config(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let mut restart = false;
    let cfg_clone = {
        let mut cfg = match st.config.write() {
            Ok(g) => g,
            Err(_) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: "config lock poisoned".to_string(),
                    }),
                )
                    .into_response();
            }
        };
        if let Some(dev) = body.get("device").and_then(Value::as_str) {
            cfg.speaker.device = dev.to_string();
            restart = true;
        }
        let _ = cfg.save_to_path(&st.config_path);
        cfg.clone()
    };
    if restart && st.audio.speaker_running() {
        st.audio.stop_speakers();
        let _ = st.audio.start_speakers();
    }
    Json(json!({"ok": true, "config": cfg_clone})).into_response()
}

async fn post_spk_sample(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let kind = body
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("fan")
        .to_string();
    // The sample runs ~1 s of DSP plus model construction: keep it off the async
    // executor, and return the freed model heap to the OS afterwards (the
    // opt-in `audio_retained_info` bench checkpoint measured ~25 MB retained).
    let audio = Arc::clone(&st);
    let result = tokio::task::spawn_blocking(move || {
        let r = audio.audio.build_speaker_sample(&kind);
        camera::reclaim_idle_memory();
        r
    })
    .await
    .unwrap_or_else(|e| Err(format!("sample task failed: {e}")));
    match result {
        Ok(mut val) => {
            if let Some(obj) = val.as_object_mut() {
                obj.insert("ok".to_string(), Value::Bool(true));
            }
            Json(val).into_response()
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": err})),
        )
            .into_response(),
    }
}

async fn post_audio_play(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let path = body.get("path").and_then(Value::as_str).unwrap_or("");
    let sink = body.get("target_sink").and_then(Value::as_str);
    let (path, sink) = (path.to_string(), sink.map(str::to_string));
    let worker = Arc::clone(&st);
    // Decoding with ffmpeg blocks, so keep it off the async threads.
    let (ok, msg) =
        tokio::task::spawn_blocking(move || worker.audio.play_wav(&path, sink.as_deref()))
            .await
            .unwrap_or((false, "playback task failed".to_string()));
    Json(json!({"ok": ok, "message": msg})).into_response()
}

async fn post_audio_stop_play(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    st.audio.stop_playback();
    Json(json!({"ok": true})).into_response()
}

async fn post_set_default(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let target = body.get("target").and_then(Value::as_str).unwrap_or("");
    let enable = body.get("enable").and_then(Value::as_bool).unwrap_or(true);
    let (ok, msg) = match target {
        "mic" => PipeWireVirtualManager::set_virtual_mic_as_default(enable),
        "speaker" => PipeWireVirtualManager::set_virtual_speakers_as_default(enable),
        _ => (false, format!("Invalid target: {target}")),
    };
    st.refresh_cache_if_stale(Duration::ZERO, false);
    let devs = st
        .cache
        .read()
        .map(|c| c.devices.clone())
        .unwrap_or_else(|_| build_devices_payload(false));
    Json(json!({"ok": ok, "message": msg, "devices": devs})).into_response()
}

async fn post_bluetooth_profile(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let card = body.get("card").and_then(Value::as_str).unwrap_or("");
    let enable_mic = body
        .get("enable_mic")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let (ok, msg) = set_bluetooth_headset_mode(card, enable_mic);
    st.refresh_cache_if_stale(Duration::ZERO, false);
    let devs = st
        .cache
        .read()
        .map(|c| c.devices.clone())
        .unwrap_or_else(|_| build_devices_payload(false));
    Json(json!({"ok": ok, "message": msg, "devices": devs})).into_response()
}

async fn post_camera_start(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let preview_only = body
        .get("preview_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let cfg = st.config.read().map(|c| c.clone()).unwrap_or_default();
    let (ok, msg) = st
        .camera
        .lock()
        .map(|mut cam| cam.start_manual(&cfg, preview_only))
        .unwrap_or((false, "camera lock failed".to_string()));
    Json(json!({"ok": ok, "message": msg, "telemetry": st.telemetry()})).into_response()
}

async fn post_camera_stop(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let cfg = st.config.read().map(|c| c.clone()).unwrap_or_default();
    if let Ok(mut cam) = st.camera.lock() {
        cam.stop(&cfg);
    }
    camera::reclaim_heap();
    Json(json!({"ok": true, "message": "Stopped camera", "telemetry": st.telemetry()}))
        .into_response()
}

async fn post_camera_config(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if !st.check_auth(&headers, &q) {
        return unauthorized();
    }
    let cfg_clone = {
        let mut cfg = match st.config.write() {
            Ok(g) => g,
            Err(_) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: "config lock poisoned".to_string(),
                    }),
                )
                    .into_response();
            }
        };
        if let Some(v) = body.get("device").and_then(Value::as_str) {
            cfg.camera.device = v.to_string();
        }
        if let Some(v) = body.get("output_device").and_then(Value::as_str) {
            cfg.camera.output_device = v.to_string();
        }
        if let Some(v) = body.get("width").and_then(Value::as_u64) {
            cfg.camera.width = v as u32;
        }
        if let Some(v) = body.get("height").and_then(Value::as_u64) {
            cfg.camera.height = v as u32;
        }
        if let Some(v) = body.get("fps").and_then(Value::as_u64) {
            cfg.camera.fps = v as u32;
        }
        if let Some(v) = body.get("prefer_mjpg").and_then(Value::as_bool) {
            cfg.camera.prefer_mjpg = v;
        }
        if let Some(v) = body.get("mirror").and_then(Value::as_bool) {
            cfg.camera.mirror = v;
        }
        if let Some(v) = body.get("split_preview").and_then(Value::as_bool) {
            cfg.camera.split_preview = v;
        }
        if let Some(v) = body.get("split_position").and_then(Value::as_f64) {
            cfg.camera.split_position = clamp_float(v, 0.05, 0.95, 0.5);
        }
        if let Some(v) = body.get("on_demand").and_then(Value::as_bool) {
            cfg.camera.on_demand = v;
        }
        if let Some(v) = body.get("idle_timeout_sec").and_then(Value::as_f64) {
            cfg.camera.idle_timeout_sec = clamp_float(v, 0.5, 60.0, 3.0);
        }
        let _ = cfg.save_to_path(&st.config_path);
        cfg.clone()
    };
    if let Ok(mut cam) = st.camera.lock() {
        cam.apply_config(&cfg_clone);
        cam.push_camera_config(&cfg_clone);
    }
    Json(json!({"ok": true, "config": cfg_clone})).into_response()
}

async fn not_found() -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(ErrorResponse {
            error: "not found".to_string(),
        }),
    )
        .into_response()
}

/// Camera monitor poll interval: fast in standby for quick on-demand wake.
fn monitor_sleep_ms(standby: bool) -> u64 {
    if standby {
        175
    } else {
        500
    }
}

fn parse_authority_port(s: &str) -> Option<u16> {
    if s.is_empty() || !s.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

fn split_authority(value: &str) -> Option<(String, Option<u16>)> {
    let v = value.trim();
    if v.is_empty()
        || !v
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':' | '[' | ']'))
    {
        return None;
    }
    if let Some(rest) = v.strip_prefix('[') {
        let end = rest.find(']')?;
        let name = format!("[{}]", &rest[..end]);
        let after = &rest[end + 1..];
        if after.is_empty() {
            return Some((name, None));
        }
        let port = after.strip_prefix(':')?;
        return Some((name, Some(parse_authority_port(port)?)));
    }
    if v.matches(':').count() > 1 {
        return None;
    }
    match v.split_once(':') {
        Some((name, port)) => Some((name.to_string(), Some(parse_authority_port(port)?))),
        None => Some((v.to_string(), None)),
    }
}

fn allowed_host_name(name: &str, bind_host: Option<&str>) -> bool {
    let n = name.trim().to_ascii_lowercase();
    if matches!(n.as_str(), "127.0.0.1" | "localhost" | "[::1]" | "::1") {
        return true;
    }
    if let Some(b) = bind_host {
        let b = b.trim().to_ascii_lowercase();
        if matches!(b.as_str(), "" | "0.0.0.0" | "::" | "[::]") {
            return false;
        }
        let bracketed = if b.contains(':') && !b.starts_with('[') {
            format!("[{b}]")
        } else {
            b.clone()
        };
        if n == b || n == bracketed {
            return true;
        }
    }
    false
}

fn authority_port_matches(port: Option<u16>, bind_port: Option<u16>) -> bool {
    match bind_port {
        None => true,
        Some(bp) => match port {
            Some(p) => p == bp,
            None => bp == 80,
        },
    }
}

fn host_allowed(value: Option<&str>, bind_host: Option<&str>, bind_port: Option<u16>) -> bool {
    let Some(v) = value else {
        return false;
    };
    let Some((name, port)) = split_authority(v) else {
        return false;
    };
    allowed_host_name(&name, bind_host) && authority_port_matches(port, bind_port)
}

fn origin_allowed(value: Option<&str>, bind_host: Option<&str>, bind_port: Option<u16>) -> bool {
    let Some(v) = value else {
        return true;
    };
    let lower = v.trim().to_ascii_lowercase();
    if lower == "null" || lower == "file://" {
        return true;
    }
    let Some(rest) = lower.strip_prefix("http://") else {
        return false;
    };
    if rest.contains('/') {
        return false;
    }
    let Some((name, port)) = split_authority(rest) else {
        return false;
    };
    allowed_host_name(&name, bind_host) && authority_port_matches(port, bind_port)
}

fn forbidden_response(error: &str) -> Response {
    (StatusCode::FORBIDDEN, Json(json!({ "error": error }))).into_response()
}

async fn check_host_origin(
    State(state): State<Arc<AppState>>,
    req: Request<axum::body::Body>,
    next: Next,
) -> Response {
    let bind_host = state.bind_host.read().ok().and_then(|g| g.clone());
    let bind_port = state.bind_port.read().ok().and_then(|g| *g);
    let host = req
        .headers()
        .get(HOST)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    if !host_allowed(host.as_deref(), bind_host.as_deref(), bind_port) {
        return forbidden_response("forbidden host");
    }
    let origin = req
        .headers()
        .get(ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    if !origin_allowed(origin.as_deref(), bind_host.as_deref(), bind_port) {
        return forbidden_response("forbidden origin");
    }
    next.run(req).await
}

#[cfg(test)]
fn build_router(state: Arc<AppState>) -> Router {
    build_router_bound(state, None, None)
}

fn build_router_bound(
    state: Arc<AppState>,
    bind_host: Option<String>,
    bind_port: Option<u16>,
) -> Router {
    if let Ok(mut g) = state.bind_host.write() {
        *g = bind_host;
    }
    if let Ok(mut g) = state.bind_port.write() {
        *g = bind_port;
    }
    Router::new()
        .route("/api/health", get(get_health))
        .route("/api/state", get(get_state))
        .route("/api/devices", get(get_devices))
        .route("/api/doctor", get(get_doctor))
        .route("/api/files/state", get(get_files_state))
        .route(
            "/api/camera/v4l2",
            get(routes::camera::get_camera_v4l2).post(routes::camera::post_camera_v4l2),
        )
        .route("/api/events", get(get_events_sse))
        .route("/api/effect", post(post_effect))
        .route("/api/audio/mic/start", post(post_mic_start))
        .route("/api/audio/mic/stop", post(post_mic_stop))
        .route("/api/audio/mic/test", post(routes::audio::post_mic_test))
        .route(
            "/api/audio/install-filter",
            post(routes::audio::post_install_filter),
        )
        .route("/api/audio/mic/config", post(post_mic_config))
        .route("/api/audio/speaker/start", post(post_spk_start))
        .route("/api/audio/speaker/stop", post(post_spk_stop))
        .route("/api/audio/speaker/config", post(post_spk_config))
        .route("/api/audio/speaker/sample", post(post_spk_sample))
        .route("/api/audio/play", post(post_audio_play))
        .route("/api/audio/stop-play", post(post_audio_stop_play))
        .route("/api/audio/set-default", post(post_set_default))
        .route("/api/audio/bluetooth-profile", post(post_bluetooth_profile))
        .route(
            "/api/camera/stream.mjpeg",
            get(routes::camera::get_stream_mjpeg),
        )
        .route(
            "/api/models/download",
            post(routes::models::post_models_download),
        )
        .route("/api/camera/snapshot", post(routes::camera::post_snapshot))
        .route("/api/camera/start", post(post_camera_start))
        .route("/api/camera/stop", post(post_camera_stop))
        .route("/api/camera/config", post(post_camera_config))
        .route("/api/files/thumbnail", get(routes::files::get_thumbnail))
        .route("/api/files/start", post(post_files_start))
        .route("/api/files/cancel", post(post_files_cancel))
        .fallback(not_found)
        .layer(from_fn_with_state(Arc::clone(&state), check_host_origin))
        .with_state(state)
}

struct DaemonArgs {
    host: String,
    port: u16,
    config: Option<PathBuf>,
    token: Option<String>,
    autostart: bool,
    camera_standby: bool,
    daemon_file: bool,
}

fn parse_args() -> DaemonArgs {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut out = DaemonArgs {
        host: "127.0.0.1".to_string(),
        port: 0,
        config: None,
        token: None,
        autostart: false,
        camera_standby: false,
        daemon_file: false,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => {
                out.host = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                out.port = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--config" if i + 1 < args.len() => {
                out.config = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--token" if i + 1 < args.len() => {
                out.token = Some(args[i + 1].clone());
                i += 2;
            }
            // Camera standby / on-demand wake without touching the audio devices.
            "--camera-standby" => {
                out.camera_standby = true;
                i += 1;
            }
            "--autostart" => {
                out.autostart = true;
                i += 1;
            }
            "--daemon-file" => {
                out.daemon_file = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    out
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = signal::unix::signal(signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}

fn main() {
    let args = parse_args();
    let _daemon_lock = match acquire_daemon_lock(&daemon_lock_path()) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
            match running_daemon_url() {
                Some(url) => eprintln!("nv-broadcast daemon already running ({url})"),
                None => eprintln!("nv-broadcast daemon already running"),
            }
            std::process::exit(EXIT_ALREADY_RUNNING);
        }
        Err(e) => {
            eprintln!("nv-broadcast daemon: cannot acquire daemon lock: {e}");
            std::process::exit(1);
        }
    };
    // Keep runtime lean (2 worker threads -> low idle PSS and minimal context switches)
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("failed to build tokio runtime");

    rt.block_on(async move {
        let cfg_path = args.config.unwrap_or_else(default_config_path);
        let auth_token = args.token.unwrap_or_else(|| generate_hex_token(16));
        let state = AppState::new(cfg_path, auth_token.clone());

        let autostart_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        if args.autostart {
            let (mic_ok, mic_msg) = state.audio.start_microphone();
            if !mic_ok {
                eprintln!("autostart mic deferred (will retry): {mic_msg}");
            }
            let (spk_ok, spk_msg) = state.audio.start_speakers();
            if !spk_ok {
                eprintln!("autostart speakers deferred (will retry): {spk_msg}");
            }
            if !mic_ok || !spk_ok {
                // On desktop boot, nvb-daemon can start before WirePlumber finishes probing
                // ALSA microphones/sinks. Retry in the background for up to 60s so virtual
                // devices always appear in Discord and other apps without manual restarts.
                let retry_state = Arc::clone(&state);
                let retry_stop = Arc::clone(&autostart_stop);
                tokio::spawn(async move {
                    let mut mic_ready = mic_ok;
                    let mut spk_ready = spk_ok;
                    for _ in 0..30 {
                        tokio::time::sleep(Duration::from_secs(2)).await;
                        if retry_stop.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        if !mic_ready && !retry_state.audio.mic_running() {
                            let st_clone = Arc::clone(&retry_state);
                            let (ok, msg) = tokio::task::spawn_blocking(move || {
                                st_clone.audio.start_microphone()
                            })
                            .await
                            .unwrap_or((false, String::new()));
                            if ok {
                                eprintln!("autostart mic recovered: {msg}");
                                mic_ready = true;
                            }
                        } else {
                            mic_ready = true;
                        }
                        if !spk_ready && !retry_state.audio.speaker_running() {
                            let st_clone = Arc::clone(&retry_state);
                            let (ok, msg) = tokio::task::spawn_blocking(move || {
                                st_clone.audio.start_speakers()
                            })
                            .await
                            .unwrap_or((false, String::new()));
                            if ok {
                                eprintln!("autostart speakers recovered: {msg}");
                                spk_ready = true;
                            }
                        } else {
                            spk_ready = true;
                        }
                        if mic_ready && spk_ready {
                            break;
                        }
                    }
                });
            }
        }

        if args.autostart || args.camera_standby {
            let cfg = state.config.read().map(|c| c.clone()).unwrap_or_default();
            let output = state.camera.lock().ok().and_then(|mut cam| {
                cam.start_standby(&cfg);
                cam.standby_output()
            });
            // Only the login service repairs PipeWire; test daemons leave it alone.
            if let Some(output) = output.filter(|_| args.autostart) {
                std::thread::spawn(move || pipewire_camera::ensure_listed(&output));
            }
        }

        // Supervise the camera worker and wake the webcam when an app opens the virtual camera.
        // Poll faster in standby (175 ms) so the 2-tick wake debounce costs
        // ~0.35 s instead of ~1 s; 500 ms otherwise.
        let monitor_state = Arc::clone(&state);
        std::thread::spawn(move || loop {
            let standby = monitor_state
                .camera
                .lock()
                .map(|cam| cam.is_standby())
                .unwrap_or(false);
            std::thread::sleep(Duration::from_millis(monitor_sleep_ms(standby)));
            let cfg = monitor_state
                .config
                .read()
                .map(|c| c.clone())
                .unwrap_or_default();
            if let Ok(mut cam) = monitor_state.camera.lock() {
                cam.tick(&cfg);
            }
            monitor_state.note_file_job_state();
        });

        let bind_addr: SocketAddr = format!("{}:{}", args.host, args.port)
            .parse()
            .unwrap_or_else(|_| SocketAddr::from(([127, 0, 0, 1], 0)));
        let listener = TcpListener::bind(bind_addr)
            .await
            .expect("failed to bind localhost HTTP listener");
        let local_addr = listener.local_addr().expect("listener has local addr");
        let base_url = format!("http://{}:{}", args.host, local_addr.port());

        let state_file = if args.daemon_file {
            let p = daemon_state_path();
            if let Some(parent) = p.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let tmp = p.with_extension("tmp");
            let payload = json!({
                "url": base_url,
                "token": auth_token,
                "pid": std::process::id(),
                "engine": "rust",
            });
            if write_private_file(&tmp, &format!("{payload}\n")).is_ok() {
                let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
                let _ = fs::rename(&tmp, &p);
            }
            Some(p)
        } else {
            None
        };

        // Warm hardware cache once in the background so READY prints immediately (<10 ms boot)
        let bg_state = Arc::clone(&state);
        tokio::task::spawn_blocking(move || {
            bg_state.refresh_cache_if_stale(Duration::ZERO, true);
        });

        println!("READY {base_url} {auth_token}");

        let app = build_router_bound(
            Arc::clone(&state),
            Some(args.host.clone()),
            Some(local_addr.port()),
        );
        let (serve_tx, mut serve_rx) = tokio::sync::oneshot::channel();
        let serve_state = Arc::clone(&state);
        tokio::spawn(async move {
            let result = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    shutdown_signal().await;
                    serve_state.request_shutdown();
                })
                .await;
            let _ = serve_tx.send(result);
        });
        let mut shutdown_rx = state.shutdown_receiver();
        tokio::select! {
            _ = &mut serve_rx => {}
            _ = shutdown_rx.changed() => {
                match tokio::time::timeout(Duration::from_secs(3), &mut serve_rx).await {
                    Ok(_) => {}
                    Err(_) => {
                        eprintln!("nv-broadcast daemon: graceful shutdown timed out after 3s; continuing teardown");
                    }
                }
            }
        }

        autostart_stop.store(true, std::sync::atomic::Ordering::SeqCst);
        state.files.cancel();
        state.audio.shutdown();
        if let Ok(mut cam) = state.camera.lock() {
            cam.shutdown();
        }
        state.save_config();
        if let Some(sf) = state_file {
            let _ = fs::remove_file(sf);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    const API_ORACLE_JSON: &str = include_str!("../../../fixtures/api_contract_oracle.json");

    fn sorted_keys(val: &Value) -> Vec<String> {
        let mut keys: Vec<String> = val.as_object().unwrap().keys().cloned().collect();
        keys.sort();
        keys
    }

    fn string_vec(val: &Value) -> Vec<String> {
        val.as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect()
    }

    #[tokio::test]
    async fn live_axum_router_matches_python_api_oracle() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let cfg_path = env::temp_dir().join(format!("nvb_daemon_test_{nonce}.json"));
        let token = "oracle-test-token".to_string();
        let state = AppState::new(cfg_path.clone(), token.clone());
        let app = build_router(state);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        async fn http_req(addr: SocketAddr, req_raw: &str) -> (u16, Value) {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            stream.write_all(req_raw.as_bytes()).await.unwrap();
            let mut resp = String::new();
            stream.read_to_string(&mut resp).await.unwrap();
            let (head, body) = resp.split_once("\r\n\r\n").unwrap();
            let code: u16 = head
                .lines()
                .next()
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse()
                .unwrap();
            (code, serde_json::from_str(body).unwrap())
        }

        let oracle: Value = serde_json::from_str(API_ORACLE_JSON).unwrap();

        // 1. Unauthorized
        let (code, body) = http_req(
            addr,
            "GET /api/health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert_eq!(code, 401);
        assert_eq!(body, oracle["unauthorized_response"]["body"]);

        // 2. Authorized /api/health
        let (code, body) = http_req(
            addr,
            &format!("GET /api/health HTTP/1.1\r\nHost: localhost\r\nX-NVB-Token: {token}\r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert_eq!(code, 200);
        assert_eq!(body, oracle["health"]["body"]);

        // 3. Authorized /api/state
        let (code, body) = http_req(
            addr,
            &format!("GET /api/state HTTP/1.1\r\nHost: localhost\r\nX-NVB-Token: {token}\r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert_eq!(code, 200);
        assert_eq!(
            sorted_keys(&body),
            string_vec(&oracle["state"]["top_level_keys"])
        );
        assert_eq!(
            sorted_keys(&body["telemetry"]),
            string_vec(&oracle["state"]["telemetry_keys"])
        );

        // 4. Authorized /api/devices
        let (code, body) = http_req(
            addr,
            &format!("GET /api/devices HTTP/1.1\r\nHost: localhost\r\nX-NVB-Token: {token}\r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert_eq!(code, 200);
        assert_eq!(
            sorted_keys(&body),
            string_vec(&oracle["devices"]["top_level_keys"])
        );

        // 5. Authorized POST /api/effect
        let payload =
            r#"{"effect_id":"studio_voice","enabled":true,"params":{"micProfile":"warm"}}"#;
        let (code, body) = http_req(
            addr,
            &format!(
                "POST /api/effect HTTP/1.1\r\nHost: localhost\r\nX-NVB-Token: {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            ),
        )
        .await;
        assert_eq!(code, 200);
        assert_eq!(
            sorted_keys(&body),
            string_vec(&oracle["post_effect"]["keys"])
        );
        assert_eq!(body["ok"], oracle["post_effect"]["ok"]);
        assert_eq!(body["applied"], oracle["post_effect"]["applied"]);
        assert_eq!(
            body["disabled_conflicts"],
            oracle["post_effect"]["disabled_conflicts"]
        );

        // 6. Offline file endpoints (`/api/files/state`, `/api/files/start`, `/api/files/cancel`)
        let (code, body) = http_req(
            addr,
            &format!("GET /api/files/state HTTP/1.1\r\nHost: localhost\r\nX-NVB-Token: {token}\r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert_eq!(code, 200);
        assert_eq!(body["status"], "idle");
        assert_eq!(body["active"], false);

        let fpayload =
            r#"{"input_path":"/nonexistent/clip.mp4","apply_audio":true,"apply_video":false}"#;
        let (code, body) = http_req(
            addr,
            &format!(
                "POST /api/files/start HTTP/1.1\r\nHost: localhost\r\nX-NVB-Token: {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{fpayload}",
                fpayload.len()
            ),
        )
        .await;
        assert_eq!(code, 200);
        assert_eq!(body["ok"], false);
        assert_eq!(body["state"]["status"], "idle");

        let (code, body) = http_req(
            addr,
            &format!("POST /api/files/cancel HTTP/1.1\r\nHost: localhost\r\nX-NVB-Token: {token}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert_eq!(code, 200);
        assert_eq!(body["ok"], true);

        server.abort();
        let _ = fs::remove_file(&cfg_path);
    }

    #[test]
    fn constant_time_eq_matches_only_identical_strings() {
        assert!(constant_time_eq("s3cret-token", "s3cret-token"));
        assert!(!constant_time_eq("s3cret-token", "s3cret-tokem"));
        assert!(!constant_time_eq("s3cret-token", "s3cret"));
        assert!(!constant_time_eq("s3cret", "s3cret-token"));
        assert!(constant_time_eq("", ""));
        assert!(!constant_time_eq("", "a"));
    }

    #[test]
    fn check_auth_accepts_only_the_exact_token() {
        let cfg = std::env::temp_dir().join(format!("nvb_auth_{}.json", std::process::id()));
        let st = AppState::new(cfg, "s3cret-token".to_string());
        let mut headers = HeaderMap::new();
        headers.insert(AUTH_HEADER, "s3cret-token".parse().unwrap());
        assert!(st.check_auth(&headers, &HashMap::new()));
        let mut wrong = HeaderMap::new();
        wrong.insert(AUTH_HEADER, "s3cret-tokem".parse().unwrap());
        assert!(!st.check_auth(&wrong, &HashMap::new()));
        let q_ok: HashMap<String, String> =
            [(AUTH_QUERY_PARAM.to_string(), "s3cret-token".to_string())]
                .into_iter()
                .collect();
        assert!(st.check_auth(&HeaderMap::new(), &q_ok));
        let q_bad: HashMap<String, String> =
            [(AUTH_QUERY_PARAM.to_string(), "s3cret-tokem".to_string())]
                .into_iter()
                .collect();
        assert!(!st.check_auth(&HeaderMap::new(), &q_bad));
    }

    #[test]
    fn write_private_file_creates_mode_0600_even_over_stale_file() {
        let path = std::env::temp_dir().join(format!("nvb_priv_{}.tmp", std::process::id()));
        fs::write(&path, "stale").unwrap();
        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o644));
        write_private_file(&path, "secret\n").unwrap();
        let mode = fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        assert_eq!(fs::read_to_string(&path).unwrap(), "secret\n");
        let _ = fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn second_daemon_lock_attempt_fails_until_first_released() {
        let dir = std::env::temp_dir().join(format!("nvb_lock_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let lock_path = dir.join("daemon.lock");
        let first = acquire_daemon_lock(&lock_path).expect("first lock");
        let second = acquire_daemon_lock(&lock_path);
        assert!(
            matches!(second, Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock),
            "second lock must fail non-blocking: {second:?}"
        );
        drop(first);
        let third = acquire_daemon_lock(&lock_path).expect("lock after release");
        drop(third);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn daemon_lock_path_prefers_xdg_runtime_dir_then_state_dir() {
        let rt = PathBuf::from("/tmp/example-runtime");
        assert_eq!(
            daemon_lock_path_for(Some(rt.clone()), Path::new("/tmp/state")),
            rt.join("nv-broadcast").join("daemon.lock")
        );
        assert_eq!(
            daemon_lock_path_for(None, Path::new("/tmp/state")),
            PathBuf::from("/tmp/state/daemon.lock")
        );
        assert_eq!(EXIT_ALREADY_RUNNING, 75);
    }

    #[test]
    fn host_header_table() {
        let bound: Option<&str> = Some("127.0.0.1");
        for ok in [
            "127.0.0.1:8080",
            "localhost:8080",
            "[::1]:8080",
            "LOCALHOST:8080",
            " 127.0.0.1:8080 ",
        ] {
            assert!(host_allowed(Some(ok), bound, Some(8080)), "allow {ok}");
        }
        for bad in [
            "evil.example:8080",
            "127.0.0.1:9999",
            "127.0.0.1",
            "localhost",
            "127.0.0.1.evil.example:8080",
            "",
            "127.0.0.1:abc",
            "127.0.0.1:8080/path",
            "user@127.0.0.1:8080",
            "[::1]8080",
            "0x7f.0.0.1:8080",
        ] {
            assert!(!host_allowed(Some(bad), bound, Some(8080)), "deny {bad}");
        }
        assert!(!host_allowed(None, bound, Some(8080)));
        // Port 80 is the only case where a portless Host is acceptable.
        assert!(host_allowed(Some("127.0.0.1"), bound, Some(80)));
        assert!(host_allowed(Some("127.0.0.1:80"), bound, Some(80)));
        // Unknown bound port (test routers): loopback name, any/no port.
        assert!(host_allowed(Some("localhost"), bound, None));
        assert!(host_allowed(Some("localhost:1234"), bound, None));
        assert!(!host_allowed(Some("evil.example"), bound, None));
        // Explicit non-loopback bind adds that host.
        assert!(host_allowed(
            Some("192.168.1.5:8080"),
            Some("192.168.1.5"),
            Some(8080)
        ));
        assert!(!host_allowed(
            Some("192.168.1.6:8080"),
            Some("192.168.1.5"),
            Some(8080)
        ));
        assert!(host_allowed(
            Some("127.0.0.1:8080"),
            Some("192.168.1.5"),
            Some(8080)
        ));
    }

    #[test]
    fn origin_header_table() {
        let bound: Option<&str> = Some("127.0.0.1");
        assert!(origin_allowed(None, bound, Some(8080)));
        for ok in [
            "null",
            "file://",
            "http://127.0.0.1:8080",
            "http://localhost:8080",
            "http://[::1]:8080",
        ] {
            assert!(origin_allowed(Some(ok), bound, Some(8080)), "allow {ok}");
        }
        for bad in [
            "http://evil.example",
            "http://evil.example:8080",
            "https://127.0.0.1:8080",
            "http://127.0.0.1:9999",
            "http://127.0.0.1",
            "file://evil.example",
            "http://user@127.0.0.1:8080",
            "http://127.0.0.1:8080/path",
            "",
        ] {
            assert!(!origin_allowed(Some(bad), bound, Some(8080)), "deny {bad}");
        }
        assert!(origin_allowed(Some("http://127.0.0.1:9999"), bound, None));
        assert!(origin_allowed(Some("http://localhost"), bound, None));
        assert!(origin_allowed(
            Some("http://192.168.1.5:8080"),
            Some("192.168.1.5"),
            Some(8080)
        ));
    }

    #[tokio::test]
    async fn rebinding_style_host_is_rejected_even_with_valid_token() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let cfg_path = env::temp_dir().join(format!("nvb_rebind_{nonce}.json"));
        let token = "rebind-test-token";
        let state = AppState::new(cfg_path, token.to_string());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = build_router_bound(state, Some("127.0.0.1".to_string()), Some(addr.port()));
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        async fn raw(addr: SocketAddr, req: &str) -> String {
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            stream.write_all(req.as_bytes()).await.unwrap();
            let mut resp = String::new();
            stream.read_to_string(&mut resp).await.unwrap();
            resp
        }

        let evil = raw(
            addr,
            &format!(
                "GET /api/health HTTP/1.1\r\nHost: evil.example:{}\r\nX-NVB-Token: {token}\r\nConnection: close\r\n\r\n",
                addr.port()
            ),
        )
        .await;
        assert!(evil.starts_with("HTTP/1.1 403"), "{evil}");
        assert!(evil.contains("forbidden host"), "{evil}");

        let evil_origin = raw(
            addr,
            &format!(
                "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{0}\r\nOrigin: http://evil.example\r\nX-NVB-Token: {token}\r\nConnection: close\r\n\r\n",
                addr.port()
            ),
        )
        .await;
        assert!(evil_origin.starts_with("HTTP/1.1 403"), "{evil_origin}");
        assert!(evil_origin.contains("forbidden origin"), "{evil_origin}");

        let good = raw(
            addr,
            &format!(
                "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{0}\r\nOrigin: file://\r\nX-NVB-Token: {token}\r\nConnection: close\r\n\r\n",
                addr.port()
            ),
        )
        .await;
        assert!(good.starts_with("HTTP/1.1 200"), "{good}");

        server.abort();
    }

    #[tokio::test]
    async fn shutdown_watch_notifies_stream_receivers() {
        let cfg = std::env::temp_dir().join(format!("nvb_shutdown_{}.json", std::process::id()));
        let st = AppState::new(cfg, "t".into());
        let mut rx = st.shutdown_receiver();
        assert!(!*rx.borrow());
        assert!(!st.shutdown_requested());
        st.request_shutdown();
        assert!(st.shutdown_requested());
        rx.wait_for(|v| *v).await.expect("shutdown flag observed");
        let mut late_rx = st.shutdown_receiver();
        assert!(*late_rx.borrow_and_update());
    }

    #[test]
    fn monitor_polls_fast_in_standby_only() {
        assert_eq!(monitor_sleep_ms(true), 175);
        assert_eq!(monitor_sleep_ms(false), 500);
    }

    #[test]
    fn mic_telemetry_adds_live_keys_without_touching_oracle_keys() {
        let cfg = std::env::temp_dir().join(format!("nvb_tel_{}.json", std::process::id()));
        let st = AppState::new(cfg, "t".into());
        let v = serde_json::to_value(st.telemetry()).unwrap();
        let mic = v["mic"].as_object().unwrap();
        for k in ["running", "backend", "is_default", "meter"] {
            assert!(mic.contains_key(k), "oracle key {k} missing");
        }
        for k in ["input_dbfs", "output_dbfs", "noise_removed_db", "vad"] {
            assert!(mic.contains_key(k), "new key {k} missing");
        }
        assert_eq!(mic["noise_removed_db"], 0.0);
        assert_eq!(mic["vad"], false);
        assert!(!v["speaker"].as_object().unwrap().contains_key("vad"));
    }

    #[tokio::test]
    async fn audio_config_routes_return_500_on_poisoned_lock() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpStream;

        let cfg_path = std::env::temp_dir().join(format!(
            "nvb_poison_{}_{}.json",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let st = AppState::new(cfg_path.clone(), "tok".to_string());

        // Poison the config lock: a thread panics while holding the write guard.
        let cfg_arc = Arc::clone(&st.config);
        let _ = std::thread::spawn(move || {
            let _g = cfg_arc.write().unwrap();
            panic!("poison config lock for test");
        })
        .join();
        assert!(st.config.write().is_err(), "config lock should be poisoned");

        let app = build_router(Arc::clone(&st));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        for route in ["/api/audio/mic/config", "/api/audio/speaker/config"] {
            let payload = "{}";
            let req = format!(
                "POST {route} HTTP/1.1\r\nHost: 127.0.0.1\r\nX-NVB-Token: tok\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let mut s = TcpStream::connect(addr).await.unwrap();
            s.write_all(req.as_bytes()).await.unwrap();
            let mut resp = String::new();
            tokio::time::timeout(Duration::from_secs(5), s.read_to_string(&mut resp))
                .await
                .expect("timeout")
                .unwrap();
            assert!(
                resp.starts_with("HTTP/1.1 500"),
                "{route} should return 500 on poisoned lock, got: {resp}"
            );
            let (a, b) = (resp.find('{').unwrap(), resp.rfind('}').unwrap());
            let v: Value = serde_json::from_str(&resp[a..=b]).unwrap();
            assert_eq!(v["error"], "config lock poisoned", "{route}: {resp}");
        }

        server.abort();
        let _ = fs::remove_file(&cfg_path);
    }
}
