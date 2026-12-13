//! Camera lifecycle: resolves devices, supervises the isolated worker process, keeps the
//! standby picture on the virtual camera and wakes the webcam when an app opens it.

use std::env;
use std::io::{BufRead, BufReader, Write};
#[cfg(target_os = "linux")]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use nvb_core::api_contract::{CameraConsumer, CameraTelemetry};
use nvb_core::camera_state::CameraState;
use nvb_core::config::BroadcastConfig;
use nvb_core::devices::{list_v4l2_sysfs_devices, resolve_camera_devices};
use nvb_core::loopback_monitor::{list_loopback_consumers, process_tree};
use nvb_core::worker_stats::{parse_stats, WorkerStats};

use crate::PreviewTx;

/// Consecutive monitor ticks an app must hold the camera before the webcam wakes
/// (ignores the brief opens apps make while listing devices).
const WAKE_TICKS: u32 = 2;
/// Pause before retrying after a worker died on its own.
const RETRY_AFTER: Duration = Duration::from_secs(5);

#[derive(Default)]
struct WorkerLog {
    stats: Option<WorkerStats>,
    error: String,
}

struct Worker {
    child: Child,
    log: Arc<Mutex<WorkerLog>>,
    threads: Vec<JoinHandle<()>>,
    stdin: Option<std::process::ChildStdin>,
}

impl Worker {
    fn kill(mut self) {
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        // The exit closes the pipes, so the readers return promptly.
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Return freed heap pages to the OS (glibc only; a no-op elsewhere).
///
/// Called after the camera worker exits, after an offline file job ends,
/// and after the mic/speaker engine threads stop (their processors/models
/// are dropped on thread exit), so transient allocations do not linger as
/// daemon PSS/RSS.
pub(crate) fn reclaim_heap() {
    #[cfg(target_env = "gnu")]
    // SAFETY: `malloc_trim(0)` is a glibc-only call that releases all free
    // heap top pages; `0` selects the main arena. It is safe to call from
    // any thread at any time outside allocation-critical sections, and we
    // only call it at worker/job teardown points where no heap invariant
    // is being held across the call.
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Parse `/proc/self/maps` text into `(start, len)` ranges of read-only,
/// private mappings backed by `exe` (the daemon's own text/rodata).
fn exe_readonly_ranges(maps: &str, exe: &str) -> Vec<(usize, usize)> {
    maps.lines()
        .filter_map(|line| {
            let mut it = line.split_whitespace();
            let range = it.next()?;
            let perms = it.next()?;
            let path = it.nth(3)?;
            let pb = perms.as_bytes();
            if pb.len() != 4 || pb[1] == b'w' || pb[3] != b'p' || path != exe {
                return None;
            }
            let (a, b) = range.split_once('-')?;
            let (a, b) = (
                usize::from_str_radix(a, 16).ok()?,
                usize::from_str_radix(b, 16).ok()?,
            );
            (b > a).then_some((a, b - a))
        })
        .collect()
}

/// Like [`reclaim_heap`], and additionally ask the kernel to page out the
/// daemon's own read-only file mappings (Linux >= 5.4, best effort).
///
/// Running the embedded DeepFilterNet3 model pages ~25 MB of `.rodata`/code
/// from the binary into the process (PSS), none of which is heap, so
/// `malloc_trim` cannot return it. `MADV_PAGEOUT` on clean, read-only,
/// file-backed private pages is safe: they re-fault from the page cache on
/// next use. Called only after audio goes idle.
pub(crate) fn reclaim_idle_memory() {
    reclaim_heap();
    #[cfg(target_os = "linux")]
    {
        let Ok(exe) = env::current_exe() else {
            return;
        };
        let Some(exe) = exe.to_str() else {
            return;
        };
        let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
            return;
        };
        for (start, len) in exe_readonly_ranges(&maps, exe) {
            // SAFETY: the range is a live read-only private file mapping of
            // this process taken from /proc/self/maps; MADV_PAGEOUT only
            // hints the kernel to reclaim clean pages and never changes
            // their contents or the mapping.
            unsafe {
                libc::madvise(start as *mut libc::c_void, len, libc::MADV_PAGEOUT);
            }
        }
    }
}

fn worker_binary() -> Option<PathBuf> {
    env::var("NVB_CAMERA_WORKER")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::current_exe()
                .ok()
                .map(|p| p.with_file_name("nvb-camera-worker"))
                .filter(|p| p.is_file())
        })
}

fn is_real_worker(bin: &Path) -> bool {
    bin.file_name().and_then(|n| n.to_str()) == Some("nvb-camera-worker")
}

/// Start `bin args`, collecting errors/statistics from stderr and, when `preview` is
/// given, JPEG preview frames from stdout.
fn spawn_worker(bin: &Path, args: &[String], preview: Option<PreviewTx>) -> Result<Worker, String> {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        // Stream mode reads pushed camera configs (NDJSON) from stdin.
        .stdin(if preview.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stderr(Stdio::piped())
        .stdout(if preview.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        });
    // The kernel kills the worker when this daemon dies (even on SIGKILL),
    // so a crashed daemon never orphans a process holding the webcam or
    // the virtual camera. Matches die_with_parent() in nvb-camera-worker.
    #[cfg(target_os = "linux")]
    // SAFETY: prctl/getppid/raise are async-signal-safe and touch no memory;
    // the closure runs in the forked child before exec.
    unsafe {
        cmd.pre_exec(|| {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // Parent already died between fork and prctl: do not linger.
            if libc::getppid() == 1 {
                libc::raise(libc::SIGKILL);
            }
            Ok(())
        });
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("worker spawn failed: {e}"))?;
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let mut threads = Vec::new();
    if let Some(err) = child.stderr.take() {
        let log = Arc::clone(&log);
        threads.push(std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                let Ok(mut l) = log.lock() else { break };
                if let Some(stats) = parse_stats(&line) {
                    l.stats = Some(stats);
                } else if !line.trim().is_empty() {
                    eprintln!("camera worker: {line}");
                    if let Some(msg) = line.strip_prefix("error: ") {
                        l.error = msg.to_string();
                    }
                }
            }
        }));
    }
    if let (Some(tx), Some(mut out)) = (preview, child.stdout.take()) {
        threads.push(std::thread::spawn(move || {
            while let Ok(Some(jpeg)) = nvb_core::preview::read_frame(&mut out) {
                tx.send_replace(Some(Arc::new(jpeg)));
            }
            // Worker exited on its own: fall back to the standby slate.
            tx.send_replace(None);
        }));
    }
    let stdin = child.stdin.take();
    Ok(Worker {
        child,
        log,
        threads,
        stdin,
    })
}

/// Shared CUDA-runtime hint for a capture requested with a CUDA-capable
/// backend on a GPU host with no discoverable ONNX Runtime (the worker then
/// silently falls back to `fast_portrait`, so the hint must ride telemetry).
fn runtime_hint_for(requested: &str, gpu_available: bool, ort_found: bool) -> Option<&'static str> {
    if matches!(requested, "auto" | "rvm_cuda" | "onnx_cuda") {
        nvb_core::doctor::cuda_runtime_hint(gpu_available, ort_found)
    } else {
        None
    }
}

fn gpu_available() -> bool {
    nvb_core::devices::probe_capabilities()["gpu"]["available"]
        .as_bool()
        .unwrap_or(false)
}

fn telemetry_error(last_error: &str, runtime_hint: &str) -> String {
    if last_error.is_empty() {
        runtime_hint.to_string()
    } else if !runtime_hint.is_empty() && !last_error.contains(runtime_hint) {
        format!("{last_error}; {runtime_hint}")
    } else {
        last_error.to_string()
    }
}

/// Serialise the camera section as one NDJSON line for the worker's stdin.
fn camera_config_line(cfg: &BroadcastConfig) -> String {
    let mut line = serde_json::to_value(&cfg.camera)
        .map(|v| v.to_string())
        .unwrap_or_default();
    line.push('\n');
    line
}

/// Settings that require a new worker process when they change.
fn capture_signature(cfg: &BroadcastConfig) -> String {
    let c = &cfg.camera;
    format!(
        "{}|{}|{}x{}@{}|{}|{}",
        c.device,
        c.output_device,
        c.width,
        c.height,
        c.fps,
        c.prefer_mjpg,
        cfg.segmentation_backend
    )
}

pub struct CameraController {
    state: CameraState,
    worker: Option<Worker>,
    preview: PreviewTx,
    config_path: PathBuf,
    /// Keep the standby picture on the virtual camera whenever the webcam is off.
    keep_standby: bool,
    signature: String,
    active_input: String,
    active_output: String,
    active_resolution: String,
    last_error: String,
    runtime_hint: String,
    consumer_ticks: u32,
    idle_since: Option<Instant>,
    retry_at: Option<Instant>,
    /// External consumers as of the last monitor tick. Telemetry (polled
    /// at 80 ms over SSE) reads this cache instead of scanning /proc.
    cached_consumers: Vec<CameraConsumer>,
}

impl CameraController {
    pub fn new(preview: PreviewTx, config_path: PathBuf) -> Self {
        Self {
            state: CameraState::Off,
            worker: None,
            preview,
            config_path,
            keep_standby: false,
            signature: String::new(),
            active_input: String::new(),
            active_output: String::new(),
            active_resolution: String::new(),
            last_error: String::new(),
            runtime_hint: String::new(),
            consumer_ticks: 0,
            idle_since: None,
            retry_at: None,
            cached_consumers: Vec::new(),
        }
    }

    fn kill_worker(&mut self) {
        self.runtime_hint.clear();
        if let Some(w) = self.worker.take() {
            w.kill();
        }
        // Cleared after the reader joined so a late frame cannot repopulate the preview.
        self.preview.send_replace(None);
        reclaim_heap();
    }

    /// Spawn the webcam worker for the current state.
    fn spawn_capture(&mut self, cfg: &BroadcastConfig, preview_only: bool) -> Result<(), String> {
        self.kill_worker();
        self.signature = capture_signature(cfg);
        self.active_resolution = format!(
            "{}x{}@{}",
            cfg.camera.width, cfg.camera.height, cfg.camera.fps
        );
        let Some(bin) = worker_binary() else {
            return Err("nvb-camera-worker binary not found next to the daemon".to_string());
        };
        let real = is_real_worker(&bin);
        let (w, h) = (cfg.camera.width.to_string(), cfg.camera.height.to_string());
        let mut args: Vec<String> = Vec::new();
        if preview_only {
            self.active_input = cfg.camera.device.clone();
            self.active_output.clear();
            args.extend(
                [
                    "hold",
                    "--backend",
                    &cfg.segmentation_backend,
                    "--width",
                    &w,
                    "--height",
                    &h,
                ]
                .map(String::from),
            );
        } else {
            let (input, output) = resolve_camera_devices(
                &cfg.camera.device,
                &cfg.camera.output_device,
                &list_v4l2_sysfs_devices(),
            )?;
            args.extend(
                [
                    "stream",
                    "--input",
                    &input,
                    "--output",
                    &output,
                    "--config",
                    &self.config_path.to_string_lossy(),
                    "--width",
                    &w,
                    "--height",
                    &h,
                    "--fps",
                    &cfg.camera.fps.to_string(),
                    "--backend",
                    &cfg.segmentation_backend,
                ]
                .map(String::from),
            );
            if cfg.camera.prefer_mjpg {
                args.push("--mjpeg".to_string());
            }
            self.active_input = input;
            self.active_output = output;
        }
        if !real {
            args.clear();
        }
        // Only stream mode writes framed JPEGs on stdout; `hold` prints text there.
        let preview = (!preview_only && real).then(|| self.preview.clone());
        let worker = spawn_worker(&bin, &args, preview)?;
        self.runtime_hint = runtime_hint_for(
            &cfg.segmentation_backend,
            gpu_available(),
            nvb_video::find_onnxruntime_dylib().is_some(),
        )
        .unwrap_or_default()
        .to_string();
        self.worker = Some(worker);
        Ok(())
    }

    /// Put the standby picture on the virtual camera (no webcam, no GPU).
    fn enter_standby(&mut self, cfg: &BroadcastConfig) {
        self.kill_worker();
        self.state = CameraState::Standby;
        self.consumer_ticks = 0;
        self.idle_since = None;
        let Some(bin) = worker_binary().filter(|b| is_real_worker(b)) else {
            return;
        };
        let output = resolve_camera_devices(
            // Standby never opens the webcam, so any non-auto input placeholder will do.
            "-",
            &cfg.camera.output_device,
            &list_v4l2_sysfs_devices(),
        )
        .map(|(_, o)| o);
        let result = output.and_then(|output| {
            let args = [
                "standby",
                "--output",
                &output,
                "--width",
                &cfg.camera.width.to_string(),
                "--height",
                &cfg.camera.height.to_string(),
            ]
            .map(String::from);
            self.active_output = output.clone();
            spawn_worker(&bin, &args, None)
        });
        match result {
            Ok(w) => self.worker = Some(w),
            Err(e) => {
                self.last_error = format!("standby: {e}");
                self.retry_at = Some(Instant::now() + RETRY_AFTER);
            }
        }
    }

    pub fn start_manual(&mut self, cfg: &BroadcastConfig, preview_only: bool) -> (bool, String) {
        self.last_error.clear();
        self.retry_at = None;
        match self.spawn_capture(cfg, preview_only) {
            Ok(()) => {
                self.state = self.state.start_manual();
                (true, "Started camera session".to_string())
            }
            Err(e) => {
                self.fail(cfg, e.clone());
                (false, e)
            }
        }
    }

    fn fail(&mut self, cfg: &BroadcastConfig, error: String) {
        self.last_error = error;
        self.retry_at = Some(Instant::now() + RETRY_AFTER);
        if self.keep_standby {
            self.enter_standby(cfg);
        } else {
            self.kill_worker();
            self.state = CameraState::Off;
        }
    }

    pub fn start_standby(&mut self, cfg: &BroadcastConfig) {
        self.keep_standby = true;
        if !self.state.is_capture_running() {
            self.enter_standby(cfg);
        }
    }

    /// Whether the camera is in standby (drives the monitor poll interval).
    pub fn is_standby(&self) -> bool {
        self.state.is_standby()
    }

    /// The virtual camera currently showing the standby picture.
    pub fn standby_output(&self) -> Option<String> {
        (self.state.is_standby() && self.worker.is_some()).then(|| self.active_output.clone())
    }

    pub fn stop(&mut self, cfg: &BroadcastConfig) {
        self.last_error.clear();
        if self.keep_standby {
            self.enter_standby(cfg);
        } else {
            self.kill_worker();
            self.state = CameraState::Off;
        }
    }

    pub fn shutdown(&mut self) {
        self.keep_standby = false;
        self.kill_worker();
        self.state = self.state.shutdown();
    }

    /// Push the current camera config to the running worker instantly
    /// (NDJSON line on its stdin). No-op when no stream worker is running.
    pub fn push_camera_config(&mut self, cfg: &BroadcastConfig) {
        if let Some(w) = self.worker.as_mut() {
            if let Some(stdin) = w.stdin.as_mut() {
                let _ = stdin.write_all(camera_config_line(cfg).as_bytes());
                let _ = stdin.flush();
            }
        }
    }

    /// Restart the webcam worker if a setting it only reads at start-up changed.
    pub fn apply_config(&mut self, cfg: &BroadcastConfig) {
        if self.state.is_capture_running()
            && !self.active_output.is_empty()
            && self.signature != capture_signature(cfg)
        {
            self.last_error.clear();
            if let Err(e) = self.spawn_capture(cfg, false) {
                self.fail(cfg, e);
            }
        }
    }

    fn consumers(&self) -> Vec<CameraConsumer> {
        if self.active_output.is_empty() || !Path::new(&self.active_output).exists() {
            return Vec::new();
        }
        // Our own daemon, workers and ffmpeg children also hold the virtual camera open.
        let ours = process_tree(std::process::id(), Path::new("/proc"));
        list_loopback_consumers(&self.active_output, Some(&ours), Path::new("/proc"))
            .into_iter()
            .map(|c| CameraConsumer {
                pid: c.pid,
                comm: c.comm,
            })
            .collect()
    }

    /// Periodic supervision: notice dead workers and wake/release the webcam on demand.
    pub fn tick(&mut self, cfg: &BroadcastConfig) {
        // Refresh the consumer cache once per monitor tick; telemetry()
        // (80 ms SSE) reads the cache instead of rescanning /proc.
        self.cached_consumers = self.consumers();
        let died = match self.worker.as_mut() {
            Some(w) => w.child.try_wait().ok().flatten(),
            None => None,
        };
        if let Some(status) = died {
            let worker = self.worker.take().expect("worker checked above");
            let log = Arc::clone(&worker.log);
            worker.kill();
            let mut error = log.lock().map(|l| l.error.clone()).unwrap_or_default();
            if error.is_empty() {
                error = format!("camera worker exited unexpectedly ({status})");
            }
            self.fail(cfg, error);
            return;
        }
        if self.retry_at.is_some_and(|t| Instant::now() < t) {
            return;
        }
        if self.state.is_standby() && self.worker.is_none() && self.keep_standby {
            self.retry_at = None;
            self.enter_standby(cfg);
            return;
        }
        if !self.keep_standby || self.state.is_manual_active() {
            return;
        }
        if self.state.is_on_demand_active() && !cfg.camera.on_demand {
            self.enter_standby(cfg);
            return;
        }
        let count = self.cached_consumers.len();
        self.consumer_ticks = if count > 0 {
            self.consumer_ticks.saturating_add(1)
        } else {
            0
        };
        if count > 0 {
            self.idle_since = None;
        } else {
            self.idle_since.get_or_insert_with(Instant::now);
        }
        if self.state.is_standby() && self.consumer_ticks < WAKE_TICKS {
            return;
        }
        let idle_limit = Duration::from_secs_f64(cfg.camera.idle_timeout_sec.clamp(0.0, 60.0));
        let expired = self.idle_since.is_some_and(|t| t.elapsed() >= idle_limit);
        let next = self
            .state
            .on_consumers_observed(count, expired, cfg.camera.on_demand);
        match (self.state.is_capture_running(), next.is_capture_running()) {
            (false, true) => {
                self.last_error.clear();
                match self.spawn_capture(cfg, false) {
                    Ok(()) => self.state = next,
                    Err(e) => self.fail(cfg, e),
                }
            }
            (true, false) => self.enter_standby(cfg),
            _ => self.state = next,
        }
    }

    pub fn telemetry(&self, cfg: &BroadcastConfig) -> CameraTelemetry {
        let running = self.state.is_capture_running();
        let stats = self
            .worker
            .as_ref()
            .and_then(|w| w.log.lock().ok().and_then(|l| l.stats.clone()))
            .filter(|_| running);
        let idle = if running { "loading" } else { "standby" };
        let (fps, segmentation, face) = match stats {
            Some(s) => (s.fps, s.segmentation, s.face),
            None => (0.0, idle.to_string(), idle.to_string()),
        };
        CameraTelemetry {
            running,
            fps,
            input: self.active_input.clone(),
            output: self.active_output.clone(),
            resolution: self.active_resolution.clone(),
            segmentation_backend: segmentation,
            face_backend: face,
            last_error: telemetry_error(&self.last_error, &self.runtime_hint),
            on_demand: cfg.camera.on_demand,
            idle_timeout_sec: cfg.camera.idle_timeout_sec,
            on_demand_active: self.state.is_on_demand_active(),
            external_consumers: self.cached_consumers.clone(),
            standby_active: self.state.is_standby(),
        }
    }
}

impl Drop for CameraController {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::watch;

    /// A worker that exits at once must surface as a stopped camera with its error text.
    #[test]
    fn dead_worker_is_reported_not_shown_as_running() {
        let mut cam = CameraController::new(watch::channel(None).0, PathBuf::from("/nonexistent"));
        let w = spawn_worker(
            Path::new("/bin/sh"),
            &["-c".into(), "echo 'error: webcam gone' >&2; exit 1".into()],
            None,
        )
        .unwrap();
        cam.worker = Some(w);
        cam.state = CameraState::ManualActive;
        let cfg = BroadcastConfig::default();
        for _ in 0..200 {
            cam.tick(&cfg);
            if cam.worker.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let t = cam.telemetry(&cfg);
        assert!(!t.running);
        assert_eq!(t.last_error, "webcam gone");
    }

    /// A worker spawned by a process that exits must be killed by the kernel
    /// (PR_SET_PDEATHSIG), never orphaned. The inner run (env-gated) spawns
    /// `sleep` through spawn_worker and exits; the outer run asserts the
    /// sleep pid disappears.
    #[cfg(target_os = "linux")]
    #[test]
    fn worker_dies_with_parent_via_pdeathsig() {
        if std::env::var_os("NVB_TEST_PDEATHSIG_SPAWNER").is_some() {
            let w = spawn_worker(Path::new("sleep"), &["30".to_string()], None)
                .expect("spawn sleep worker");
            eprintln!("NVB_WORKER_PID={}", w.child.id());
            std::process::exit(0);
        }
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .args([
                "camera::tests::worker_dies_with_parent_via_pdeathsig",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("NVB_TEST_PDEATHSIG_SPAWNER", "1")
            .output()
            .expect("run spawner test binary");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let pid: u32 = text
            .split("NVB_WORKER_PID=")
            .nth(1)
            .and_then(|rest| {
                rest.split_whitespace()
                    .next()?
                    .trim_matches(|c: char| !c.is_ascii_digit())
                    .parse()
                    .ok()
            })
            .unwrap_or_else(|| panic!("spawner did not report a worker pid:\n{text}"));
        let deadline = Instant::now() + Duration::from_secs(5);
        while Path::new(&format!("/proc/{pid}")).exists() {
            assert!(
                Instant::now() < deadline,
                "worker pid {pid} orphaned after parent exit"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    #[test]
    fn exe_readonly_ranges_selects_only_private_readonly_exe_mappings() {
        let exe = "/opt/nv/nvb-daemon";
        let maps = "\
55a000000000-55a000100000 r--p 00000000 00:26 1 /opt/nv/nvb-daemon
55a000100000-55a000300000 r-xp 00100000 00:26 1 /opt/nv/nvb-daemon
55a000300000-55a000310000 rw-p 00300000 00:26 1 /opt/nv/nvb-daemon
55a000400000-55a000500000 r--p 00000000 00:26 2 /usr/lib/libc.so.6
7f0000000000-7f0000100000 r--s 00000000 00:26 1 /opt/nv/nvb-daemon
7f1000000000-7f1000100000 rw-p 00000000 00:00 0
";
        assert_eq!(
            exe_readonly_ranges(maps, exe),
            vec![(0x55a0_0000_0000, 0x10_0000), (0x55a0_0010_0000, 0x20_0000)]
        );
    }

    #[test]
    fn reclaim_idle_memory_is_callable() {
        reclaim_idle_memory();
    }

    #[test]
    fn reclaim_heap_is_callable() {
        reclaim_heap();
    }

    #[test]
    fn runtime_hint_only_for_cuda_requests_on_gpu_without_ort() {
        use nvb_core::doctor::CUDA_RUNTIME_HINT;
        assert_eq!(
            runtime_hint_for("auto", true, false),
            Some(CUDA_RUNTIME_HINT)
        );
        assert_eq!(
            runtime_hint_for("rvm_cuda", true, false),
            Some(CUDA_RUNTIME_HINT)
        );
        assert_eq!(runtime_hint_for("fast_portrait", true, false), None);
        assert_eq!(runtime_hint_for("rvm_cpu", true, false), None);
        assert_eq!(runtime_hint_for("auto", true, true), None);
        assert_eq!(runtime_hint_for("auto", false, false), None);
    }

    #[test]
    fn telemetry_error_surfaces_hint_without_duplicating_it() {
        use nvb_core::doctor::CUDA_RUNTIME_HINT;
        assert_eq!(
            telemetry_error("webcam gone", CUDA_RUNTIME_HINT),
            format!("webcam gone; {CUDA_RUNTIME_HINT}")
        );
        assert_eq!(telemetry_error("", CUDA_RUNTIME_HINT), CUDA_RUNTIME_HINT);
        assert_eq!(
            telemetry_error(CUDA_RUNTIME_HINT, CUDA_RUNTIME_HINT),
            CUDA_RUNTIME_HINT
        );
        assert_eq!(telemetry_error("webcam gone", ""), "webcam gone");
        assert_eq!(telemetry_error("", ""), "");
    }

    #[test]
    fn telemetry_reads_cached_consumers_without_rescanning() {
        let mut cam = CameraController::new(watch::channel(None).0, PathBuf::from("/nonexistent"));
        // No active output device exists, so a live scan would return [].
        // Telemetry must serve the tick-refreshed cache instead.
        cam.cached_consumers = vec![CameraConsumer {
            pid: 4242,
            comm: "firefox".to_string(),
        }];
        let t = cam.telemetry(&BroadcastConfig::default());
        assert_eq!(t.external_consumers.len(), 1);
        assert_eq!(t.external_consumers[0].pid, 4242);
        assert_eq!(t.external_consumers[0].comm, "firefox");
    }

    #[test]
    fn camera_config_line_is_newline_delimited_camera_json() {
        let mut cfg = BroadcastConfig::default();
        cfg.camera.mirror = true;
        cfg.camera.split_position = 0.25;
        let line = camera_config_line(&cfg);
        assert!(line.ends_with('\n'));
        assert_eq!(line.matches('\n').count(), 1);
        let v: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(v["mirror"], true);
        assert_eq!(v["split_position"], 0.25);
    }

    #[test]
    fn restart_signature_tracks_capture_settings_only() {
        let mut cfg = BroadcastConfig::default();
        let a = capture_signature(&cfg);
        cfg.camera.mirror = true;
        assert_eq!(a, capture_signature(&cfg), "effects reload live");
        cfg.camera.width = 640;
        assert_ne!(a, capture_signature(&cfg));
    }
}
