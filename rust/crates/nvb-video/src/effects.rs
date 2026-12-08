//! Pure-Rust GPU-accelerated (ONNX Runtime RVM CUDA/CPU) and fixed-point
//! camera effects pipeline (`nvb-video`).
//!
//! Zero OpenCV, MediaPipe, or Python runtime dependencies:
//!   - Portrait matting: `ort` 2.x (`load-dynamic`) running `rvm_mobilenetv3_fp32.onnx`
//!     on RTX CUDA (`CUDAExecutionProvider`) -> CPU (`CPUExecutionProvider`) ->
//!     `fast_portrait` pure-Rust fallback when ONNX Runtime or model is absent.
//!   - Video effects: `background_blur` (performance/quality), `background_replace`,
//!     `background_remove`, `auto_frame`, `video_noise_removal` (edge-preserving
//!     spatial + motion-aware temporal filter), `virtual_key_light`, `vignette`,
//!     `mirror`, and `split_preview`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use nvb_core::models::model_path;
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::value::TensorRef;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Packed 8-bit RGB24 video frame.
#[derive(Debug, Clone)]
pub struct RgbFrame {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbFrame {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0u8; width * height * 3],
        }
    }

    pub fn from_rgb_vec(width: usize, height: usize, data: Vec<u8>) -> Option<Self> {
        if data.len() == width * height * 3 {
            Some(Self {
                width,
                height,
                data,
            })
        } else {
            None
        }
    }

    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let img = image::open(path)
            .map_err(|e| format!("failed opening image '{}': {e}", path.display()))?
            .to_rgb8();
        let (w, h) = img.dimensions();
        Ok(Self {
            width: w as usize,
            height: h as usize,
            data: img.into_raw(),
        })
    }

    pub fn save_png(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let img =
            image::RgbImage::from_raw(self.width as u32, self.height as u32, self.data.clone())
                .ok_or_else(|| "invalid RGB buffer dimensions".to_string())?;
        img.save(path).map_err(|e| e.to_string())
    }

    /// Pack RGB24 frame into V4L2 YUYV (4:2:2) bytes for `v4l2loopback` output.
    /// Row-parallel; per-pixel math identical to the original serial loop
    /// (odd trailing pixels dropped, as before).
    pub fn to_yuyv(&self) -> Vec<u8> {
        let pairs = self.width / 2;
        let row_bytes = pairs * 4;
        let mut out = vec![0u8; row_bytes * self.height];
        if row_bytes == 0 || self.data.len() < self.width * self.height * 3 {
            return out;
        }
        let src = &self.data;
        out.par_chunks_mut(row_bytes.max(1))
            .enumerate()
            .for_each(|(row, out_row)| {
                let row_off = row * self.width * 3;
                for (pi, chunk) in out_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let i0 = row_off + pi * 6;
                    let (r0, g0, b0) = (
                        i32::from(src[i0]),
                        i32::from(src[i0 + 1]),
                        i32::from(src[i0 + 2]),
                    );
                    let (r1, g1, b1) = (
                        i32::from(src[i0 + 3]),
                        i32::from(src[i0 + 4]),
                        i32::from(src[i0 + 5]),
                    );
                    chunk[0] =
                        (((66 * r0 + 129 * g0 + 25 * b0 + 128) >> 8) + 16).clamp(0, 255) as u8;
                    chunk[2] =
                        (((66 * r1 + 129 * g1 + 25 * b1 + 128) >> 8) + 16).clamp(0, 255) as u8;
                    let ra = (r0 + r1) >> 1;
                    let ga = (g0 + g1) >> 1;
                    let ba = (b0 + b1) >> 1;
                    chunk[1] =
                        (((-38 * ra - 74 * ga + 112 * ba + 128) >> 8) + 128).clamp(0, 255) as u8;
                    chunk[3] =
                        (((112 * ra - 94 * ga - 18 * ba + 128) >> 8) + 128).clamp(0, 255) as u8;
                }
            });
        out
    }
}

/// Configuration snapshot matching Python `camera_cfg` JSON passed to `VideoEffectsPipeline`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CameraEffectsConfig {
    pub mirror: bool,
    pub split_preview: bool,
    pub split_position: f32,
    pub blur_enabled: bool,
    pub blur_strength: f32,
    pub blur_mode: String,
    pub replace_enabled: bool,
    pub replace_preset: String,
    pub replace_image_path: String,
    pub remove_enabled: bool,
    pub remove_chroma_color: String,
    pub auto_frame_enabled: bool,
    pub auto_frame_zoom: f32,
    pub eye_contact_enabled: bool,
    pub eye_contact_strength: f32,
    pub eye_contact_look_away: bool,
    pub video_noise_removal_enabled: bool,
    pub video_noise_removal_strength: f32,
    pub key_light_enabled: bool,
    pub key_light_warmth: f32,
    pub key_light_intensity: f32,
    pub vignette_enabled: bool,
    pub vignette_strength: f32,
    pub vignette_face_tracking: bool,
}

impl CameraEffectsConfig {
    pub fn from_json_value(val: &Value) -> Self {
        let mut cfg = Self {
            split_position: 0.5,
            blur_strength: 0.7,
            blur_mode: "quality".to_string(),
            replace_preset: "studio_dark".to_string(),
            remove_chroma_color: "#00ff00".to_string(),
            auto_frame_zoom: 0.35,
            video_noise_removal_strength: 0.6,
            key_light_warmth: 0.5,
            key_light_intensity: 0.55,
            vignette_strength: 0.4,
            vignette_face_tracking: true,
            eye_contact_strength: 0.7,
            eye_contact_look_away: true,
            ..Self::default()
        };
        let Some(obj) = val.as_object() else {
            return cfg;
        };
        cfg.mirror = obj.get("mirror").and_then(Value::as_bool).unwrap_or(false);
        cfg.split_preview = obj
            .get("split_preview")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if let Some(p) = obj.get("split_position").and_then(Value::as_f64) {
            cfg.split_position = (p as f32).clamp(0.05, 0.95);
        }
        if let Some(eff) = obj.get("effects").and_then(Value::as_object) {
            if let Some(e) = eff.get("background_blur").and_then(Value::as_object) {
                cfg.blur_enabled = e.get("enabled").and_then(Value::as_bool).unwrap_or(false);
                if let Some(s) = e.get("strength").and_then(Value::as_f64) {
                    cfg.blur_strength = (s as f32).clamp(0.0, 1.0);
                }
                if let Some(m) = e.get("mode").and_then(Value::as_str) {
                    cfg.blur_mode = m.to_string();
                }
            }
            if let Some(e) = eff.get("background_replace").and_then(Value::as_object) {
                cfg.replace_enabled = e.get("enabled").and_then(Value::as_bool).unwrap_or(false);
                if let Some(p) = e.get("preset").and_then(Value::as_str) {
                    cfg.replace_preset = p.to_string();
                }
                if let Some(p) = e.get("imagePath").and_then(Value::as_str) {
                    cfg.replace_image_path = p.to_string();
                }
            }
            if let Some(e) = eff.get("background_remove").and_then(Value::as_object) {
                cfg.remove_enabled = e.get("enabled").and_then(Value::as_bool).unwrap_or(false);
                if let Some(c) = e.get("chromaColor").and_then(Value::as_str) {
                    cfg.remove_chroma_color = c.to_string();
                }
            }
            if let Some(e) = eff.get("eye_contact").and_then(Value::as_object) {
                cfg.eye_contact_enabled =
                    e.get("enabled").and_then(Value::as_bool).unwrap_or(false);
                if let Some(v) = e.get("strength").and_then(Value::as_f64) {
                    cfg.eye_contact_strength = (v as f32).clamp(0.0, 1.0);
                }
                if let Some(v) = e.get("lookAway").and_then(Value::as_bool) {
                    cfg.eye_contact_look_away = v;
                }
            }
            if let Some(e) = eff.get("auto_frame").and_then(Value::as_object) {
                cfg.auto_frame_enabled = e.get("enabled").and_then(Value::as_bool).unwrap_or(false);
                if let Some(z) = e.get("zoom").and_then(Value::as_f64) {
                    cfg.auto_frame_zoom = (z as f32).clamp(0.0, 1.0);
                }
            }
            if let Some(e) = eff.get("video_noise_removal").and_then(Value::as_object) {
                cfg.video_noise_removal_enabled =
                    e.get("enabled").and_then(Value::as_bool).unwrap_or(false);
                if let Some(s) = e.get("strength").and_then(Value::as_f64) {
                    cfg.video_noise_removal_strength = (s as f32).clamp(0.0, 1.0);
                }
            }
            if let Some(e) = eff.get("virtual_key_light").and_then(Value::as_object) {
                cfg.key_light_enabled = e.get("enabled").and_then(Value::as_bool).unwrap_or(false);
                if let Some(w) = e.get("warmth").and_then(Value::as_f64) {
                    cfg.key_light_warmth = (w as f32).clamp(0.0, 1.0);
                }
                if let Some(i) = e.get("intensity").and_then(Value::as_f64) {
                    cfg.key_light_intensity = (i as f32).clamp(0.0, 1.0);
                }
            }
            if let Some(e) = eff.get("vignette").and_then(Value::as_object) {
                cfg.vignette_enabled = e.get("enabled").and_then(Value::as_bool).unwrap_or(false);
                if let Some(s) = e.get("strength").and_then(Value::as_f64) {
                    cfg.vignette_strength = (s as f32).clamp(0.0, 1.0);
                }
                if let Some(ft) = e.get("faceTracking").and_then(Value::as_bool) {
                    cfg.vignette_face_tracking = ft;
                }
            }
        }
        cfg
    }
}

pub fn parse_hex_color(hex_str: &str) -> [u8; 3] {
    let s = hex_str.trim().trim_start_matches('#');
    if s.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..2], 16),
            u8::from_str_radix(&s[2..4], 16),
            u8::from_str_radix(&s[4..6], 16),
        ) {
            return [r, g, b];
        }
    }
    [0, 255, 0]
}

#[derive(Debug, Clone, Copy)]
pub struct FaceBox {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

/// Fast damped face tracker using YCbCr skin-tone cluster detection (<0.2 ms per 720p frame).
pub struct AutoFrameTracker {
    pub cx: f32,
    pub cy: f32,
    deadzone: f32,
    damping: f32,
}

impl Default for AutoFrameTracker {
    fn default() -> Self {
        Self {
            cx: 0.5,
            cy: 0.45,
            deadzone: 0.02,
            damping: 0.14,
        }
    }
}

impl AutoFrameTracker {
    pub fn detect_face(&self, frame: &RgbFrame) -> Option<FaceBox> {
        self.detect_face_with_alpha(frame, None)
    }

    /// Seed a face-sized box from the densest/compactest skin cluster on an
    /// 80x45 sampling grid, instead of the global bbox of every skin pixel
    /// (which saturates on normal rooms). When `alpha` (full-res matte from
    /// the previous frame) is supplied, skin samples outside the foreground
    /// silhouette are ignored.
    pub fn detect_face_with_alpha(
        &self,
        frame: &RgbFrame,
        alpha: Option<&[f32]>,
    ) -> Option<FaceBox> {
        self.skin_candidates(frame, alpha).into_iter().next()
    }

    /// Ranked face-like cluster candidates (best first); falls back to the
    /// largest cluster (clamped face-sized) when nothing is face-like.
    pub fn detect_face_candidates(
        &self,
        frame: &RgbFrame,
        alpha: Option<&[f32]>,
        max_n: usize,
    ) -> Vec<FaceBox> {
        self.skin_candidates(frame, alpha)
            .into_iter()
            .take(max_n)
            .collect()
    }

    fn skin_candidates(&self, frame: &RgbFrame, alpha: Option<&[f32]>) -> Vec<FaceBox> {
        let w = frame.width;
        let h = frame.height;
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let step_x = (w / 80).max(1);
        let step_y = (h / 45).max(1);
        let gw = w.div_ceil(step_x);
        let gh = h.div_ceil(step_y);
        let use_alpha = alpha.is_some_and(|a| a.len() == w * h);
        let mut skin = vec![false; gw * gh];
        let mut total = 0u32;
        for gy in 0..gh {
            let y = (gy * step_y).min(h - 1);
            let row = y * w * 3;
            for gx in 0..gw {
                let x = (gx * step_x).min(w - 1);
                let idx = row + x * 3;
                let r = f32::from(frame.data[idx]);
                let g = f32::from(frame.data[idx + 1]);
                let b = f32::from(frame.data[idx + 2]);
                let yy = 0.299 * r + 0.587 * g + 0.114 * b;
                let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
                let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
                let is_skin =
                    yy > 60.0 && (77.0..=127.0).contains(&cb) && (133.0..=173.0).contains(&cr);
                let in_fg = !use_alpha || alpha.is_none_or(|a| a[y * w + x] > 0.45);
                if is_skin && in_fg {
                    skin[gy * gw + gx] = true;
                    total += 1;
                }
            }
        }
        if total < 12 {
            return Vec::new();
        }
        // Connected components (4-connectivity), scored by how face-like
        // they are: solid fill, pixel aspect near a face (~0.85), upper
        // frame position, away from the extreme edges. Warm objects (wood,
        // oranges) pass the skin test but fail these priors.
        let mut seen = vec![false; gw * gh];
        let mut scored: Vec<(f32, FaceBox)> = Vec::new();
        let mut largest: Option<(usize, FaceBox)> = None;
        for start in 0..gw * gh {
            if seen[start] || !skin[start] {
                continue;
            }
            let (mut count, mut sum_x, mut sum_y) = (0usize, 0.0_f32, 0.0_f32);
            let (mut x0, mut x1, mut y0, mut y1) = (gw, 0usize, gh, 0usize);
            let mut stack = vec![start];
            seen[start] = true;
            while let Some(cell) = stack.pop() {
                let (cx, cy) = (cell % gw, cell / gw);
                count += 1;
                sum_x += cx as f32;
                sum_y += cy as f32;
                x0 = x0.min(cx);
                x1 = x1.max(cx);
                y0 = y0.min(cy);
                y1 = y1.max(cy);
                for (nx, ny) in [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ] {
                    if nx < gw && ny < gh {
                        let n = ny * gw + nx;
                        if skin[n] && !seen[n] {
                            seen[n] = true;
                            stack.push(n);
                        }
                    }
                }
            }
            if count < 8 {
                continue;
            }
            let bw = (x1 - x0 + 1) as f32;
            let bh = (y1 - y0 + 1) as f32;
            let fw = bw / gw as f32;
            let fh = bh / gh as f32;
            let bcx = (sum_x / count as f32 + 0.5) / gw as f32;
            let bcy = (sum_y / count as f32 + 0.5) / gh as f32;
            let bbox = FaceBox {
                cx: bcx.clamp(0.05, 0.95),
                cy: bcy.clamp(0.05, 0.95),
                w: (((x1 - x0 + 1) as f32 * step_x as f32) / w as f32).clamp(0.08, 0.40),
                h: (((y1 - y0 + 1) as f32 * step_y as f32) / h as f32).clamp(0.10, 0.50),
            };
            if largest.is_none_or(|l| count > l.0) {
                largest = Some((count, bbox));
            }
            let face_sized =
                (0.05..=0.45).contains(&fw) && (0.08..=0.60).contains(&fh) && bcy <= 0.80;
            if !face_sized {
                continue;
            }
            let fill = count as f32 / (bw * bh).max(1.0);
            if fill < 0.25 {
                continue;
            }
            let aspect_px = (bw * step_x as f32) / (bh * step_y as f32).max(1.0);
            let aspect_bonus = (-(((aspect_px - 0.85) / 0.35).powi(2))).exp();
            let upper_bonus = (1.0 - bcy.clamp(0.0, 1.0)).powf(1.5) * (bcy / 0.25).clamp(0.0, 1.0);
            let x_bonus = 1.0 - (bcx - 0.5).abs();
            let score = count as f32 * fill * fill * aspect_bonus * upper_bonus * x_bonus;
            scored.push((score, bbox));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut out: Vec<FaceBox> = scored.into_iter().map(|(_, b)| b).collect();
        if out.is_empty() {
            if let Some((_, bbox)) = largest {
                out.push(bbox);
            }
        }
        out
    }

    pub fn update(&mut self, face: Option<FaceBox>) -> (f32, f32) {
        if let Some(f) = face {
            let dx = f.cx - self.cx;
            let dy = f.cy - self.cy;
            if dx.abs() > self.deadzone {
                self.cx += dx * self.damping;
            }
            if dy.abs() > self.deadzone {
                self.cy += dy * self.damping;
            }
        } else {
            self.cx += (0.5 - self.cx) * 0.03;
            self.cy += (0.45 - self.cy) * 0.03;
        }
        self.cx = self.cx.clamp(0.15, 0.85);
        self.cy = self.cy.clamp(0.15, 0.85);
        (self.cx, self.cy)
    }
}

/// Face-sized box over the head region (upper part) of an alpha silhouette.
pub fn alpha_head_box(width: usize, height: usize, alpha: &[f32]) -> Option<FaceBox> {
    if width == 0 || height == 0 || alpha.len() != width * height {
        return None;
    }
    let (mut x0, mut x1, mut y0, mut y1, mut count) = (width, 0usize, height, 0usize, 0usize);
    for y in 0..height {
        let row = &alpha[y * width..(y + 1) * width];
        for (x, &a) in row.iter().enumerate() {
            if a > 0.5 {
                count += 1;
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
    }
    if count < width * height / 50 {
        return None;
    }
    let bw = (x1 - x0 + 1) as f32 / width as f32;
    let bh = (y1 - y0 + 1) as f32 / height as f32;
    Some(FaceBox {
        cx: ((x0 + x1) as f32 * 0.5 + 0.5) / width as f32,
        cy: (y0 as f32 + bh * 0.20 * height as f32) / height as f32,
        w: (bw * 0.55).clamp(0.14, 0.42),
        h: (bh * 0.42).clamp(0.16, 0.52),
    })
}

static ORT_ENV: OnceLock<Option<Environment>> = OnceLock::new();

/// First `libonnxruntime.so*` regular file directly inside `dir`.
fn lib_in_dir(dir: &Path) -> Option<PathBuf> {
    let mut hits: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("libonnxruntime.so")
        })
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    hits.sort();
    hits.into_iter().next()
}

/// Paths of `libonnxruntime.so*` listed in `ldconfig -p` output.
pub fn parse_ldconfig_ort(output: &str) -> Vec<PathBuf> {
    output
        .lines()
        .filter(|l| l.trim_start().starts_with("libonnxruntime.so"))
        .filter_map(|l| l.split("=>").nth(1))
        .map(|p| PathBuf::from(p.trim()))
        .collect()
}

/// Search order: `$ORT_DYLIB_PATH` -> `<ort_dir>/lib` (provisioned by
/// `nvb-cli download-models --runtime`) -> system (`ldconfig -p` hits, then
/// `$LD_LIBRARY_PATH` / standard library directories passed in by the caller).
pub fn find_onnxruntime_dylib_in(
    explicit: Option<&str>,
    ort_dir: &Path,
    ldconfig_hits: &[PathBuf],
    system_dirs: &[PathBuf],
) -> Option<PathBuf> {
    if let Some(p) = explicit
        .map(|e| PathBuf::from(e.trim()))
        .filter(|p| p.is_file())
    {
        return Some(p);
    }
    if let Some(p) = lib_in_dir(&ort_dir.join("lib")) {
        return Some(p);
    }
    if let Some(p) = ldconfig_hits.iter().find(|p| p.is_file()) {
        return Some(p.clone());
    }
    system_dirs.iter().find_map(|d| lib_in_dir(d))
}

/// Locate `libonnxruntime.so*` dynamically at runtime (zero build-time ONNX dependency).
pub fn find_onnxruntime_dylib() -> Option<PathBuf> {
    let explicit = env::var("ORT_DYLIB_PATH").ok();
    let ort_dir = nvb_core::models::ort_dir();
    // Only consult ldconfig when the cheaper locations miss.
    if let Some(p) = find_onnxruntime_dylib_in(explicit.as_deref(), &ort_dir, &[], &[]) {
        return Some(p);
    }
    let ld = std::process::Command::new("ldconfig")
        .arg("-p")
        .output()
        .map(|o| parse_ldconfig_ort(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_default();
    let mut sys: Vec<PathBuf> = Vec::new();
    if let Ok(ld_library_path) = env::var("LD_LIBRARY_PATH") {
        sys.extend(
            ld_library_path
                .split(':')
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
        );
    }
    sys.extend([
        PathBuf::from("/usr/lib64"),
        PathBuf::from("/usr/lib"),
        PathBuf::from("/usr/local/lib"),
    ]);
    find_onnxruntime_dylib_in(None, &ort_dir, &ld, &sys)
}

/// Directories holding CUDA/cuDNN libraries that ship next to `dylib`.
fn cuda_library_dirs(dylib: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(dir) = dylib.parent() {
        // `download-models --runtime` layout: <ort>/lib and <ort>/cuda.
        dirs.extend(dir.parent().map(|p| p.join("cuda")));
        // Runtime-wheel layout: <root>/nvidia/*/lib next to the ORT tree.
        if let Some(nvidia) = dir.ancestors().nth(2).map(|p| p.join("nvidia")) {
            if let Ok(entries) = std::fs::read_dir(nvidia) {
                dirs.extend(entries.flatten().map(|e| e.path().join("lib")));
            }
        }
    }
    dirs.retain(|d| d.is_dir());
    dirs
}

/// Load bundled CUDA libraries so the CUDA provider can resolve them. Libraries
/// depend on each other, so retry until a pass makes no progress.
fn preload_cuda_libraries(dylib: &Path) {
    let mut pending: Vec<std::ffi::CString> = cuda_library_dirs(dylib)
        .iter()
        .filter_map(|d| std::fs::read_dir(d).ok())
        .flat_map(|rd| rd.flatten().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("lib") && n.contains(".so"))
        })
        .filter_map(|p| std::ffi::CString::new(p.into_os_string().into_encoded_bytes()).ok())
        .collect();
    loop {
        let before = pending.len();
        pending.retain(|path| {
            // SAFETY: `path` is a valid NUL-terminated string; the handle is kept open
            // for the life of the process on purpose.
            unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) }.is_null()
        });
        if pending.is_empty() || pending.len() == before {
            break;
        }
    }
}

pub(crate) fn get_ort_env() -> Option<&'static Environment> {
    ORT_ENV
        .get_or_init(|| {
            let dylib = find_onnxruntime_dylib()?;
            preload_cuda_libraries(&dylib);
            ort::init_from(&dylib).ok()?.build().ok()
        })
        .as_ref()
}

struct RvmRecurrentState {
    r: [(Vec<usize>, Vec<f32>); 4],
    state_key: Option<(usize, usize, u32)>,
}

impl Default for RvmRecurrentState {
    fn default() -> Self {
        Self {
            r: [
                (vec![1, 1, 1, 1], vec![0.0]),
                (vec![1, 1, 1, 1], vec![0.0]),
                (vec![1, 1, 1, 1], vec![0.0]),
                (vec![1, 1, 1, 1], vec![0.0]),
            ],
            state_key: None,
        }
    }
}

impl RvmRecurrentState {
    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Real neural portrait matting via `ort` (`rvm_mobilenetv3_fp32.onnx`) with pure-Rust fallback.
pub struct PortraitSegmenter {
    pub backend_name: &'static str,
    session: Option<Session>,
    rvm_state: RvmRecurrentState,
    input_nchw_buf: Vec<f32>,
    preferred_backend: String,
    tried_init: bool,
}

impl PortraitSegmenter {
    pub fn new(preferred_backend: &str) -> Self {
        let mut seg = Self::bare(preferred_backend);
        seg.init_backend(preferred_backend);
        seg
    }

    /// Segmenter with no session loaded; `init_backend` runs lazily on
    /// first matte need (see `VideoEffectsPipeline::ensure_backends`).
    pub fn new_deferred(preferred_backend: &str) -> Self {
        Self::bare(preferred_backend)
    }

    fn bare(preferred_backend: &str) -> Self {
        Self {
            backend_name: "fast_portrait",
            session: None,
            rvm_state: RvmRecurrentState::default(),
            input_nchw_buf: Vec::new(),
            preferred_backend: preferred_backend.to_string(),
            tried_init: false,
        }
    }

    fn init_backend(&mut self, preferred: &str) {
        self.tried_init = true;
        if preferred == "fast_portrait" {
            return;
        }
        let Some(rvm_path) = model_path("rvm_mobilenetv3") else {
            return;
        };
        if !rvm_path.is_file() {
            return;
        }
        let Some(ort_env) = get_ort_env() else {
            return;
        };

        // 1. Try RTX CUDA first unless CPU was explicitly requested
        if matches!(preferred, "auto" | "rvm_cuda" | "onnx_cuda") {
            let cuda = Session::builder(ort_env)
                .map_err(|e| e.to_string())
                .and_then(|b| {
                    b.with_execution_providers([ep::CUDA::default().build().error_on_failure()])
                        .map_err(|e| e.to_string())
                })
                .and_then(|mut b| b.commit_from_file(&rvm_path).map_err(|e| e.to_string()));
            match cuda {
                Ok(sess) => {
                    self.session = Some(sess);
                    self.backend_name = "rvm_cuda";
                    return;
                }
                Err(e) => eprintln!("CUDA unavailable, using CPU: {e}"),
            }
        }

        // 2. Fall back to ONNX Runtime CPU Execution Provider
        if matches!(
            preferred,
            "auto" | "rvm_cpu" | "onnx_cpu" | "rvm_cuda" | "onnx_cuda"
        ) {
            if let Ok(builder) = Session::builder(ort_env) {
                if let Ok(mut builder) = builder.with_intra_threads(4) {
                    if let Ok(sess) = builder.commit_from_file(&rvm_path) {
                        self.session = Some(sess);
                        self.backend_name = "rvm_cpu";
                    }
                }
            }
        }
    }

    pub fn reset(&mut self) {
        self.rvm_state.reset();
    }

    /// Compute an `H x W` float32 alpha matte in `[0.0, 1.0]`.
    pub fn segment_alpha(
        &mut self,
        frame: &RgbFrame,
        face: Option<FaceBox>,
        quality: &str,
    ) -> Vec<f32> {
        let w = frame.width;
        let h = frame.height;

        if let Some(ref mut sess) = self.session {
            let tw = if quality == "quality" {
                640usize
            } else {
                480usize
            };
            let th = (((tw * h) / w.max(1)) / 16 * 16).max(160);
            let dr_val: f32 = if self.backend_name == "rvm_cuda" && quality == "quality" {
                0.6
            } else {
                0.4
            };
            let state_key = (tw, th, (dr_val * 100.0) as u32);
            if self.rvm_state.state_key != Some(state_key) {
                self.rvm_state.reset();
                self.rvm_state.state_key = Some(state_key);
            }

            // Bilinear downsample + RGB HWC u8 -> NCHW f32 [0..1] in one fused pass!
            let plane = tw * th;
            self.input_nchw_buf.resize(3 * plane, 0.0);
            let inv255 = 1.0_f32 / 255.0_f32;
            let scale_x = w as f32 / tw as f32;
            let scale_y = h as f32 / th as f32;
            // Row-parallel over (plane, ty) chunks; chunk index k maps to
            // plane = k / th, ty = k % th. Per-element math is unchanged.
            if tw > 0 && th > 0 {
                self.input_nchw_buf
                    .par_chunks_mut(tw)
                    .enumerate()
                    .for_each(|(k, dst_row)| {
                        let c = k / th;
                        let ty = k % th;
                        let sy = ((ty as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (h - 1) as f32);
                        let y0 = sy.floor() as usize;
                        let y1 = (y0 + 1).min(h - 1);
                        let fy = sy - y0 as f32;
                        let row0 = y0 * w * 3;
                        let row1 = y1 * w * 3;
                        for (tx, d) in dst_row.iter_mut().enumerate() {
                            let sx = ((tx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (w - 1) as f32);
                            let x0 = sx.floor() as usize;
                            let x1 = (x0 + 1).min(w - 1);
                            let fx = sx - x0 as f32;
                            let i00 = row0 + x0 * 3;
                            let i10 = row0 + x1 * 3;
                            let i01 = row1 + x0 * 3;
                            let i11 = row1 + x1 * 3;
                            let w00 = (1.0 - fx) * (1.0 - fy);
                            let w10 = fx * (1.0 - fy);
                            let w01 = (1.0 - fx) * fy;
                            let w11 = fx * fy;
                            let val = f32::from(frame.data[i00 + c]) * w00
                                + f32::from(frame.data[i10 + c]) * w10
                                + f32::from(frame.data[i01 + c]) * w01
                                + f32::from(frame.data[i11 + c]) * w11;
                            *d = val * inv255;
                        }
                    });
            }

            // Borrowed tensor views: no per-frame clones of the input or
            // recurrent-state buffers.
            let src_res =
                TensorRef::from_array_view(([1usize, 3, th, tw], self.input_nchw_buf.as_slice()));
            let r1_res = TensorRef::from_array_view((
                self.rvm_state.r[0].0.as_slice(),
                self.rvm_state.r[0].1.as_slice(),
            ));
            let r2_res = TensorRef::from_array_view((
                self.rvm_state.r[1].0.as_slice(),
                self.rvm_state.r[1].1.as_slice(),
            ));
            let r3_res = TensorRef::from_array_view((
                self.rvm_state.r[2].0.as_slice(),
                self.rvm_state.r[2].1.as_slice(),
            ));
            let r4_res = TensorRef::from_array_view((
                self.rvm_state.r[3].0.as_slice(),
                self.rvm_state.r[3].1.as_slice(),
            ));
            let dr = [dr_val];
            let dr_res = TensorRef::from_array_view(([1usize], dr.as_slice()));
            let outputs = match (src_res, r1_res, r2_res, r3_res, r4_res, dr_res) {
                (Ok(src), Ok(r1i), Ok(r2i), Ok(r3i), Ok(r4i), Ok(dr)) => sess
                    .run(ort::inputs![
                        "src" => src,
                        "r1i" => r1i,
                        "r2i" => r2i,
                        "r3i" => r3i,
                        "r4i" => r4i,
                        "downsample_ratio" => dr,
                    ])
                    .ok(),
                _ => None,
            };

            if let Some(outputs) = outputs {
                // Outputs: fgr(0), pha(1), r1o(2), r2o(3), r3o(4), r4o(5)
                if let (Ok((s1, d1)), Ok((s2, d2)), Ok((s3, d3)), Ok((s4, d4))) = (
                    outputs[2].try_extract_tensor::<f32>(),
                    outputs[3].try_extract_tensor::<f32>(),
                    outputs[4].try_extract_tensor::<f32>(),
                    outputs[5].try_extract_tensor::<f32>(),
                ) {
                    self.rvm_state.r = [
                        (s1.iter().map(|&v| v as usize).collect(), d1.to_vec()),
                        (s2.iter().map(|&v| v as usize).collect(), d2.to_vec()),
                        (s3.iter().map(|&v| v as usize).collect(), d3.to_vec()),
                        (s4.iter().map(|&v| v as usize).collect(), d4.to_vec()),
                    ];
                }
                let pha: Option<Vec<f32>> = outputs[1]
                    .try_extract_tensor::<f32>()
                    .ok()
                    .map(|(_, d)| d.to_vec());
                if let Some(pha_data) = pha {
                    if pha_data.len() == tw * th {
                        return resize_f32_bilinear(&pha_data, tw, th, w, h);
                    }
                }
            }
        }

        // Pure-Rust fallback portrait matte (ellipse head + shoulders)
        let cx = face.map_or(0.5, |f| f.cx);
        let cy = face.map_or(0.42, |f| f.cy);
        let fw = face.map_or(0.24, |f| f.w);
        let fh = face.map_or(0.30, |f| f.h);
        let sw = 96usize;
        let sh = ((sw * h) / w.max(1)).max(54);
        let mut small = vec![0.0_f32; sw * sh];
        let head_rx = (sw as f32 * 0.14).max(sw as f32 * fw * 0.72);
        let head_ry = (sh as f32 * 0.19).max(sh as f32 * fh * 0.80);
        let hx = cx * sw as f32;
        let hy = cy * sh as f32;
        let sh_rx = (sw as f32 * 0.34).max(head_rx * 2.35);
        let sy = (sh as f32 * 0.98).min(hy + head_ry * 1.65);
        let sh_ry = sh as f32 * 0.55;

        for py in 0..sh {
            for px in 0..sw {
                let d_head =
                    ((px as f32 - hx) / head_rx).powi(2) + ((py as f32 - hy) / head_ry).powi(2);
                let d_sh = ((px as f32 - hx) / sh_rx).powi(2) + ((py as f32 - sy) / sh_ry).powi(2);
                let d = d_head.min(d_sh);
                let a = (1.0 - (d - 0.85) / 0.30).clamp(0.0, 1.0);
                small[py * sw + px] = a;
            }
        }
        resize_f32_bilinear(&small, sw, sh, w, h)
    }
}

fn resize_f32_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    }
    let mut dst = vec![0.0_f32; dw * dh];
    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;
    dst.par_chunks_mut(dw.max(1))
        .enumerate()
        .for_each(|(y, dst_row)| {
            let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let fy = sy - y0 as f32;
            let row0 = y0 * sw;
            let row1 = y1 * sw;
            for (x, d) in dst_row.iter_mut().enumerate() {
                let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let fx = sx - x0 as f32;
                let v = src[row0 + x0] * (1.0 - fx) * (1.0 - fy)
                    + src[row0 + x1] * fx * (1.0 - fy)
                    + src[row1 + x0] * (1.0 - fx) * fy
                    + src[row1 + x1] * fx * fy;
                *d = v.clamp(0.0, 1.0);
            }
        });
    dst
}

pub(crate) fn resize_rgb_bilinear(src: &RgbFrame, dw: usize, dh: usize) -> RgbFrame {
    if src.width == dw && src.height == dh {
        return src.clone();
    }
    let mut dst = RgbFrame::new(dw, dh);
    let sw = src.width;
    let sh = src.height;
    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;

    if dw == 0 || dh == 0 {
        return dst;
    }
    dst.data
        .par_chunks_mut(dw * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let fy = ((sy - y0 as f32) * 256.0) as u32;
            let ify = 256 - fy;
            let r0 = y0 * sw * 3;
            let r1 = y1 * sw * 3;
            for (x, d) in dst_row.chunks_mut(3).enumerate() {
                let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let fx = ((sx - x0 as f32) * 256.0) as u32;
                let ifx = 256 - fx;
                let w00 = ifx * ify;
                let w10 = fx * ify;
                let w01 = ifx * fy;
                let w11 = fx * fy;
                let i00 = r0 + x0 * 3;
                let i10 = r0 + x1 * 3;
                let i01 = r1 + x0 * 3;
                let i11 = r1 + x1 * 3;
                for (c, dv) in d.iter_mut().enumerate() {
                    let v = u32::from(src.data[i00 + c]) * w00
                        + u32::from(src.data[i10 + c]) * w10
                        + u32::from(src.data[i01 + c]) * w01
                        + u32::from(src.data[i11 + c]) * w11;
                    *dv = ((v + 32_768) >> 16).min(255) as u8;
                }
            }
        });
    dst
}

/// Fast separable box blur (3 passes approximate Gaussian blur in O(N) time!).
pub(crate) fn fast_blur_rgb(src: &RgbFrame, radius: usize) -> RgbFrame {
    let w = src.width;
    let h = src.height;
    if w == 0 || h == 0 {
        return src.clone();
    }
    let r = radius.max(1);
    let mut cur = src.data.clone();
    let mut tmp = vec![0u8; cur.len()];

    for _pass in 0..3 {
        // Horizontal pass with running window sum, row-parallel.
        let win = (2 * r + 1) as u32;
        tmp.par_chunks_mut(w * 3)
            .zip(cur.par_chunks(w * 3))
            .for_each(|(tmp_row, cur_row)| {
                let mut sum = [0u32; 3];
                for dx in -(r as isize)..=(r as isize) {
                    let sx = dx.clamp(0, (w - 1) as isize) as usize;
                    let idx = sx * 3;
                    sum[0] += u32::from(cur_row[idx]);
                    sum[1] += u32::from(cur_row[idx + 1]);
                    sum[2] += u32::from(cur_row[idx + 2]);
                }
                for x in 0..w {
                    let di = x * 3;
                    tmp_row[di] = (sum[0] / win) as u8;
                    tmp_row[di + 1] = (sum[1] / win) as u8;
                    tmp_row[di + 2] = (sum[2] / win) as u8;
                    let old_x = (x as isize - r as isize).clamp(0, (w - 1) as isize) as usize;
                    let new_x = (x as isize + r as isize + 1).clamp(0, (w - 1) as isize) as usize;
                    for c in 0..3 {
                        sum[c] = sum[c] + u32::from(cur_row[new_x * 3 + c])
                            - u32::from(cur_row[old_x * 3 + c]);
                    }
                }
            });

        // Vertical pass, row-parallel window sums (exact integer sums, so
        // results are bit-identical to the serial running-sum version).
        cur.par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(y, cur_row)| {
                for x in 0..w {
                    let mut sum = [0u32; 3];
                    for dy in -(r as isize)..=(r as isize) {
                        let sy =
                            ((y as isize + dy).clamp(0, (h - 1) as isize) as usize) * w * 3 + x * 3;
                        sum[0] += u32::from(tmp[sy]);
                        sum[1] += u32::from(tmp[sy + 1]);
                        sum[2] += u32::from(tmp[sy + 2]);
                    }
                    let di = x * 3;
                    cur_row[di] = (sum[0] / win) as u8;
                    cur_row[di + 1] = (sum[1] / win) as u8;
                    cur_row[di + 2] = (sum[2] / win) as u8;
                }
            });
    }

    RgbFrame {
        width: w,
        height: h,
        data: cur,
    }
}

pub fn build_preset_background(preset: &str, width: usize, height: usize) -> RgbFrame {
    let mut frame = RgbFrame::new(width, height);
    let wf = width.max(1) as f32;
    let hf = height.max(1) as f32;
    for y in 0..height {
        let yn = y as f32 / hf;
        let row = y * width * 3;
        for x in 0..width {
            let xn = x as f32 / wf;
            let (r, g, b) = match preset {
                "neon_green" => {
                    let glow = (-((xn - 0.5).powi(2) / 0.22 + (yn - 0.45).powi(2) / 0.25)).exp();
                    (16.0 + 18.0 * glow, 20.0 + 68.0 * glow, 18.0 + 14.0 * glow)
                }
                "soft_daylight" => {
                    let glow = (-((xn - 0.72).powi(2) / 0.25 + (yn - 0.30).powi(2) / 0.35)).exp();
                    (
                        195.0 - 28.0 * yn + 32.0 * glow,
                        202.0 - 26.0 * yn + 30.0 * glow,
                        212.0 - 20.0 * yn + 26.0 * glow,
                    )
                }
                "office_blur" => {
                    let g1 = (-((xn - 0.22).powi(2) / 0.015 + (yn - 0.34).powi(2) / 0.02)).exp();
                    let g2 = (-((xn - 0.80).powi(2) / 0.02 + (yn - 0.26).powi(2) / 0.025)).exp();
                    (
                        52.0 + 24.0 * (1.0 - yn) + 120.0 * g1 + 90.0 * g2,
                        56.0 + 22.0 * (1.0 - yn) + 95.0 * g1 + 100.0 * g2,
                        66.0 + 18.0 * (1.0 - yn) + 50.0 * g1 + 115.0 * g2,
                    )
                }
                _ => {
                    let glow = (-((xn - 0.5).powi(2) / 0.28 + (yn - 0.42).powi(2) / 0.30)).exp();
                    (22.0 + 28.0 * glow, 24.0 + 30.0 * glow, 28.0 + 34.0 * glow)
                }
            };
            let idx = row + x * 3;
            frame.data[idx] = r.clamp(0.0, 255.0) as u8;
            frame.data[idx + 1] = g.clamp(0.0, 255.0) as u8;
            frame.data[idx + 2] = b.clamp(0.0, 255.0) as u8;
        }
    }
    frame
}

#[cfg(test)]
pub(crate) fn alpha_blend_in_place(fg: &mut RgbFrame, bg: &RgbFrame, alpha: &[f32]) {
    let n_pix = fg.width * fg.height;
    for (i, &av) in alpha.iter().enumerate().take(n_pix) {
        let a = (av.clamp(0.0, 1.0) * 256.0) as u16;
        let inv = 256 - a;
        let p = i * 3;
        fg.data[p] = ((u16::from(fg.data[p]) * a + u16::from(bg.data[p]) * inv) >> 8) as u8;
        fg.data[p + 1] =
            ((u16::from(fg.data[p + 1]) * a + u16::from(bg.data[p + 1]) * inv) >> 8) as u8;
        fg.data[p + 2] =
            ((u16::from(fg.data[p + 2]) * a + u16::from(bg.data[p + 2]) * inv) >> 8) as u8;
    }
}

/// Pure-Rust real-time video effects pipeline matching `nv_broadcast/video_effects.py`.
pub struct VideoEffectsPipeline {
    pub tracker: AutoFrameTracker,
    pub segmenter: PortraitSegmenter,
    pub analyzer: Box<dyn crate::face::FaceAnalyzer>,
    /// Landmarks from the most recent analysed frame (consumed by Auto Frame / Eye Contact).
    pub last_landmarks: Option<crate::face::FaceLandmarks>,
    /// Frames where a face was needed vs. locked (debug/acceptance counter).
    pub face_needed_frames: u64,
    pub face_lock_frames: u64,
    prev_denoise: Option<Vec<u8>>,
    cached_bg_key: Option<(String, String, usize, usize)>,
    cached_bg: Option<RgbFrame>,
    pub last_alpha: std::sync::Arc<Vec<f32>>,
    scratch_small_a: Vec<f32>,
    scratch_small_b: Vec<f32>,
    preferred_backend: String,
    face_loaded: bool,
    defer_backends: bool,
}

impl VideoEffectsPipeline {
    pub fn new(preferred_backend: &str) -> Self {
        Self {
            tracker: AutoFrameTracker::default(),
            segmenter: PortraitSegmenter::new(preferred_backend),
            analyzer: crate::face::build_face_analyzer(Self::face_pref(preferred_backend)),
            last_landmarks: None,
            face_needed_frames: 0,
            face_lock_frames: 0,
            prev_denoise: None,
            cached_bg_key: None,
            cached_bg: None,
            last_alpha: std::sync::Arc::new(Vec::new()),
            scratch_small_a: Vec::new(),
            scratch_small_b: Vec::new(),
            preferred_backend: preferred_backend.to_string(),
            face_loaded: true,
            defer_backends: false,
        }
    }

    /// Pipeline with no ONNX sessions loaded (skin-tracker face fallback,
    /// ellipse matte). Sessions load lazily via `ensure_backends` on the
    /// first frame whose config needs them — used so the stream worker can
    /// forward frames immediately while a full pipeline builds in the
    /// background.
    pub fn new_deferred(preferred_backend: &str) -> Self {
        Self {
            tracker: AutoFrameTracker::default(),
            segmenter: PortraitSegmenter::new_deferred(preferred_backend),
            analyzer: Box::new(crate::face::SkinFallback::default()),
            last_landmarks: None,
            face_needed_frames: 0,
            face_lock_frames: 0,
            prev_denoise: None,
            cached_bg_key: None,
            cached_bg: None,
            last_alpha: std::sync::Arc::new(Vec::new()),
            scratch_small_a: Vec::new(),
            scratch_small_b: Vec::new(),
            face_loaded: preferred_backend == "fast_portrait",
            defer_backends: false,
            preferred_backend: preferred_backend.to_string(),
        }
    }

    fn face_pref(preferred_backend: &str) -> &'static str {
        match preferred_backend {
            "fast_portrait" => "skin",
            "rvm_cpu" | "onnx_cpu" => "onnx_cpu",
            _ => "auto",
        }
    }

    /// While true, `ensure_backends` is a no-op (a full pipeline is being
    /// built on another thread and will be swapped in by the caller).
    pub fn set_defer_backends(&mut self, defer: bool) {
        self.defer_backends = defer;
    }

    /// Load the segmenter session / face analyzer on first need.
    fn ensure_backends(&mut self, cfg: &CameraEffectsConfig) {
        if self.defer_backends {
            return;
        }
        let need_matte =
            cfg.blur_enabled || cfg.replace_enabled || cfg.remove_enabled || cfg.key_light_enabled;
        if need_matte && !self.segmenter.tried_init {
            let pref = self.segmenter.preferred_backend.clone();
            self.segmenter.init_backend(&pref);
        }
        let need_face = cfg.auto_frame_enabled
            || cfg.eye_contact_enabled
            || cfg.key_light_enabled
            || (cfg.vignette_enabled && cfg.vignette_face_tracking)
            || (self.segmenter.backend_name == "fast_portrait"
                && (cfg.blur_enabled || cfg.replace_enabled || cfg.remove_enabled));
        if need_face && !self.face_loaded {
            self.analyzer =
                crate::face::build_face_analyzer(Self::face_pref(&self.preferred_backend));
            self.face_loaded = true;
        }
    }

    pub fn reset(&mut self) {
        self.segmenter.reset();
        self.last_landmarks = None;
        self.face_needed_frames = 0;
        self.face_lock_frames = 0;
        self.prev_denoise = None;
        self.cached_bg_key = None;
        self.cached_bg = None;
        self.last_alpha = std::sync::Arc::new(Vec::new());
    }

    pub fn face_lock_rate(&self) -> f64 {
        if self.face_needed_frames == 0 {
            0.0
        } else {
            self.face_lock_frames as f64 / self.face_needed_frames as f64
        }
    }

    pub fn process_frame(&mut self, input: &RgbFrame, cfg: &CameraEffectsConfig) -> RgbFrame {
        self.process_frame_with_preview(input, cfg).0
    }

    /// Like [`Self::process_frame`], but also returns the split-preview
    /// frame when `split_preview` is on. The split curtain is applied only
    /// to that preview copy; the returned loopback frame is always the
    /// fully processed frame.
    pub fn process_frame_with_preview(
        &mut self,
        input: &RgbFrame,
        cfg: &CameraEffectsConfig,
    ) -> (RgbFrame, Option<RgbFrame>) {
        let mut work = if cfg.mirror {
            mirror_horizontal(input)
        } else {
            input.clone()
        };
        let raw_out = if cfg.split_preview {
            Some(work.clone())
        } else {
            None
        };

        // 1. Video Noise Removal (fast edge-preserving spatial 3x3 + motion-aware temporal filter)
        if cfg.video_noise_removal_enabled {
            work = self.apply_video_noise_removal(&work, cfg.video_noise_removal_strength);
        }

        // Lazy backend load (deferred pipelines): first frame whose config
        // needs the session/analyzer pays the init cost.
        self.ensure_backends(cfg);

        // 2. Face tracking (only when needed)
        let need_face = cfg.auto_frame_enabled
            || cfg.eye_contact_enabled
            || cfg.key_light_enabled
            || (cfg.vignette_enabled && cfg.vignette_face_tracking)
            || (self.segmenter.backend_name == "fast_portrait"
                && (cfg.blur_enabled || cfg.replace_enabled || cfg.remove_enabled));
        self.last_landmarks = if need_face {
            let prev_alpha_len = self.last_alpha.len();
            let analyzer = &mut self.analyzer;
            let prev_alpha = &self.last_alpha;
            let alpha_arg =
                (prev_alpha_len == work.width * work.height).then_some(prev_alpha.as_slice());
            analyzer.analyze_with_alpha(&work, alpha_arg)
        } else {
            None
        };
        if need_face {
            self.face_needed_frames += 1;
            if self.last_landmarks.is_some() {
                self.face_lock_frames += 1;
            }
        }
        let mut face = self.last_landmarks.as_ref().map(|l| l.tracking_box());
        let (mut fcx, mut fcy) = self.tracker.update(face);

        // 2b. Eye Contact (iris gaze redirection, before the Auto Frame crop)
        if cfg.eye_contact_enabled {
            if let Some(lm) = self.last_landmarks.as_ref() {
                crate::eye_contact::apply_eye_contact(
                    &mut work,
                    lm,
                    cfg.eye_contact_strength,
                    cfg.eye_contact_look_away,
                );
            }
        }

        // 3. Auto Frame crop & zoom
        if cfg.auto_frame_enabled {
            work = apply_auto_frame(&work, fcx, fcy, cfg.auto_frame_zoom);
            fcx = 0.5;
            fcy = 0.45;
            if let Some(ref mut f) = face {
                f.cx = 0.5;
                f.cy = 0.45;
                f.w = (f.w * 1.3).min(0.5);
                f.h = (f.h * 1.3).min(0.55);
            }
        }

        // 4. Portrait Matting (ONNX RVM CUDA/CPU or fallback)
        let need_matte =
            cfg.blur_enabled || cfg.replace_enabled || cfg.remove_enabled || cfg.key_light_enabled;
        let alpha = if need_matte {
            let quality = if cfg.blur_enabled {
                cfg.blur_mode.as_str()
            } else {
                "quality"
            };
            let a = std::sync::Arc::new(self.segmenter.segment_alpha(&work, face, quality));
            self.last_alpha = std::sync::Arc::clone(&a);
            Some(a)
        } else {
            None
        };

        // 5. Background Blur / Replace / Remove
        if cfg.blur_enabled {
            if let Some(ref a) = alpha {
                let radius = (2.0 + 7.0 * cfg.blur_strength.clamp(0.0, 1.0)).round() as usize;
                crate::composite::blur_composite(&mut work, a, radius);
            }
        } else if cfg.replace_enabled {
            if let Some(ref a) = alpha {
                self.ensure_replacement_bg(
                    &cfg.replace_image_path,
                    &cfg.replace_preset,
                    work.width,
                    work.height,
                );
                if let Some(bg) = self.cached_bg.as_ref() {
                    crate::composite::alpha_blend_rows(&mut work, bg, a);
                }
            }
        } else if cfg.remove_enabled {
            if let Some(ref a) = alpha {
                let rgb = parse_hex_color(&cfg.remove_chroma_color);
                work.data
                    .par_chunks_mut(3)
                    .zip(a.par_iter())
                    .for_each(|(pix, &af)| {
                        let av = (af.clamp(0.0, 1.0) * 256.0) as u16;
                        let inv = 256 - av;
                        for c in 0..3 {
                            pix[c] =
                                ((u16::from(pix[c]) * av + u16::from(rgb[c]) * inv) >> 8) as u8;
                        }
                    });
            }
        }

        // 6+7. Subject-masked Virtual Key Light and/or face-tracked
        // Vignette. Fused into one pixel pass when both are on.
        let vig = if cfg.vignette_enabled {
            let (vcx, vcy) = if cfg.vignette_face_tracking {
                (fcx, fcy)
            } else {
                (0.5, 0.5)
            };
            Some((cfg.vignette_strength, vcx, vcy))
        } else {
            None
        };
        if cfg.key_light_enabled || vig.is_some() {
            apply_key_light_and_vignette(
                &mut work,
                alpha.as_deref().map(|v| &**v),
                fcx,
                fcy,
                cfg.key_light_warmth,
                if cfg.key_light_enabled {
                    cfg.key_light_intensity
                } else {
                    0.0
                },
                vig,
                &mut self.scratch_small_a,
                &mut self.scratch_small_b,
            );
        }

        let preview = raw_out.map(|raw| {
            let mut p = work.clone();
            render_split_frame(&raw, &mut p, cfg.split_position);
            p
        });
        (work, preview)
    }

    fn ensure_replacement_bg(&mut self, image_path: &str, preset: &str, w: usize, h: usize) {
        let key = (image_path.to_string(), preset.to_string(), w, h);
        if self.cached_bg_key.as_ref() == Some(&key) && self.cached_bg.is_some() {
            return;
        }
        let bg = if !image_path.is_empty() && Path::new(image_path).is_file() {
            RgbFrame::load_from_path(Path::new(image_path))
                .map(|im| resize_rgb_bilinear(&im, w, h))
                .unwrap_or_else(|_| build_preset_background(preset, w, h))
        } else {
            build_preset_background(preset, w, h)
        };
        self.cached_bg_key = Some(key);
        self.cached_bg = Some(bg);
    }

    /// Fast edge-preserving 3x3 bilateral-weighted spatial + motion-aware temporal denoiser.
    fn apply_video_noise_removal(&mut self, src: &RgbFrame, strength: f32) -> RgbFrame {
        let w = src.width;
        let h = src.height;
        let s = strength.clamp(0.0, 1.0);
        let range_thresh = (26.0 + 52.0 * s) as i32;
        let mut out = src.data.clone();

        if w >= 3 && h >= 3 {
            // Row-parallel spatial pass; each output row is independent and
            // reads only `src`, so per-pixel math/results are unchanged.
            out.par_chunks_mut(w * 3)
                .enumerate()
                .for_each(|(y, out_row)| {
                    if y == 0 || y + 1 >= h {
                        return;
                    }
                    for x in 1..w - 1 {
                        let ci = x * 3;
                        let cr = i32::from(src.data[(y * w + x) * 3]);
                        let cg = i32::from(src.data[(y * w + x) * 3 + 1]);
                        let cb = i32::from(src.data[(y * w + x) * 3 + 2]);
                        let mut acc_r = cr * 4;
                        let mut acc_g = cg * 4;
                        let mut acc_b = cb * 4;
                        let mut w_sum = 4i32;
                        for dy in [-1isize, 0, 1] {
                            let nrow = ((y as isize + dy) as usize) * w;
                            for dx in [-1isize, 0, 1] {
                                if dx == 0 && dy == 0 {
                                    continue;
                                }
                                let ni = (nrow + (x as isize + dx) as usize) * 3;
                                let nr = i32::from(src.data[ni]);
                                let ng = i32::from(src.data[ni + 1]);
                                let nb = i32::from(src.data[ni + 2]);
                                let diff = (nr - cr).abs() + (ng - cg).abs() + (nb - cb).abs();
                                if diff < range_thresh * 3 {
                                    let wt = if dx == 0 || dy == 0 { 2 } else { 1 };
                                    acc_r += nr * wt;
                                    acc_g += ng * wt;
                                    acc_b += nb * wt;
                                    w_sum += wt;
                                }
                            }
                        }
                        out_row[ci] = (acc_r / w_sum) as u8;
                        out_row[ci + 1] = (acc_g / w_sum) as u8;
                        out_row[ci + 2] = (acc_b / w_sum) as u8;
                    }
                });
        }

        // Motion-aware temporal IIR blend (zero ghosting on moving edges, deep noise cut on static pixels)
        if let Some(ref prev) = self.prev_denoise {
            if prev.len() == out.len() {
                let base_a = (0.78 - 0.42 * s).max(0.32);
                out.par_chunks_mut(3)
                    .zip(prev.par_chunks(3))
                    .for_each(|(o, p)| {
                        let diff = ((i32::from(o[0]) - i32::from(p[0])).abs()
                            + (i32::from(o[1]) - i32::from(p[1])).abs()
                            + (i32::from(o[2]) - i32::from(p[2])).abs())
                            as f32
                            / 3.0;
                        let motion = ((diff - 6.0) / 18.0).clamp(0.0, 1.0);
                        let eff_a = base_a + (1.0 - base_a) * motion;
                        let a_u16 = (eff_a * 256.0) as u16;
                        let inv_u16 = 256 - a_u16;
                        for c in 0..3 {
                            o[c] =
                                ((u16::from(o[c]) * a_u16 + u16::from(p[c]) * inv_u16) >> 8) as u8;
                        }
                    });
            }
        }
        self.prev_denoise = Some(out.clone());
        RgbFrame {
            width: w,
            height: h,
            data: out,
        }
    }
}

fn mirror_horizontal(src: &RgbFrame) -> RgbFrame {
    let mut dst = RgbFrame::new(src.width, src.height);
    for y in 0..src.height {
        let row = y * src.width * 3;
        for x in 0..src.width {
            let si = row + (src.width - 1 - x) * 3;
            let di = row + x * 3;
            dst.data[di..di + 3].copy_from_slice(&src.data[si..si + 3]);
        }
    }
    dst
}

fn apply_auto_frame(src: &RgbFrame, cx: f32, cy: f32, zoom: f32) -> RgbFrame {
    let w = src.width;
    let h = src.height;
    let scale = 1.0 + zoom.clamp(0.0, 1.0) * 0.95;
    let crop_w = ((w as f32 / scale).round() as usize).clamp(64, w);
    let crop_h = ((h as f32 / scale).round() as usize).clamp(48, h);
    let left = ((cx * w as f32 - crop_w as f32 * 0.5).round() as isize)
        .clamp(0, (w - crop_w) as isize) as usize;
    let top = ((cy * h as f32 - crop_h as f32 * 0.5).round() as isize)
        .clamp(0, (h - crop_h) as isize) as usize;

    let mut cropped = RgbFrame::new(crop_w, crop_h);
    for y in 0..crop_h {
        let s_off = ((top + y) * w + left) * 3;
        let d_off = y * crop_w * 3;
        cropped.data[d_off..d_off + crop_w * 3]
            .copy_from_slice(&src.data[s_off..s_off + crop_w * 3]);
    }
    resize_rgb_bilinear(&cropped, w, h)
}

#[allow(dead_code)]
fn apply_virtual_key_light(
    img: &mut RgbFrame,
    alpha: Option<&[f32]>,
    cx: f32,
    cy: f32,
    warmth: f32,
    intensity: f32,
) {
    let intensity = intensity.clamp(0.0, 1.0);
    if intensity <= 0.01 {
        return;
    }
    let warmth = warmth.clamp(0.0, 1.0);
    let w = img.width;
    let h = img.height;
    let sw = 64usize;
    let sh = ((sw * h) / w.max(1)).max(36);
    let lx = (cx - 0.06) * sw as f32;
    let ly = (cy - 0.08).max(0.15) * sh as f32;
    let mut falloff_s = vec![0.0_f32; sw * sh];
    for y in 0..sh {
        for x in 0..sw {
            let d2 = ((x as f32 - lx) / (sw as f32 * 0.48)).powi(2)
                + ((y as f32 - ly) / (sh as f32 * 0.55)).powi(2);
            falloff_s[y * sw + x] = (-0.95 * d2).exp();
        }
    }
    let falloff = resize_f32_bilinear(&falloff_s, sw, sh, w, h);

    let g_extra = [
        (intensity * (0.28 + 0.22 * warmth) * 256.0).round() as u32,
        (intensity * (0.28 + 0.06 * (1.0 - (warmth - 0.5).abs() * 2.0)) * 256.0).round() as u32,
        (intensity * (0.34 - 0.22 * warmth) * 256.0).round() as u32,
    ];
    let add_u16 = [
        (intensity * (14.0 + 14.0 * warmth)).round() as u32,
        (intensity * 14.0).round() as u32,
        (intensity * (20.0 - 12.0 * warmth)).round() as u32,
    ];

    img.data
        .par_chunks_mut(3)
        .zip(falloff.par_iter())
        .enumerate()
        .for_each(|(i, (pix, &f))| {
            let subj = alpha.map_or(1.0, |a| a[i]);
            let m = (f * (0.15 + 0.85 * subj) * 256.0) as u32;
            for c in 0..3 {
                let scale = 256 + ((m * g_extra[c]) >> 8);
                let lift = (m * add_u16[c]) >> 8;
                let val = ((u32::from(pix[c]) * scale) >> 8) + lift;
                pix[c] = val.min(255) as u8;
            }
        });
}

#[allow(dead_code)]
fn apply_vignette(img: &mut RgbFrame, strength: f32, cx: f32, cy: f32) {
    let s = strength.clamp(0.0, 1.0);
    if s <= 0.01 {
        return;
    }
    let w = img.width;
    let h = img.height;
    let sw = 64usize;
    let sh = ((sw * h) / w.max(1)).max(36);
    let mut att_s = vec![0.0_f32; sw * sh];
    for y in 0..sh {
        let ny = (y as f32 / (sh - 1).max(1) as f32 - cy) / 0.62;
        for x in 0..sw {
            let nx = (x as f32 / (sw - 1).max(1) as f32 - cx) / 0.62;
            att_s[y * sw + x] = (1.0 - s * 0.72 * (nx * nx + ny * ny).min(1.4)).clamp(0.0, 1.0);
        }
    }
    let att = resize_f32_bilinear(&att_s, sw, sh, w, h);
    img.data
        .par_chunks_mut(3)
        .zip(att.par_iter())
        .for_each(|(pix, &a)| {
            let au = (a * 256.0) as u16;
            for v in pix.iter_mut() {
                *v = ((u16::from(*v) * au) >> 8) as u8;
            }
        });
}

/// Fused virtual-key-light + vignette single pass over small (64-wide)
/// falloff/attenuation grids kept in caller-owned scratch buffers — no
/// full-frame f32 buffers are allocated. Pixel math matches applying
/// `apply_virtual_key_light` then `apply_vignette` sequentially.
#[allow(clippy::too_many_arguments)]
fn apply_key_light_and_vignette(
    img: &mut RgbFrame,
    alpha: Option<&[f32]>,
    cx: f32,
    cy: f32,
    warmth: f32,
    intensity: f32,
    vignette: Option<(f32, f32, f32)>,
    falloff_scratch: &mut Vec<f32>,
    att_scratch: &mut Vec<f32>,
) {
    let (w, h) = (img.width, img.height);
    if w == 0 || h == 0 {
        return;
    }
    let sw = 64usize;
    let sh = ((sw * h) / w.max(1)).max(36);
    let key_on = intensity.clamp(0.0, 1.0) > 0.01;
    let warmth = warmth.clamp(0.0, 1.0);
    let intensity = intensity.clamp(0.0, 1.0);
    if key_on {
        falloff_scratch.resize(sw * sh, 0.0);
        let lx = (cx - 0.06) * sw as f32;
        let ly = (cy - 0.08).max(0.15) * sh as f32;
        for y in 0..sh {
            for x in 0..sw {
                let d2 = ((x as f32 - lx) / (sw as f32 * 0.48)).powi(2)
                    + ((y as f32 - ly) / (sh as f32 * 0.55)).powi(2);
                falloff_scratch[y * sw + x] = (-0.95 * d2).exp();
            }
        }
    }
    let g_extra = [
        (intensity * (0.28 + 0.22 * warmth) * 256.0).round() as u32,
        (intensity * (0.28 + 0.06 * (1.0 - (warmth - 0.5).abs() * 2.0)) * 256.0).round() as u32,
        (intensity * (0.34 - 0.22 * warmth) * 256.0).round() as u32,
    ];
    let add_u16 = [
        (intensity * (14.0 + 14.0 * warmth)).round() as u32,
        (intensity * 14.0).round() as u32,
        (intensity * (20.0 - 12.0 * warmth)).round() as u32,
    ];
    let vig = vignette.filter(|(s, _, _)| *s > 0.01);
    if let Some((s, vcx, vcy)) = vig {
        let s = s.clamp(0.0, 1.0);
        att_scratch.resize(sw * sh, 0.0);
        for y in 0..sh {
            let ny = (y as f32 / (sh - 1).max(1) as f32 - vcy) / 0.62;
            for x in 0..sw {
                let nx = (x as f32 / (sw - 1).max(1) as f32 - vcx) / 0.62;
                att_scratch[y * sw + x] =
                    (1.0 - s * 0.72 * (nx * nx + ny * ny).min(1.4)).clamp(0.0, 1.0);
            }
        }
    }
    let scale_x = sw as f32 / w as f32;
    let scale_y = sh as f32 / h as f32;
    let falloff: &[f32] = falloff_scratch;
    let att: &[f32] = att_scratch;
    img.data
        .par_chunks_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            // Row params hoisted; sx advances by scale_x instead of a
            // multiply per pixel (drift over one row is < 1e-3 cells).
            let sy = (((y as f32 + 0.5) * scale_y) - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let fy = sy - y0 as f32;
            let (r00, r01) = (y0 * sw, y1 * sw);
            let swm1 = (sw - 1) as f32;
            let mut sx_raw = (0.5 * scale_x) - 0.5;
            for x in 0..w {
                let p = x * 3;
                let i = y * w + x;
                let sx = sx_raw.clamp(0.0, swm1);
                sx_raw += scale_x;
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let fx = sx - x0 as f32;
                if key_on {
                    let f = (falloff[r00 + x0] * (1.0 - fx) * (1.0 - fy)
                        + falloff[r00 + x1] * fx * (1.0 - fy)
                        + falloff[r01 + x0] * (1.0 - fx) * fy
                        + falloff[r01 + x1] * fx * fy)
                        .clamp(0.0, 1.0);
                    let subj = alpha.map_or(1.0, |a| a[i]);
                    let m = (f * (0.15 + 0.85 * subj) * 256.0) as u32;
                    for c in 0..3 {
                        let scale = 256 + ((m * g_extra[c]) >> 8);
                        let lift = (m * add_u16[c]) >> 8;
                        let val = ((u32::from(row[p + c]) * scale) >> 8) + lift;
                        row[p + c] = val.min(255) as u8;
                    }
                }
                if vig.is_some() {
                    let a = (att[r00 + x0] * (1.0 - fx) * (1.0 - fy)
                        + att[r00 + x1] * fx * (1.0 - fy)
                        + att[r01 + x0] * (1.0 - fx) * fy
                        + att[r01 + x1] * fx * fy)
                        .clamp(0.0, 1.0);
                    let au = (a * 256.0) as u16;
                    for c in 0..3 {
                        row[p + c] = ((u16::from(row[p + c]) * au) >> 8) as u8;
                    }
                }
            }
        });
}

fn render_split_frame(raw: &RgbFrame, proc: &mut RgbFrame, split_pos: f32) {
    let pos = split_pos.clamp(0.05, 0.95);
    let split_x = ((proc.width as f32 * pos).round() as usize).min(proc.width);
    let x0 = split_x.saturating_sub(1);
    let x1 = (split_x + 2).min(proc.width);
    for y in 0..proc.height {
        let row = y * proc.width * 3;
        proc.data[row..row + split_x * 3].copy_from_slice(&raw.data[row..row + split_x * 3]);
        for x in x0..x1 {
            let p = row + x * 3;
            proc.data[p] = 118;
            proc.data[p + 1] = 185;
            proc.data[p + 2] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_yuyv_matches_sequential_reference_including_odd_width() {
        // Reference implementation (the original serial loop, verbatim math).
        fn reference(f: &RgbFrame) -> Vec<u8> {
            let mut out = Vec::new();
            for row in 0..f.height {
                let row_off = row * f.width * 3;
                let mut x = 0usize;
                while x + 1 < f.width {
                    let i0 = row_off + x * 3;
                    let i1 = i0 + 3;
                    let (r0, g0, b0) = (
                        i32::from(f.data[i0]),
                        i32::from(f.data[i0 + 1]),
                        i32::from(f.data[i0 + 2]),
                    );
                    let (r1, g1, b1) = (
                        i32::from(f.data[i1]),
                        i32::from(f.data[i1 + 1]),
                        i32::from(f.data[i1 + 2]),
                    );
                    let y0 = (((66 * r0 + 129 * g0 + 25 * b0 + 128) >> 8) + 16).clamp(0, 255) as u8;
                    let y1 = (((66 * r1 + 129 * g1 + 25 * b1 + 128) >> 8) + 16).clamp(0, 255) as u8;
                    let ra = (r0 + r1) >> 1;
                    let ga = (g0 + g1) >> 1;
                    let ba = (b0 + b1) >> 1;
                    let u =
                        (((-38 * ra - 74 * ga + 112 * ba + 128) >> 8) + 128).clamp(0, 255) as u8;
                    let v = (((112 * ra - 94 * ga - 18 * ba + 128) >> 8) + 128).clamp(0, 255) as u8;
                    out.extend_from_slice(&[y0, u, y1, v]);
                    x += 2;
                }
            }
            out
        }
        for (w, h) in [(5usize, 3usize), (64, 48), (63, 17), (1, 4), (2, 2)] {
            let mut f = RgbFrame::new(w, h);
            for (i, v) in f.data.iter_mut().enumerate() {
                *v = ((i * 37 + 11) % 256) as u8;
            }
            assert_eq!(f.to_yuyv(), reference(&f), "{w}x{h}");
        }
    }

    #[test]
    fn fused_keylight_vignette_matches_sequential_within_one_lsb() {
        let (w, h) = (320usize, 180usize);
        let mut base = RgbFrame::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                base.data[p] = (x % 256) as u8;
                base.data[p + 1] = (y % 256) as u8;
                base.data[p + 2] = ((x + y) % 256) as u8;
            }
        }
        let alpha: Vec<f32> = (0..w * h).map(|i| (i % w) as f32 / w as f32).collect();
        let mut sequential = base.clone();
        apply_virtual_key_light(&mut sequential, Some(&alpha), 0.45, 0.4, 0.65, 0.55);
        apply_vignette(&mut sequential, 0.5, 0.45, 0.4);
        let mut fused = base;
        let (mut sa, mut sb) = (Vec::new(), Vec::new());
        apply_key_light_and_vignette(
            &mut fused,
            Some(&alpha),
            0.45,
            0.4,
            0.65,
            0.55,
            Some((0.5, 0.45, 0.4)),
            &mut sa,
            &mut sb,
        );
        let max_diff = sequential
            .data
            .iter()
            .zip(&fused.data)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(max_diff <= 1, "max diff {max_diff}");
    }

    #[test]
    fn deferred_pipeline_loads_backends_only_when_needed() {
        let mut pipe = VideoEffectsPipeline::new_deferred("rvm_cpu");
        assert!(!pipe.segmenter.tried_init, "no model load at construction");
        assert!(!pipe.face_loaded);
        let frame = build_preset_background("office_blur", 320, 180);
        // Passthrough-only config: nothing loads.
        let plain = CameraEffectsConfig::default();
        let _ = pipe.process_frame(&frame, &plain);
        assert!(!pipe.segmenter.tried_init);
        assert!(!pipe.face_loaded);
        // Blur needs the segmenter; eye contact needs the face analyzer.
        let needy = CameraEffectsConfig::from_json_value(&serde_json::json!({
            "effects": {
                "background_blur": {"enabled": true, "strength": 0.7, "mode": "quality"},
                "eye_contact": {"enabled": true, "strength": 0.7, "lookAway": true}
            }
        }));
        let out = pipe.process_frame(&frame, &needy);
        assert_eq!(out.width, 320);
        assert!(
            pipe.segmenter.tried_init,
            "segmenter init on first matte need"
        );
        assert!(pipe.face_loaded, "face analyzer built on first face need");
    }

    #[test]
    fn cpu_backends_do_not_load_cuda_face_analyzer() {
        for backend in ["rvm_cpu", "onnx_cpu"] {
            let pipe = VideoEffectsPipeline::new(backend);
            assert_ne!(
                pipe.analyzer.backend_name(),
                "onnx_face_mesh_cuda",
                "{backend} must not init CUDA for the face analyzer"
            );
        }
    }

    #[test]
    fn pure_rust_video_pipeline_processes_all_effects() {
        let mut pipe = VideoEffectsPipeline::new("fast_portrait");
        let mut frame = build_preset_background("office_blur", 320, 180);
        // Add a skin-colored face patch in the center
        for y in 45..105 {
            for x in 130..190 {
                let p = (y * 320 + x) * 3;
                frame.data[p] = 212;
                frame.data[p + 1] = 168;
                frame.data[p + 2] = 140;
            }
        }

        let cfg = CameraEffectsConfig::from_json_value(&serde_json::json!({
            "mirror": true,
            "split_preview": true,
            "effects": {
                "background_blur": {"enabled": true, "strength": 0.75, "mode": "performance"},
                "virtual_key_light": {"enabled": true, "warmth": 0.5, "intensity": 0.55},
                "auto_frame": {"enabled": true, "zoom": 0.35},
                "video_noise_removal": {"enabled": true, "strength": 0.6},
                "vignette": {"enabled": true, "strength": 0.4, "faceTracking": true}
            }
        }));

        let out = pipe.process_frame(&frame, &cfg);
        assert_eq!(out.width, 320);
        assert_eq!(out.height, 180);
        assert_eq!(out.to_yuyv().len(), 320 * 180 * 2);
        assert_ne!(out.data, frame.data);
    }

    #[test]
    fn split_preview_stays_out_of_loopback_frame() {
        let (w, h) = (320usize, 180usize);
        let mut frame = build_preset_background("office_blur", w, h);
        // Distinct raw pattern so the raw half of a split frame is obvious.
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                frame.data[p] = (x % 251) as u8;
                frame.data[p + 1] = (y % 241) as u8;
                frame.data[p + 2] = 77;
            }
        }
        let mut pipe = VideoEffectsPipeline::new("fast_portrait");
        let split_cfg = CameraEffectsConfig::from_json_value(&serde_json::json!({
            "split_preview": true,
            "split_position": 0.5,
            "effects": {"background_blur": {"enabled": true, "strength": 0.9, "mode": "quality"}}
        }));
        let plain_cfg = CameraEffectsConfig::from_json_value(&serde_json::json!({
            "split_preview": false,
            "effects": {"background_blur": {"enabled": true, "strength": 0.9, "mode": "quality"}}
        }));
        let (loopback, preview) = pipe.process_frame_with_preview(&frame, &split_cfg);
        let plain = pipe.process_frame(&frame, &plain_cfg);
        // Loopback frame is bit-identical to the no-split processed frame:
        // no green split line, no raw half leaked.
        assert_eq!(loopback.data, plain.data);
        let has_split_line = |f: &RgbFrame| {
            (0..f.height).any(|y| {
                let p = (y * f.width + f.width / 2) * 3;
                f.data[p..p + 3] == [118, 185, 0]
            })
        };
        assert!(!has_split_line(&loopback));
        // Preview frame carries the split curtain.
        let preview = preview.expect("split preview frame");
        assert!(has_split_line(&preview));
        let left_of_split = |f: &RgbFrame| {
            let mut v = Vec::new();
            for y in 0..f.height {
                v.extend_from_slice(&f.data[y * f.width * 3..y * f.width * 3 + 30 * 3]);
            }
            v
        };
        assert_eq!(left_of_split(&preview), left_of_split(&frame));
        assert_ne!(left_of_split(&loopback), left_of_split(&frame));
        // Without split_preview there is no separate preview frame.
        let (_, none_preview) = pipe.process_frame_with_preview(&frame, &plain_cfg);
        assert!(none_preview.is_none());
    }

    #[test]
    fn auto_frame_follows_landmarks_not_orange_distractor() {
        use crate::face::{
            FaceAnalyzer, FaceLandmarks, LEFT_IRIS_CENTER, NOSE_TIP, NUM_LANDMARKS,
            RIGHT_IRIS_CENTER,
        };
        struct Fixed;
        impl FaceAnalyzer for Fixed {
            fn analyze(&mut self, _f: &RgbFrame) -> Option<FaceLandmarks> {
                let mut pts = vec![[0.3f32, 0.4]; NUM_LANDMARKS];
                pts[LEFT_IRIS_CENTER] = [0.27, 0.38];
                pts[RIGHT_IRIS_CENTER] = [0.33, 0.38];
                pts[NOSE_TIP] = [0.30, 0.45];
                Some(FaceLandmarks {
                    pts,
                    bbox: FaceBox {
                        cx: 0.3,
                        cy: 0.42,
                        w: 0.2,
                        h: 0.3,
                    },
                    score: 0.9,
                })
            }
            fn backend_name(&self) -> &'static str {
                "fixed"
            }
        }
        // Large skin-tone block at (0.8, 0.7) would drag the skin heuristic there.
        let mut frame = RgbFrame::new(320, 180);
        for y in 90..160 {
            for x in 200..300 {
                let p = (y * 320 + x) * 3;
                frame.data[p..p + 3].copy_from_slice(&[224, 172, 140]);
            }
        }
        let mut pipe = VideoEffectsPipeline::new("fast_portrait");
        pipe.analyzer = Box::new(Fixed);
        let cfg = CameraEffectsConfig::from_json_value(&serde_json::json!({
            "effects": {"auto_frame": {"enabled": true, "zoom": 0.5}}
        }));
        for _ in 0..30 {
            pipe.process_frame(&frame, &cfg);
        }
        assert!((pipe.tracker.cx - 0.3).abs() < 0.05, "{}", pipe.tracker.cx);
        assert!((pipe.tracker.cy - 0.4).abs() < 0.05, "{}", pipe.tracker.cy);
    }

    #[test]
    fn detect_face_ignores_skin_wall_and_finds_face_blob() {
        // Large skin-coloured wall on the right + scattered skin flecks,
        // plus a small compact face blob upper-left.
        let (w, h) = (640usize, 360usize);
        let mut frame = RgbFrame::new(w, h);
        for p in frame.data.as_chunks_mut::<3>().0.iter_mut() {
            p.copy_from_slice(&[205, 205, 205]);
        }
        let paint = |frame: &mut RgbFrame, x0: usize, x1: usize, y0: usize, y1: usize| {
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = (y * w + x) * 3;
                    frame.data[p..p + 3].copy_from_slice(&[224, 172, 140]);
                }
            }
        };
        paint(&mut frame, 420, 640, 0, 360);
        paint(&mut frame, 100, 190, 55, 160);
        for (x, y) in [(30, 320), (300, 330), (250, 40), (580, 200)] {
            paint(&mut frame, x, x + 6, y, y + 6);
        }
        let tracker = AutoFrameTracker::default();
        let seed = tracker.detect_face(&frame).expect("face seed");
        assert!(
            (seed.cx - 145.0 / 640.0).abs() < 0.06,
            "seed cx {} not on face blob",
            seed.cx
        );
        assert!(
            (seed.cy - 107.0 / 360.0).abs() < 0.08,
            "seed cy {} not on face blob",
            seed.cy
        );
        assert!(
            seed.w <= 0.40 && seed.h <= 0.50,
            "seed not face-sized: {seed:?}"
        );
        assert!(seed.w >= 0.08 && seed.h >= 0.10, "seed too small: {seed:?}");
    }

    #[test]
    fn ort_search_order_env_then_provisioned_then_system_never_python() {
        let root = std::env::temp_dir().join(format!("nvb_ort_order_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let ort = root.join("ort");
        fs::create_dir_all(ort.join("lib")).unwrap();
        let sys = root.join("sys");
        fs::create_dir_all(&sys).unwrap();
        let venv = root.join("venv/lib/python3.12/site-packages/onnxruntime/capi");
        fs::create_dir_all(&venv).unwrap();
        fs::write(venv.join("libonnxruntime.so.1"), b"x").unwrap();
        let explicit = root.join("custom.so");
        fs::write(&explicit, b"x").unwrap();
        let provisioned = ort.join("lib/libonnxruntime.so.1.22.0");
        fs::write(&provisioned, b"x").unwrap();
        let system = sys.join("libonnxruntime.so");
        fs::write(&system, b"x").unwrap();
        let sys_dirs = [sys.clone()];

        let f = |e: Option<&str>| find_onnxruntime_dylib_in(e, &ort, &[], &sys_dirs);
        assert_eq!(f(Some(explicit.to_str().unwrap())), Some(explicit.clone()));
        assert_eq!(f(Some("/nonexistent/x.so")), Some(provisioned.clone()));
        fs::remove_file(&provisioned).unwrap();
        assert_eq!(f(None), Some(system.clone()));
        fs::remove_file(&system).unwrap();
        assert_eq!(f(None), None, "python site-packages must not be scanned");

        let hit = root.join("ld/libonnxruntime.so.1");
        fs::create_dir_all(hit.parent().unwrap()).unwrap();
        fs::write(&hit, b"x").unwrap();
        assert_eq!(
            find_onnxruntime_dylib_in(None, &ort, std::slice::from_ref(&hit), &[]),
            Some(hit)
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ldconfig_output_is_parsed() {
        let out = "	libonnxruntime.so.1 (libc6,x86-64) => /usr/lib64/libonnxruntime.so.1
	libfoo.so (libc6) => /usr/lib/libfoo.so
";
        assert_eq!(
            parse_ldconfig_ort(out),
            vec![PathBuf::from("/usr/lib64/libonnxruntime.so.1")]
        );
    }

    /// Per-stage timing at 720p. Run:
    /// `cargo test -p nvb-video --release -- --ignored --nocapture stage_timing_720p`
    /// (with ORT_DYLIB_PATH/LD_LIBRARY_PATH set it also times the CUDA segmenter).
    #[test]
    #[ignore]
    fn stage_timing_720p() {
        use std::time::Instant;
        let frame = build_preset_background("office_blur", 1280, 720);
        let cfg_blur = CameraEffectsConfig::from_json_value(&serde_json::json!({
            "effects": {"background_blur": {"enabled": true, "strength": 0.75, "mode": "quality"}}
        }));
        let cfg_combo = CameraEffectsConfig::from_json_value(&serde_json::json!({
            "effects": {
                "background_blur": {"enabled": true, "strength": 0.7, "mode": "performance"},
                "virtual_key_light": {"enabled": true, "warmth": 0.5, "intensity": 0.55},
                "auto_frame": {"enabled": true, "zoom": 0.35}
            }
        }));
        let cfg_denoise = CameraEffectsConfig::from_json_value(&serde_json::json!({
            "effects": {"video_noise_removal": {"enabled": true, "strength": 0.65}}
        }));
        for backend in ["fast_portrait", "auto"] {
            let mut pipe = VideoEffectsPipeline::new(backend);
            println!("backend={} seg={}", backend, pipe.segmenter.backend_name);
            for (label, cfg) in [
                ("blur_quality", &cfg_blur),
                ("combo", &cfg_combo),
                ("denoise", &cfg_denoise),
            ] {
                for _ in 0..3 {
                    std::hint::black_box(pipe.process_frame(&frame, cfg));
                }
                let t = Instant::now();
                let n = 30;
                for _ in 0..n {
                    std::hint::black_box(pipe.process_frame(&frame, cfg));
                }
                let ms = t.elapsed().as_secs_f64() * 1000.0 / n as f64;
                println!("  {label}: {ms:.2} ms ({:.1} fps)", 1000.0 / ms);
            }
            // Individual stages (fast_portrait segmenter is the fallback path)
            let t = Instant::now();
            for _ in 0..30 {
                std::hint::black_box(pipe.segmenter.segment_alpha(&frame, None, "quality"));
            }
            println!(
                "  segment_alpha: {:.2} ms",
                t.elapsed().as_secs_f64() * 1000.0 / 30.0
            );
            let alpha = pipe.segmenter.segment_alpha(&frame, None, "quality");
            let mut work = frame.clone();
            let t = Instant::now();
            for _ in 0..30 {
                let mut w = work.clone();
                crate::composite::blur_composite(&mut w, &alpha, 7);
                std::hint::black_box(w);
            }
            println!(
                "  blur_composite(incl clone): {:.2} ms",
                t.elapsed().as_secs_f64() * 1000.0 / 30.0
            );
            let t = Instant::now();
            for _ in 0..30 {
                std::hint::black_box(pipe.apply_video_noise_removal(&frame, 0.65));
            }
            println!(
                "  denoise: {:.2} ms",
                t.elapsed().as_secs_f64() * 1000.0 / 30.0
            );
            let t = Instant::now();
            for _ in 0..30 {
                std::hint::black_box(apply_auto_frame(&frame, 0.5, 0.45, 0.35));
            }
            println!(
                "  auto_frame: {:.2} ms",
                t.elapsed().as_secs_f64() * 1000.0 / 30.0
            );
            let t = Instant::now();
            for _ in 0..30 {
                let mut w = work.clone();
                apply_virtual_key_light(&mut w, Some(&alpha), 0.5, 0.45, 0.5, 0.55);
                std::hint::black_box(w);
            }
            println!(
                "  keylight(incl clone): {:.2} ms",
                t.elapsed().as_secs_f64() * 1000.0 / 30.0
            );
            work = frame.clone();
        }
    }

    #[test]
    fn cuda_dirs_are_located_in_provisioned_layout() {
        let root = std::env::temp_dir().join(format!("nvb_ortfs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let lib = root.join("ort/lib");
        std::fs::create_dir_all(&lib).unwrap();
        std::fs::create_dir_all(root.join("ort/cuda")).unwrap();
        std::fs::create_dir_all(root.join("nvidia/cu13/lib")).unwrap();
        assert_eq!(
            cuda_library_dirs(&lib.join("libonnxruntime.so")),
            vec![root.join("ort/cuda"), root.join("nvidia/cu13/lib")]
        );
        let _ = std::fs::remove_dir_all(root);
    }
}
