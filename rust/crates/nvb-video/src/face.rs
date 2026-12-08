//! Face analysis: 478-point landmarks (face mesh + iris) with a skin-tone fallback.
//!
//! * [`OnnxFaceMesh`] runs a MediaPipe-style `face_landmarks_with_iris.onnx`
//!   (square crop, 192 or 256 px -> 478 x (x, y, z) in crop pixels + a presence score) on an
//!   ROI that is tracked from the previous frame's landmarks. When tracking is lost
//!   (or at start) the ROI is seeded by the cheap YCbCr skin box; the model's
//!   presence score then rejects false positives (arms, wood, warm walls).
//! * [`SkinFallback`] is the legacy YCbCr heuristic (no landmarks, bbox only).
//!
//! Model files are resolved from the models dir by name. The file is in the
//! download registry (`face_landmarks_with_iris`, optional) and fetched by
//! `download-models`; `scripts/convert_face_mesh.py` is the maintainer-only
//! tool that produces the release asset.

use std::path::{Path, PathBuf};

use ort::ep;
use ort::session::Session;
use ort::value::TensorRef;

use crate::effects::{get_ort_env, AutoFrameTracker, FaceBox, RgbFrame};

pub const LANDMARK_MODEL_FILE: &str = "face_landmarks_with_iris.onnx";
pub const LANDMARK_INPUT: usize = 192;
pub const NUM_LANDMARKS: usize = 478;
/// Tracking confidence below which the ROI is re-seeded.
pub const MIN_TRACK_SCORE: f32 = 0.5;

/// MediaPipe mesh indices.
pub const LEFT_IRIS_CENTER: usize = 468;
pub const RIGHT_IRIS_CENTER: usize = 473;
pub const NOSE_TIP: usize = 1;
pub const LEFT_EYE_OUTER: usize = 33;
pub const LEFT_EYE_INNER: usize = 133;
pub const RIGHT_EYE_INNER: usize = 362;
pub const RIGHT_EYE_OUTER: usize = 263;

/// Landmarks normalised to 0..1 of the frame (empty `pts` for bbox-only backends).
#[derive(Debug, Clone)]
pub struct FaceLandmarks {
    pub pts: Vec<[f32; 2]>,
    pub bbox: FaceBox,
    pub score: f32,
}

impl FaceLandmarks {
    pub fn iris_centers(&self) -> Option<([f32; 2], [f32; 2])> {
        Some((
            *self.pts.get(LEFT_IRIS_CENTER)?,
            *self.pts.get(RIGHT_IRIS_CENTER)?,
        ))
    }

    /// Framing anchor: mean of both iris centres and the nose tip (falls back to
    /// the bbox centre for bbox-only backends).
    pub fn anchor(&self) -> (f32, f32) {
        match (self.iris_centers(), self.pts.get(NOSE_TIP)) {
            (Some((l, r)), Some(n)) => ((l[0] + r[0] + n[0]) / 3.0, (l[1] + r[1] + n[1]) / 3.0),
            _ => (self.bbox.cx, self.bbox.cy),
        }
    }

    /// Distance between the iris centres (normalised x only; scale proxy).
    pub fn interocular(&self) -> Option<f32> {
        self.iris_centers().map(|(l, r)| (r[0] - l[0]).abs())
    }

    /// Face box whose centre is the landmark anchor (what the trackers follow).
    pub fn tracking_box(&self) -> FaceBox {
        let (cx, cy) = self.anchor();
        FaceBox {
            cx,
            cy,
            ..self.bbox
        }
    }

    /// `(left, right)` eye boxes as `(outer corner, inner corner)` pairs.
    pub fn eye_corners(&self) -> Option<[[f32; 2]; 4]> {
        Some([
            *self.pts.get(LEFT_EYE_OUTER)?,
            *self.pts.get(LEFT_EYE_INNER)?,
            *self.pts.get(RIGHT_EYE_INNER)?,
            *self.pts.get(RIGHT_EYE_OUTER)?,
        ])
    }
}

pub trait FaceAnalyzer: Send {
    fn analyze(&mut self, frame: &RgbFrame) -> Option<FaceLandmarks>;
    /// Analyse with the previous frame's alpha matte available for seeding.
    fn analyze_with_alpha(
        &mut self,
        frame: &RgbFrame,
        _alpha: Option<&[f32]>,
    ) -> Option<FaceLandmarks> {
        self.analyze(frame)
    }
    /// `"onnx_face_mesh_cuda" | "onnx_face_mesh_cpu" | "ycbcr_skin_tracker"`
    fn backend_name(&self) -> &'static str;
}

/// Legacy YCbCr skin-cluster heuristic (bbox only).
#[derive(Default)]
pub struct SkinFallback {
    tracker: AutoFrameTracker,
}

impl FaceAnalyzer for SkinFallback {
    fn analyze(&mut self, frame: &RgbFrame) -> Option<FaceLandmarks> {
        self.analyze_with_alpha(frame, None)
    }
    fn analyze_with_alpha(
        &mut self,
        frame: &RgbFrame,
        alpha: Option<&[f32]>,
    ) -> Option<FaceLandmarks> {
        let bbox = self.tracker.detect_face_with_alpha(frame, alpha)?;
        Some(FaceLandmarks {
            pts: Vec::new(),
            bbox,
            score: 0.3,
        })
    }
    fn backend_name(&self) -> &'static str {
        "ycbcr_skin_tracker"
    }
}

/// One-Euro filter (Casiez et al.) for jitter-free yet low-lag landmarks.
#[derive(Debug, Clone)]
pub struct OneEuro {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    prev: Option<(f32, f32)>, // (x_hat, dx_hat)
}

impl OneEuro {
    pub fn new(min_cutoff: f32, beta: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff: 1.0,
            prev: None,
        }
    }

    fn alpha(cutoff: f32, dt: f32) -> f32 {
        let tau = 1.0 / (2.0 * std::f32::consts::PI * cutoff);
        1.0 / (1.0 + tau / dt)
    }

    pub fn filter(&mut self, x: f32, dt: f32) -> f32 {
        let Some((px, pdx)) = self.prev else {
            self.prev = Some((x, 0.0));
            return x;
        };
        let dx = (x - px) / dt;
        let dx_hat = pdx + Self::alpha(self.d_cutoff, dt) * (dx - pdx);
        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let x_hat = px + Self::alpha(cutoff, dt) * (x - px);
        self.prev = Some((x_hat, dx_hat));
        x_hat
    }

    pub fn reset(&mut self) {
        self.prev = None;
    }
}

/// Square crop (in source pixels): centre + side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Roi {
    pub cx: f32,
    pub cy: f32,
    pub side: f32,
}

impl Roi {
    pub fn from_bbox(b: &FaceBox, w: usize, h: usize, scale: f32) -> Self {
        let side = (b.w * w as f32).max(b.h * h as f32) * scale;
        Roi {
            cx: b.cx * w as f32,
            cy: b.cy * h as f32,
            side: side.max(16.0),
        }
    }

    /// Map a crop-space point (0..`input` px) to normalised frame coords.
    pub fn to_frame(&self, x: f32, y: f32, input: usize, w: usize, h: usize) -> [f32; 2] {
        let s = self.side / input as f32;
        [
            (self.cx - self.side / 2.0 + x * s) / w as f32,
            (self.cy - self.side / 2.0 + y * s) / h as f32,
        ]
    }
}

/// Raw model output: landmarks in crop pixels (`x, y, z` triples) and presence score.
pub struct LandmarkOutput {
    pub xyz: Vec<f32>,
    pub score: f32,
}

/// Inference seam so the tracking logic is testable without a model.
pub trait LandmarkRunner: Send {
    /// Side of the square crop the model expects.
    fn input_size(&self) -> usize {
        LANDMARK_INPUT
    }
    /// `crop` is `input_size()^2` RGB, f32 0..1, HWC.
    fn run(&mut self, crop: &[f32]) -> Option<LandmarkOutput>;
    fn name(&self) -> &'static str;
}

pub struct OrtLandmarkRunner {
    session: Session,
    nchw: bool,
    input: usize,
    name: &'static str,
}

impl OrtLandmarkRunner {
    pub fn load(path: &Path, prefer_cuda: bool) -> Option<Self> {
        let env = get_ort_env()?;
        let build = |cuda: bool| -> Option<Session> {
            let b = Session::builder(env).ok()?;
            let mut b = if cuda {
                b.with_execution_providers([ep::CUDA::default().build().error_on_failure()])
                    .ok()?
            } else {
                b.with_intra_threads(2).ok()?
            };
            b.commit_from_file(path).ok()
        };
        let (session, name) = if prefer_cuda {
            match build(true) {
                Some(s) => (s, "onnx_face_mesh_cuda"),
                None => (build(false)?, "onnx_face_mesh_cpu"),
            }
        } else {
            (build(false)?, "onnx_face_mesh_cpu")
        };
        let nchw = session
            .inputs()
            .first()
            .and_then(|i| {
                i.dtype()
                    .tensor_shape()
                    .map(|s| s.get(1).copied() == Some(3))
            })
            .unwrap_or(false);
        let input = session
            .inputs()
            .first()
            .and_then(|i| {
                i.dtype()
                    .tensor_shape()
                    .and_then(|s| s.get(if nchw { 2 } else { 1 }).copied())
            })
            .and_then(|d| usize::try_from(d).ok())
            .filter(|&d| d > 0)
            .unwrap_or(LANDMARK_INPUT);
        Some(Self {
            session,
            nchw,
            input,
            name,
        })
    }
}

impl LandmarkRunner for OrtLandmarkRunner {
    fn input_size(&self) -> usize {
        self.input
    }
    fn run(&mut self, crop: &[f32]) -> Option<LandmarkOutput> {
        let n = self.input;
        let outs = if self.nchw {
            let mut v = vec![0f32; crop.len()];
            for i in 0..n * n {
                for c in 0..3 {
                    v[c * n * n + i] = crop[i * 3 + c];
                }
            }
            let t = TensorRef::from_array_view(([1usize, 3, n, n], v.as_slice())).ok()?;
            self.session.run(ort::inputs![t]).ok()?
        } else {
            let t = TensorRef::from_array_view(([1usize, n, n, 3], crop)).ok()?;
            self.session.run(ort::inputs![t]).ok()?
        };
        let mut xyz = None;
        let mut score = None;
        for i in 0..outs.len() {
            if let Ok((_, d)) = outs[i].try_extract_tensor::<f32>() {
                if d.len() == NUM_LANDMARKS * 3 {
                    xyz = Some(d.to_vec());
                } else if d.len() == 1 && score.is_none() {
                    // The first scalar is face presence; later ones are other flags.
                    score = Some(presence_probability(d[0], n));
                }
            }
        }
        Some(LandmarkOutput {
            xyz: xyz?,
            score: score?,
        })
    }
    fn name(&self) -> &'static str {
        self.name
    }
}

/// MediaPipe's current 256 px model outputs a logit; the 192 px export a probability.
fn presence_probability(raw: f32, input: usize) -> f32 {
    if input == 256 {
        1.0 / (1.0 + (-raw).exp())
    } else {
        raw
    }
}

/// YuNet face detector model file (optional registry entry).
pub const YUNET_MODEL_FILE: &str = "face_detection_yunet_2023mar.onnx";
/// YuNet fixed input side (letterboxed).
pub const YUNET_INPUT: usize = 640;
/// Minimum combined cls*obj score accepted as a face seed.
pub const YUNET_MIN_SCORE: f32 = 0.5;

/// One stride's raw YuNet outputs (cell-major): classification, objectness
/// and bbox regression (`[dx, dy, log(w/stride), log(h/stride)]` per cell).
#[derive(Clone, Copy)]
pub struct YunetStride<'a> {
    pub cls: &'a [f32],
    pub obj: &'a [f32],
    pub bbox: &'a [f32],
}

/// Decode the best-scoring YuNet anchor across strides and map it back
/// through the letterbox into normalised frame coordinates.
pub fn decode_yunet_face(
    strides: &[(usize, YunetStride)],
    src_w: usize,
    src_h: usize,
) -> Option<(FaceBox, f32)> {
    if src_w == 0 || src_h == 0 {
        return None;
    }
    let scale = (YUNET_INPUT as f32 / src_w as f32).min(YUNET_INPUT as f32 / src_h as f32);
    let nw = (src_w as f32 * scale).round().max(1.0);
    let nh = (src_h as f32 * scale).round().max(1.0);
    let pad_x = (YUNET_INPUT as f32 - nw) / 2.0;
    let pad_y = (YUNET_INPUT as f32 - nh) / 2.0;
    let mut best: Option<(f32, f32, f32, f32, f32)> = None;
    for &(stride, s) in strides {
        let f = YUNET_INPUT / stride;
        let n = f * f;
        if s.cls.len() < n || s.obj.len() < n || s.bbox.len() < n * 4 {
            continue;
        }
        for i in 0..n {
            let score = s.cls[i].clamp(0.0, 1.0) * s.obj[i].clamp(0.0, 1.0);
            if score < YUNET_MIN_SCORE || best.is_some_and(|b| score <= b.0) {
                continue;
            }
            let (gx, gy) = ((i % f) as f32, (i / f) as f32);
            let b = &s.bbox[i * 4..i * 4 + 4];
            let cx640 = (gx + b[0]) * stride as f32;
            let cy640 = (gy + b[1]) * stride as f32;
            let w640 = b[2].exp() * stride as f32;
            let h640 = b[3].exp() * stride as f32;
            best = Some((score, cx640, cy640, w640, h640));
        }
    }
    let (score, cx640, cy640, w640, h640) = best?;
    Some((
        FaceBox {
            cx: ((cx640 - pad_x) / scale / src_w as f32).clamp(0.0, 1.0),
            cy: ((cy640 - pad_y) / scale / src_h as f32).clamp(0.0, 1.0),
            w: (w640 / scale / src_w as f32).clamp(0.05, 0.45),
            h: (h640 / scale / src_h as f32).clamp(0.07, 0.60),
        },
        score,
    ))
}

/// ONNX YuNet detector (letterboxed 640x640, raw 0..255 RGB input). Used
/// only to seed the landmark ROI while not tracking.
pub struct YunetDetector {
    session: Session,
    input_name: String,
    output_names: Vec<String>,
    nchw_buf: Vec<f32>,
}

impl YunetDetector {
    pub fn load(path: &Path, prefer_cuda: bool) -> Option<Self> {
        let env = get_ort_env()?;
        let build = |cuda: bool| -> Option<Session> {
            let b = Session::builder(env).ok()?;
            let mut b = if cuda {
                b.with_execution_providers([ep::CUDA::default().build().error_on_failure()])
                    .ok()?
            } else {
                b.with_intra_threads(2).ok()?
            };
            b.commit_from_file(path).ok()
        };
        let session = if prefer_cuda {
            build(true).or_else(|| build(false))?
        } else {
            build(false)?
        };
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "input".to_string());
        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();
        Some(Self {
            session,
            input_name,
            output_names,
            nchw_buf: Vec::new(),
        })
    }

    /// Best face box (slightly expanded, face-sized clamps) or `None`.
    pub fn detect(&mut self, frame: &RgbFrame) -> Option<FaceBox> {
        let (w, h) = (frame.width, frame.height);
        if w == 0 || h == 0 {
            return None;
        }
        let n = YUNET_INPUT;
        let scale = (n as f32 / w as f32).min(n as f32 / h as f32);
        let nw = ((w as f32 * scale).round() as usize).max(1).min(n);
        let nh = ((h as f32 * scale).round() as usize).max(1).min(n);
        let resized = crate::effects::resize_rgb_bilinear(frame, nw, nh);
        let pad_x = (n - nw) / 2;
        let pad_y = (n - nh) / 2;
        self.nchw_buf.clear();
        self.nchw_buf.resize(3 * n * n, 0.0);
        for y in 0..nh {
            for x in 0..nw {
                let si = (y * nw + x) * 3;
                let di = (pad_y + y) * n + (pad_x + x);
                for c in 0..3 {
                    self.nchw_buf[c * n * n + di] = f32::from(resized.data[si + c]);
                }
            }
        }
        let input =
            TensorRef::from_array_view(([1usize, 3, n, n], self.nchw_buf.as_slice())).ok()?;
        let outs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input])
            .ok()?;
        let mut by_stride: std::collections::HashMap<(usize, &str), Vec<f32>> =
            std::collections::HashMap::new();
        for (i, name) in self.output_names.iter().enumerate() {
            let Some((kind, stride_s)) = name.split_once('_') else {
                continue;
            };
            let Ok(stride) = stride_s.parse::<usize>() else {
                continue;
            };
            if let Ok((_, data)) = outs[i].try_extract_tensor::<f32>() {
                by_stride.insert((stride, kind), data.to_vec());
            }
        }
        let cls_of = |s: usize| {
            by_stride
                .get(&(s, "cls"))
                .map(|v| v.as_slice())
                .unwrap_or(&[])
        };
        let obj_of = |s: usize| {
            by_stride
                .get(&(s, "obj"))
                .map(|v| v.as_slice())
                .unwrap_or(&[])
        };
        let bbox_of = |s: usize| {
            by_stride
                .get(&(s, "bbox"))
                .map(|v| v.as_slice())
                .unwrap_or(&[])
        };
        let strides: Vec<(usize, YunetStride)> = [8usize, 16, 32]
            .iter()
            .map(|&s| {
                (
                    s,
                    YunetStride {
                        cls: cls_of(s),
                        obj: obj_of(s),
                        bbox: bbox_of(s),
                    },
                )
            })
            .collect();
        let (mut bbox, _score) = decode_yunet_face(&strides, w, h)?;
        // Expand a little: YuNet boxes hug the inner face; the landmark
        // crop wants forehead/chin context.
        bbox.w = (bbox.w * 1.35).clamp(0.08, 0.42);
        bbox.h = (bbox.h * 1.25).clamp(0.10, 0.55);
        Some(bbox)
    }
}

/// Landmark analyzer with ROI tracking and One-Euro smoothing.
pub struct OnnxFaceMesh<R: LandmarkRunner> {
    runner: R,
    seed: SkinFallback,
    detector: Option<YunetDetector>,
    roi: Option<Roi>,
    filters: Vec<[OneEuro; 2]>,
    dt: f32,
}

impl<R: LandmarkRunner> OnnxFaceMesh<R> {
    pub fn with_runner(runner: R) -> Self {
        Self {
            runner,
            seed: SkinFallback::default(),
            detector: None,
            roi: None,
            filters: Vec::new(),
            dt: 1.0 / 30.0,
        }
    }

    pub fn with_runner_and_detector(runner: R, detector: Option<YunetDetector>) -> Self {
        Self {
            detector,
            ..Self::with_runner(runner)
        }
    }

    fn crop(frame: &RgbFrame, roi: &Roi, n: usize) -> Vec<f32> {
        let (w, h) = (frame.width, frame.height);
        let s = roi.side / n as f32;
        let mut out = vec![0f32; n * n * 3];
        for y in 0..n {
            let sy = (roi.cy - roi.side / 2.0 + (y as f32 + 0.5) * s).clamp(0.0, (h - 1) as f32);
            for x in 0..n {
                let sx =
                    (roi.cx - roi.side / 2.0 + (x as f32 + 0.5) * s).clamp(0.0, (w - 1) as f32);
                let p = (sy as usize * w + sx as usize) * 3;
                let o = (y * n + x) * 3;
                for c in 0..3 {
                    out[o + c] = f32::from(frame.data[p + c]) / 255.0;
                }
            }
        }
        out
    }

    fn smooth(&mut self, pts: &mut [[f32; 2]]) {
        if self.filters.len() != pts.len() {
            self.filters = (0..pts.len())
                .map(|_| [OneEuro::new(1.5, 20.0), OneEuro::new(1.5, 20.0)])
                .collect();
        }
        for (p, f) in pts.iter_mut().zip(self.filters.iter_mut()) {
            p[0] = f[0].filter(p[0], self.dt);
            p[1] = f[1].filter(p[1], self.dt);
        }
    }

    fn lose_track(&mut self) {
        self.roi = None;
        for f in &mut self.filters {
            f[0].reset();
            f[1].reset();
        }
    }
}

/// Maximum landmark attempts per frame while (re)seeding.
pub const MAX_SEED_ATTEMPTS: usize = 3;

impl<R: LandmarkRunner> FaceAnalyzer for OnnxFaceMesh<R> {
    fn analyze(&mut self, frame: &RgbFrame) -> Option<FaceLandmarks> {
        self.analyze_with_alpha(frame, None)
    }

    fn analyze_with_alpha(
        &mut self,
        frame: &RgbFrame,
        alpha: Option<&[f32]>,
    ) -> Option<FaceLandmarks> {
        let (w, h) = (frame.width, frame.height);
        if w == 0 || h == 0 {
            return None;
        }
        let input = self.runner.input_size();
        let out = match self.roi {
            Some(roi) => {
                let crop = Self::crop(frame, &roi, input);
                match self.runner.run(&crop) {
                    Some(o) if o.score >= MIN_TRACK_SCORE && o.xyz.len() == NUM_LANDMARKS * 3 => {
                        Some((o, roi))
                    }
                    _ => None,
                }
            }
            None => {
                // Retry ladder while not tracking: cluster seed at several
                // scales, then the alpha-silhouette head region. Capped.
                let mut candidates: Vec<Roi> = Vec::new();
                let yunet = self.detector.as_mut().and_then(|d| d.detect(frame));
                let seeds = self.seed.tracker.detect_face_candidates(frame, alpha, 2);
                let seed = seeds.first().copied();
                if let Some(yb) = &yunet {
                    candidates.push(Roi::from_bbox(yb, w, h, 1.6));
                    candidates.push(Roi::from_bbox(yb, w, h, 2.4));
                } else if let Some(seed) = &seed {
                    candidates.push(Roi::from_bbox(seed, w, h, 1.6));
                    candidates.push(Roi::from_bbox(seed, w, h, 1.3));
                }
                if candidates.len() < MAX_SEED_ATTEMPTS {
                    match alpha.and_then(|a| crate::effects::alpha_head_box(w, h, a)) {
                        Some(head) => candidates.push(Roi::from_bbox(&head, w, h, 1.6)),
                        None => {
                            if let Some(second) = seeds.get(1) {
                                candidates.push(Roi::from_bbox(second, w, h, 1.6));
                            } else if let Some(seed) = &seed {
                                candidates.push(Roi::from_bbox(seed, w, h, 2.0));
                            }
                        }
                    }
                }
                if seed.is_none() && candidates.is_empty() {
                    candidates.push(Roi {
                        cx: 0.5 * w as f32,
                        cy: 0.35 * h as f32,
                        side: (0.55 * w as f32).max(0.7 * h as f32),
                    });
                }
                candidates.truncate(MAX_SEED_ATTEMPTS);
                let mut found = None;
                let debug = std::env::var_os("NVB_DEBUG_FACE").is_some();
                if debug {
                    eprintln!(
                        "FACE_SEED seed={:?} alpha={} candidates={}",
                        seed,
                        alpha.is_some(),
                        candidates.len()
                    );
                }
                for roi in candidates {
                    let crop = Self::crop(frame, &roi, input);
                    if debug {
                        eprintln!(
                            "FACE_CROP cx={:.1} cy={:.1} side={:.1}",
                            roi.cx, roi.cy, roi.side
                        );
                    }
                    if let Some(o) = self.runner.run(&crop) {
                        if debug {
                            eprintln!("FACE_SCORE {:.4}", o.score);
                        }
                        if o.score >= MIN_TRACK_SCORE && o.xyz.len() == NUM_LANDMARKS * 3 {
                            found = Some((o, roi));
                            break;
                        }
                    }
                }
                found
            }
        };
        let (out, roi) = match out {
            Some(pair) => pair,
            None => {
                self.lose_track();
                return None;
            }
        };
        let mut pts: Vec<[f32; 2]> = out
            .xyz
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| roi.to_frame(p[0], p[1], input, w, h))
            .collect();
        self.smooth(&mut pts);
        let (mut x0, mut y0, mut x1, mut y1) = (1.0f32, 1.0f32, 0.0f32, 0.0f32);
        for p in &pts[..468] {
            x0 = x0.min(p[0]);
            x1 = x1.max(p[0]);
            y0 = y0.min(p[1]);
            y1 = y1.max(p[1]);
        }
        let bbox = FaceBox {
            cx: (x0 + x1) / 2.0,
            cy: (y0 + y1) / 2.0,
            w: x1 - x0,
            h: y1 - y0,
        };
        // Re-centre the ROI on the tracked face for the next frame.
        self.roi = Some(Roi::from_bbox(&bbox, w, h, 1.5));
        Some(FaceLandmarks {
            pts,
            bbox,
            score: out.score,
        })
    }

    fn backend_name(&self) -> &'static str {
        self.runner.name()
    }
}

pub fn landmark_model_path(dir: &Path) -> PathBuf {
    dir.join(LANDMARK_MODEL_FILE)
}

/// `pref`: `"auto" | "onnx_cuda" | "onnx_cpu" | "skin"`. Falls back to
/// [`SkinFallback`] whenever the model or ONNX Runtime is unavailable.
pub fn build_face_analyzer(pref: &str) -> Box<dyn FaceAnalyzer> {
    build_face_analyzer_in(pref, &nvb_core::models::models_dir())
}

pub fn build_face_analyzer_in(pref: &str, dir: &Path) -> Box<dyn FaceAnalyzer> {
    if pref != "skin" {
        let path = landmark_model_path(dir);
        if path.is_file() {
            let cuda = matches!(pref, "auto" | "onnx_cuda");
            if let Some(r) = OrtLandmarkRunner::load(&path, cuda) {
                let detector = YunetDetector::load(&dir.join(YUNET_MODEL_FILE), cuda);
                return Box::new(OnnxFaceMesh::with_runner_and_detector(r, detector));
            }
        }
    }
    Box::new(SkinFallback::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        score: f32,
        calls: usize,
    }
    impl LandmarkRunner for Fake {
        fn run(&mut self, _crop: &[f32]) -> Option<LandmarkOutput> {
            self.calls += 1;
            // Every landmark at crop centre except the iris pair.
            let c = LANDMARK_INPUT as f32 / 2.0;
            let mut xyz = Vec::new();
            for i in 0..NUM_LANDMARKS {
                let dx = match i {
                    LEFT_IRIS_CENTER => -20.0,
                    RIGHT_IRIS_CENTER => 20.0,
                    _ => 0.0,
                };
                xyz.extend([c + dx, c, 0.0]);
            }
            Some(LandmarkOutput {
                xyz,
                score: self.score,
            })
        }
        fn name(&self) -> &'static str {
            "onnx_face_mesh_cpu"
        }
    }

    fn orange(w: usize, h: usize) -> RgbFrame {
        let mut f = RgbFrame::new(w, h);
        for p in f.data.as_chunks_mut::<3>().0.iter_mut() {
            p.copy_from_slice(&[224, 172, 140]);
        }
        f
    }

    #[test]
    fn skin_fallback_false_positives_on_flat_skin_tone() {
        let mut s = SkinFallback::default();
        assert!(s.analyze(&orange(640, 480)).is_some());
        assert_eq!(s.backend_name(), "ycbcr_skin_tracker");
    }

    #[test]
    fn low_presence_score_rejects_the_same_frame() {
        let mut m = OnnxFaceMesh::with_runner(Fake {
            score: 0.1,
            calls: 0,
        });
        assert!(m.analyze(&orange(640, 480)).is_none());
        assert!(m.roi.is_none());
    }

    struct SeqFake {
        scores: Vec<f32>,
        calls: usize,
    }
    impl LandmarkRunner for SeqFake {
        fn run(&mut self, _crop: &[f32]) -> Option<LandmarkOutput> {
            let score = self
                .scores
                .get(self.calls)
                .copied()
                .unwrap_or(*self.scores.last().unwrap_or(&0.0));
            self.calls += 1;
            let c = LANDMARK_INPUT as f32 / 2.0;
            let mut xyz = Vec::new();
            for i in 0..NUM_LANDMARKS {
                let dx = match i {
                    LEFT_IRIS_CENTER => -20.0,
                    RIGHT_IRIS_CENTER => 20.0,
                    _ => 0.0,
                };
                xyz.extend([c + dx, c, 0.0]);
            }
            Some(LandmarkOutput { xyz, score })
        }
        fn name(&self) -> &'static str {
            "onnx_face_mesh_cpu"
        }
    }

    #[test]
    fn retry_ladder_succeeds_on_second_attempt() {
        let mut m = OnnxFaceMesh::with_runner(SeqFake {
            scores: vec![0.1, 0.99],
            calls: 0,
        });
        let l = m.analyze(&orange(640, 480)).expect("second crop locks");
        assert_eq!(l.pts.len(), NUM_LANDMARKS);
        assert_eq!(m.runner.calls, 2);
    }

    #[test]
    fn retry_ladder_stops_after_three_attempts() {
        let mut m = OnnxFaceMesh::with_runner(SeqFake {
            scores: vec![0.0],
            calls: 0,
        });
        assert!(m.analyze(&orange(640, 480)).is_none());
        assert_eq!(m.runner.calls, 3, "ladder must cap at 3 attempts per frame");
        assert!(m.roi.is_none());
    }

    #[test]
    fn landmarks_map_back_to_frame_and_expose_iris() {
        let mut m = OnnxFaceMesh::with_runner(Fake {
            score: 0.99,
            calls: 0,
        });
        let l = m.analyze(&orange(640, 480)).expect("landmarks");
        assert_eq!(l.pts.len(), NUM_LANDMARKS);
        let (le, re) = l.iris_centers().unwrap();
        assert!(le[0] < re[0]);
        assert!((le[1] - re[1]).abs() < 1e-4);
        assert!(m.roi.is_some(), "ROI tracked for next frame");
        assert!(l.pts.iter().all(|p| (-0.5..1.5).contains(&p[0])));
    }

    #[test]
    fn anchor_uses_eyes_and_nose_not_bbox_centre() {
        let mut pts = vec![[0.5f32, 0.5]; NUM_LANDMARKS];
        pts[LEFT_IRIS_CENTER] = [0.28, 0.36];
        pts[RIGHT_IRIS_CENTER] = [0.36, 0.36];
        pts[NOSE_TIP] = [0.32, 0.45];
        let l = FaceLandmarks {
            pts,
            bbox: FaceBox {
                cx: 0.5,
                cy: 0.5,
                w: 0.3,
                h: 0.4,
            },
            score: 1.0,
        };
        let (cx, cy) = l.anchor();
        assert!((cx - 0.32).abs() < 1e-5 && (cy - 0.39).abs() < 1e-5);
        assert!((l.interocular().unwrap() - 0.08).abs() < 1e-5);
        assert_eq!(l.tracking_box().w, 0.3);
    }

    #[test]
    fn presence_logit_is_squashed_only_for_the_256px_model() {
        assert!((presence_probability(0.0, 256) - 0.5).abs() < 1e-6);
        assert!(presence_probability(8.0, 256) > 0.99);
        assert_eq!(presence_probability(0.2, 192), 0.2);
    }

    #[test]
    fn yunet_decode_maps_peak_cell_back_to_letterboxed_frame() {
        // Stride-32 peak at grid (9,10) of a 20x20 map, bbox centre offset
        // (+0.5,+0.5) cells, exp sizes 4x6 cells. For a 1280x720 source
        // letterboxed into 640x640 (scale 0.5, pad_y 140):
        //   cx=(9.5)*32=304 -> 304/0.5/1280 = 0.475
        //   cy=(10.5)*32=336 -> (336-140)/0.5/720 = 0.544
        //   w=4*32/0.5/1280=0.20, h=6*32/0.5/720=0.533
        let mut cls32 = vec![0.0f32; 400];
        let mut obj32 = vec![0.0f32; 400];
        let mut bbox32 = vec![0.0f32; 400 * 4];
        cls32[10 * 20 + 9] = 0.9;
        obj32[10 * 20 + 9] = 0.9;
        bbox32[(10 * 20 + 9) * 4..(10 * 20 + 9) * 4 + 4].copy_from_slice(&[
            0.5,
            0.5,
            4.0f32.ln(),
            6.0f32.ln(),
        ]);
        let empty8 = YunetStride {
            cls: &[],
            obj: &[],
            bbox: &[],
        };
        let s32 = YunetStride {
            cls: &cls32,
            obj: &obj32,
            bbox: &bbox32,
        };
        let (face, score) = decode_yunet_face(&[(8, empty8), (16, empty8), (32, s32)], 1280, 720)
            .expect("peak decodes");
        assert!((score - 0.81).abs() < 1e-5, "{score}");
        assert!((face.cx - 0.475).abs() < 1e-4, "{}", face.cx);
        assert!((face.cy - 0.5444).abs() < 1e-3, "{}", face.cy);
        assert!((face.w - 0.20).abs() < 1e-4, "{}", face.w);
        assert!((face.h - 0.5333).abs() < 1e-3, "{}", face.h);
        // Below threshold everywhere -> None.
        assert!(decode_yunet_face(&[(32, s32)], 1280, 720).is_some());
        let zero = YunetStride {
            cls: &cls32,
            obj: &[0.0f32; 400],
            bbox: &bbox32,
        };
        assert!(decode_yunet_face(&[(32, zero)], 1280, 720).is_none());
    }

    #[test]
    fn missing_model_falls_back_to_skin() {
        let dir = std::env::temp_dir().join(format!("nvb_face_none_{}", std::process::id()));
        let a = build_face_analyzer_in("auto", &dir);
        assert_eq!(a.backend_name(), "ycbcr_skin_tracker");
    }

    #[test]
    fn one_euro_smooths_jitter_but_follows_motion() {
        let mut f = OneEuro::new(1.0, 0.0);
        let dt = 1.0 / 30.0;
        f.filter(0.0, dt);
        let jit = f.filter(0.01, dt);
        assert!(jit < 0.01 && jit > 0.0);
        let mut g = OneEuro::new(1.0, 50.0);
        g.filter(0.0, dt);
        let mut v = 0.0;
        for _ in 0..10 {
            v = g.filter(1.0, dt);
        }
        assert!(v > 0.9, "{v}");
    }

    #[test]
    fn roi_maps_crop_centre_to_roi_centre() {
        let b = FaceBox {
            cx: 0.5,
            cy: 0.5,
            w: 0.2,
            h: 0.3,
        };
        let r = Roi::from_bbox(&b, 640, 480, 1.0);
        let p = r.to_frame(96.0, 96.0, LANDMARK_INPUT, 640, 480);
        assert_eq!(r.to_frame(128.0, 128.0, 256, 640, 480), p);
        assert!((p[0] - 0.5).abs() < 1e-5 && (p[1] - 0.5).abs() < 1e-5);
    }

    /// Needs `NVB_TEST_MODELS=1`, the converted ONNX in the models dir and a
    /// labelled portrait at `rust/fixtures/face_640x480.png` (not shipped).
    #[test]
    #[ignore]
    fn real_model_finds_both_irises() {
        if std::env::var("NVB_TEST_MODELS").is_err() {
            return;
        }
        let img = RgbFrame::load_from_path(Path::new("../../fixtures/face_640x480.png")).unwrap();
        let mut a = build_face_analyzer("auto");
        assert_ne!(a.backend_name(), "ycbcr_skin_tracker");
        let l = a.analyze(&img).expect("face");
        assert!(l.iris_centers().is_some());
    }
}
