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
use ort::value::Tensor;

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
        let bbox = self.tracker.detect_face(frame)?;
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
        let t = if self.nchw {
            let mut v = vec![0f32; crop.len()];
            for i in 0..n * n {
                for c in 0..3 {
                    v[c * n * n + i] = crop[i * 3 + c];
                }
            }
            Tensor::from_array(([1usize, 3, n, n], v)).ok()?
        } else {
            Tensor::from_array(([1usize, n, n, 3], crop.to_vec())).ok()?
        };
        let outs = self.session.run(ort::inputs![t]).ok()?;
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

/// Landmark analyzer with ROI tracking and One-Euro smoothing.
pub struct OnnxFaceMesh<R: LandmarkRunner> {
    runner: R,
    seed: SkinFallback,
    roi: Option<Roi>,
    filters: Vec<[OneEuro; 2]>,
    dt: f32,
}

impl<R: LandmarkRunner> OnnxFaceMesh<R> {
    pub fn with_runner(runner: R) -> Self {
        Self {
            runner,
            seed: SkinFallback::default(),
            roi: None,
            filters: Vec::new(),
            dt: 1.0 / 30.0,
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

impl<R: LandmarkRunner> FaceAnalyzer for OnnxFaceMesh<R> {
    fn analyze(&mut self, frame: &RgbFrame) -> Option<FaceLandmarks> {
        let (w, h) = (frame.width, frame.height);
        if w == 0 || h == 0 {
            return None;
        }
        let roi = match self.roi {
            Some(r) => r,
            None => {
                let seed = self.seed.analyze(frame)?;
                Roi::from_bbox(&seed.bbox, w, h, 1.6)
            }
        };
        let input = self.runner.input_size();
        let crop = Self::crop(frame, &roi, input);
        let out = match self.runner.run(&crop) {
            Some(o) if o.score >= MIN_TRACK_SCORE && o.xyz.len() == NUM_LANDMARKS * 3 => o,
            _ => {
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
                return Box::new(OnnxFaceMesh::with_runner(r));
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
