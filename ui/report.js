// Pure view-model helpers shared by renderer.js (browser global `NvbReport`)
// and `bun test` (CommonJS). No DOM access here.
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.NvbReport = factory();
})(typeof self !== "undefined" ? self : this, function () {
  const MINUS = "−";
  const num = (v, d = 0) => (typeof v === "number" && Number.isFinite(v) ? v : d);
  const fmtDb = (v) => {
    const r = Math.round(num(v, -90));
    return r < 0 ? `${MINUS}${Math.abs(r)}` : String(r);
  };

  /** Mic "Test & Compare" badge: `Noise floor -38 -> -74 dBFS · Score 52 -> 86`. */
  function micCompareBadge(res) {
    const after = res && res.quality;
    const before = res && res.quality_raw;
    if (!after || !before) return `${MINUS}${num(res && res.noise_floor_reduction_db)} dB noise`;
    return (
      `Noise floor ${fmtDb(before.noise_floor_dbfs)} → ${fmtDb(after.noise_floor_dbfs)} dBFS` +
      ` · Score ${Math.round(before.score_0_100)} → ${Math.round(after.score_0_100)}`
    );
  }

  function micCompareInfo(res) {
    const a = res && res.quality;
    const base = `Raw: ${res.raw_rms_db} dBFS  |  Broadcast: ${res.processed_rms_db} dBFS (${res.duration_sec}s)`;
    return a ? `${base}  |  Voice SNR ${a.voice_snr_db} dB (${a.verdict})` : base;
  }

  /** Live meter model: bar fills (0-100 over -90..0 dBFS) and the suppression chip. */
  function liveMeter(mic) {
    const pct = (db) => Math.max(0, Math.min(100, ((num(db, -90) + 90) / 90) * 100));
    const m = mic || {};
    const inDb = m.input_dbfs ?? (m.meter && m.meter.input_rms_db);
    const outDb = m.output_dbfs ?? (m.meter && m.meter.output_rms_db);
    const removed = num(m.noise_removed_db, 0);
    return {
      inPct: pct(inDb),
      outPct: pct(outDb),
      chip: m.running && removed >= 1 ? `${MINUS}${Math.round(removed)} dB noise removed` : "",
      vad: Boolean(m.vad),
    };
  }

  /** `face: onnx_face_mesh · 47 fps` status chip (empty while the camera is off). */
  function faceChipText(cam) {
    if (!cam || !cam.running) return "";
    return `face: ${cam.face_backend || "n/a"} · ${Math.round(num(cam.fps))} fps`;
  }

  function debounce(fn, ms, timers = { set: setTimeout, clear: clearTimeout }) {
    let t = null;
    return (...args) => {
      if (t !== null) timers.clear(t);
      t = timers.set(() => {
        t = null;
        fn(...args);
      }, ms);
    };
  }

  /** Files tab before/after quality summary (audio jobs only). */
  function fileQualityText(job) {
    const q = job && job.quality;
    if (!q) return "";
    return `Voice quality ${Math.round(q.score_0_100)}/100 (${q.verdict}) · SNR ${q.voice_snr_db} dB · noise floor ${fmtDb(q.noise_floor_dbfs)} dBFS`;
  }

  /** Which before/after view the finished job gets: "audio" | "video" | "". */
  function fileCompareMode(job) {
    if (!job || job.status !== "completed" || !job.output_path) return "";
    return job.media_kind === "video" ? "video" : job.media_kind === "audio" ? "audio" : "";
  }

  return { fileCompareMode, fmtDb, micCompareBadge, micCompareInfo, liveMeter, faceChipText, debounce, fileQualityText };
});
