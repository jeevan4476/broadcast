"use strict";

const { describe, expect, test, afterEach } = require("bun:test");
const fs = require("fs");
const http = require("http");
const os = require("os");
const path = require("path");
const zlib = require("zlib");

const {
  DEFAULT_UI_PREFS,
  crc32,
  createTrayIconPngBuffer,
  getUiPrefsPath,
  loadUiPrefs,
  saveUiPrefs,
  parseCliArgs,
  fetchBackendState,
  postBackendEffect,
  buildTrayMenuTemplate,
  createTrayController,
} = require("../ui/tray");

const tempDirs = [];

function makeTempDir() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "nvb-tray-test-"));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length) {
    const dir = tempDirs.pop();
    try {
      fs.rmSync(dir, { recursive: true, force: true });
    } catch (_) {
      // ignore cleanup failures
    }
  }
});

function parsePngChunks(buf) {
  const chunks = [];
  let offset = 8; // skip PNG signature
  while (offset + 12 <= buf.length) {
    const length = buf.readUInt32BE(offset);
    const type = buf.subarray(offset + 4, offset + 8).toString("ascii");
    const data = buf.subarray(offset + 8, offset + 8 + length);
    const storedCrc = buf.readUInt32BE(offset + 8 + length);
    const computedCrc = crc32(buf.subarray(offset + 4, offset + 8 + length));
    chunks.push({ type, length, data, storedCrc, computedCrc });
    offset += 12 + length;
  }
  return chunks;
}

function makeMockBackendState({ mic = true, speaker = false, blur = true } = {}) {
  return {
    config: {
      microphone: {
        effects: {
          noise_removal: { enabled: mic, strength: 0.85 },
        },
      },
      speaker: {
        effects: {
          speaker_noise_removal: { enabled: speaker, strength: 0.75 },
        },
      },
      camera: {
        effects: {
          background_blur: { enabled: blur, strength: 0.7, mode: "quality" },
        },
      },
    },
  };
}

describe("createTrayIconPngBuffer", () => {
  test("produces a valid 32x32 RGBA PNG with valid CRCs and NVIDIA green/dark pixels", () => {
    const png = createTrayIconPngBuffer(32);
    expect(Buffer.isBuffer(png)).toBe(true);
    expect(png.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))).toBe(true);

    const chunks = parsePngChunks(png);
    expect(chunks.map((c) => c.type)).toEqual(["IHDR", "IDAT", "IEND"]);
    for (const chunk of chunks) {
      expect(chunk.storedCrc).toBe(chunk.computedCrc);
    }

    const ihdr = chunks[0].data;
    expect(ihdr.length).toBe(13);
    expect(ihdr.readUInt32BE(0)).toBe(32); // width
    expect(ihdr.readUInt32BE(4)).toBe(32); // height
    expect(ihdr[8]).toBe(8); // bit depth
    expect(ihdr[9]).toBe(6); // RGBA color type

    const raw = zlib.inflateSync(chunks[1].data);
    expect(raw.length).toBe(32 * (1 + 32 * 4));

    // Verify transparent corner pixel (0, 0), NVIDIA green badge pixels, and dark center mark
    expect(raw[0]).toBe(0); // filter byte
    expect(raw[1 + 3]).toBe(0); // corner alpha = 0

    let greenPixels = 0;
    let darkPixels = 0;
    for (let y = 0; y < 32; y++) {
      const rowOff = y * (1 + 32 * 4);
      for (let x = 0; x < 32; x++) {
        const off = rowOff + 1 + x * 4;
        const r = raw[off];
        const g = raw[off + 1];
        const b = raw[off + 2];
        const a = raw[off + 3];
        if (a > 240 && r === 0x76 && g === 0xb9 && b === 0x00) greenPixels++;
        if (a > 240 && r <= 0x20 && g <= 0x20 && b <= 0x20) darkPixels++;
      }
    }
    expect(greenPixels).toBeGreaterThan(100);
    expect(darkPixels).toBeGreaterThan(20);
  });

  test("supports custom dimensions", () => {
    const png = createTrayIconPngBuffer(24);
    const chunks = parsePngChunks(png);
    expect(chunks[0].data.readUInt32BE(0)).toBe(24);
    expect(chunks[0].data.readUInt32BE(4)).toBe(24);
    const raw = zlib.inflateSync(chunks[1].data);
    expect(raw.length).toBe(24 * (1 + 24 * 4));
  });
});

describe("UI preferences persistence", () => {
  test("resolves path from XDG_CONFIG_HOME", () => {
    const p = getUiPrefsPath({ xdgConfigHome: "/tmp/custom-xdg" });
    expect(p).toBe(path.join("/tmp/custom-xdg", "nv-broadcast", "ui-prefs.json"));
  });

  test("returns defaults when prefs file is missing", () => {
    const dir = makeTempDir();
    const prefs = loadUiPrefs({ xdgConfigHome: dir });
    expect(prefs).toEqual({ minimizeToTray: true, startMinimized: false });
  });

  test("saves, reloads, and merges partial patches atomically without leftover tmp files", () => {
    const dir = makeTempDir();
    const first = saveUiPrefs({ startMinimized: true }, { xdgConfigHome: dir });
    expect(first).toEqual({ minimizeToTray: true, startMinimized: true });

    const reloaded = loadUiPrefs({ xdgConfigHome: dir });
    expect(reloaded).toEqual({ minimizeToTray: true, startMinimized: true });

    const second = saveUiPrefs({ minimizeToTray: false }, { xdgConfigHome: dir });
    expect(second).toEqual({ minimizeToTray: false, startMinimized: true });
    expect(loadUiPrefs({ xdgConfigHome: dir })).toEqual({ minimizeToTray: false, startMinimized: true });

    const nvbDir = path.join(dir, "nv-broadcast");
    const files = fs.readdirSync(nvbDir);
    expect(files).toEqual(["ui-prefs.json"]);
  });

  test("falls back safely on corrupt JSON or wrong field types", () => {
    const dir = makeTempDir();
    const prefsFile = getUiPrefsPath({ xdgConfigHome: dir });
    fs.mkdirSync(path.dirname(prefsFile), { recursive: true });

    fs.writeFileSync(prefsFile, "{not valid json!!!", "utf8");
    expect(loadUiPrefs({ xdgConfigHome: dir })).toEqual(DEFAULT_UI_PREFS);

    fs.writeFileSync(prefsFile, JSON.stringify(["array", "not", "object"]), "utf8");
    expect(loadUiPrefs({ xdgConfigHome: dir })).toEqual(DEFAULT_UI_PREFS);

    fs.writeFileSync(prefsFile, JSON.stringify({ minimizeToTray: "yes", startMinimized: true }), "utf8");
    expect(loadUiPrefs({ xdgConfigHome: dir })).toEqual({ minimizeToTray: true, startMinimized: true });
  });
});

describe("parseCliArgs", () => {
  test("extracts --tab=<tab> and --minimized flags", () => {
    expect(parseCliArgs(["electron", ".", "--tab=camera", "--minimized"])).toEqual({
      tab: "camera",
      minimized: true,
    });
    expect(parseCliArgs(["electron", ".", "--tab=settings"])).toEqual({
      tab: "settings",
      minimized: false,
    });
    expect(parseCliArgs(["electron", "."])).toEqual({
      tab: null,
      minimized: false,
    });
  });
});

describe("buildTrayMenuTemplate", () => {
  test("builds full menu structure reflecting visibility, backend state, and prefs", () => {
    const calls = { toggleWin: 0, effects: [], prefs: [], quit: 0 };
    const template = buildTrayMenuTemplate({
      isWindowVisible: true,
      state: makeMockBackendState({ mic: true, speaker: false, blur: true }),
      prefs: { minimizeToTray: true, startMinimized: false },
      onToggleWindow: () => {
        calls.toggleWin += 1;
      },
      onToggleEffect: (effectId, enabled) => {
        calls.effects.push({ effectId, enabled });
      },
      onUpdatePrefs: (patch) => {
        calls.prefs.push(patch);
      },
      onQuit: () => {
        calls.quit += 1;
      },
    });

    expect(template.map((i) => i.type === "separator" ? "---" : i.label)).toEqual([
      "Hide NVIDIA Broadcast",
      "---",
      "Microphone Noise Removal",
      "Speaker Noise Removal",
      "Camera Background Blur",
      "---",
      "Minimize to Tray on Close",
      "Start Minimized to Tray",
      "---",
      "Quit NVIDIA Broadcast",
    ]);

    const byId = Object.fromEntries(template.filter((i) => i.id).map((i) => [i.id, i]));
    expect(byId["effect-noise_removal"].checked).toBe(true);
    expect(byId["effect-speaker_noise_removal"].checked).toBe(false);
    expect(byId["effect-background_blur"].checked).toBe(true);
    expect(byId["pref-minimize-to-tray"].checked).toBe(true);
    expect(byId["pref-start-minimized"].checked).toBe(false);

    byId["toggle-window"].click();
    byId["effect-noise_removal"].click({ checked: false });
    byId["effect-speaker_noise_removal"].click({ checked: true });
    byId["effect-background_blur"].click({ checked: false });
    byId["pref-minimize-to-tray"].click({ checked: false });
    byId["pref-start-minimized"].click({ checked: true });
    byId["quit"].click();

    expect(calls.toggleWin).toBe(1);
    expect(calls.effects).toEqual([
      { effectId: "noise_removal", enabled: false },
      { effectId: "speaker_noise_removal", enabled: true },
      { effectId: "background_blur", enabled: false },
    ]);
    expect(calls.prefs).toEqual([{ minimizeToTray: false }, { startMinimized: true }]);
    expect(calls.quit).toBe(1);
  });

  test("shows 'Show NVIDIA Broadcast' when window is hidden and disables effects without backend", () => {
    const template = buildTrayMenuTemplate({
      isWindowVisible: false,
      state: null,
      prefs: { minimizeToTray: false, startMinimized: true },
    });
    const byId = Object.fromEntries(template.filter((i) => i.id).map((i) => [i.id, i]));
    expect(byId["toggle-window"].label).toBe("Show NVIDIA Broadcast");
    expect(byId["effect-noise_removal"].enabled).toBe(false);
    expect(byId["effect-speaker_noise_removal"].enabled).toBe(false);
    expect(byId["effect-background_blur"].enabled).toBe(false);
  });
});

describe("createTrayController with live mock HTTP backend", () => {
  test("fetches state with X-NVB-Token, toggles effects via POST /api/effect, and toggles window/prefs", async () => {
    const token = "secret-test-token";
    const backendState = makeMockBackendState({ mic: true, speaker: false, blur: false });
    const receivedRequests = [];

    const server = http.createServer((req, res) => {
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        const rawBody = Buffer.concat(chunks).toString("utf8");
        receivedRequests.push({
          method: req.method,
          url: req.url,
          token: req.headers["x-nvb-token"],
          body: rawBody ? JSON.parse(rawBody) : null,
        });

        if (req.headers["x-nvb-token"] !== token) {
          res.writeHead(401, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ error: "unauthorized" }));
          return;
        }

        if (req.method === "GET" && req.url === "/api/state") {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify(backendState));
          return;
        }

        if (req.method === "POST" && req.url === "/api/effect") {
          const body = JSON.parse(rawBody);
          if (body.effect_id === "noise_removal") {
            backendState.config.microphone.effects.noise_removal.enabled = Boolean(body.enabled);
          } else if (body.effect_id === "speaker_noise_removal") {
            backendState.config.speaker.effects.speaker_noise_removal.enabled = Boolean(body.enabled);
          } else if (body.effect_id === "background_blur") {
            backendState.config.camera.effects.background_blur.enabled = Boolean(body.enabled);
          }
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: true, config: backendState.config }));
          return;
        }

        res.writeHead(404);
        res.end();
      });
    });

    await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    const port = server.address().port;
    const baseUrl = `http://127.0.0.1:${port}`;

    try {
      // Direct HTTP helper checks
      const fetched = await fetchBackendState({ url: baseUrl, token });
      expect(fetched.config.microphone.effects.noise_removal.enabled).toBe(true);

      const postRes = await postBackendEffect({
        url: baseUrl,
        token,
        effectId: "background_blur",
        enabled: true,
      });
      expect(postRes.ok).toBe(true);
      expect(backendState.config.camera.effects.background_blur.enabled).toBe(true);

      // Controller test with mocked Electron Tray / Menu / nativeImage / BrowserWindow
      const dir = makeTempDir();
      let prefs = loadUiPrefs({ xdgConfigHome: dir });
      let winVisible = true;
      let quitCount = 0;
      let latestTemplate = null;
      const trayEvents = {};
      let trayDestroyed = false;

      class MockTray {
        constructor(icon) {
          this.icon = icon;
          this.tooltip = "";
        }
        setToolTip(t) {
          this.tooltip = t;
        }
        setContextMenu(menu) {
          this.menu = menu;
        }
        on(ev, fn) {
          trayEvents[ev] = fn;
        }
        isDestroyed() {
          return trayDestroyed;
        }
        destroy() {
          trayDestroyed = true;
        }
      }

      const MockMenu = {
        buildFromTemplate(tpl) {
          latestTemplate = tpl;
          return { items: tpl };
        },
      };

      const MockNativeImage = {
        createFromBuffer(buf) {
          return { buffer: buf };
        },
      };

      const mockWin = {
        isDestroyed: () => false,
        isVisible: () => winVisible,
        isMinimized: () => false,
        hide: () => {
          winVisible = false;
        },
        show: () => {
          winVisible = true;
        },
        focus: () => {},
        restore: () => {},
      };

      const ctrl = createTrayController({
        Tray: MockTray,
        Menu: MockMenu,
        nativeImage: MockNativeImage,
        getWindow: () => mockWin,
        getBackendInfo: () => ({ url: baseUrl, token }),
        getPrefs: () => prefs,
        updatePrefs: (patch) => {
          prefs = saveUiPrefs(patch, { xdgConfigHome: dir, currentPrefs: prefs });
          return prefs;
        },
        onQuit: () => {
          quitCount += 1;
        },
        pollIntervalMs: 0,
      });

      expect(ctrl.init()).toBe(true);
      expect(ctrl.isAvailable()).toBe(true);
      await ctrl.refreshFromBackend();

      let byId = Object.fromEntries(latestTemplate.filter((i) => i.id).map((i) => [i.id, i]));
      expect(byId["toggle-window"].label).toBe("Hide NVIDIA Broadcast");
      expect(byId["effect-noise_removal"].checked).toBe(true);
      expect(byId["effect-background_blur"].checked).toBe(true);

      // Toggle mic noise removal off via tray menu
      await byId["effect-noise_removal"].click({ checked: false });
      expect(backendState.config.microphone.effects.noise_removal.enabled).toBe(false);
      byId = Object.fromEntries(latestTemplate.filter((i) => i.id).map((i) => [i.id, i]));
      expect(byId["effect-noise_removal"].checked).toBe(false);

      // Clicking tray icon hides window & flips label
      trayEvents.click();
      expect(winVisible).toBe(false);
      byId = Object.fromEntries(latestTemplate.filter((i) => i.id).map((i) => [i.id, i]));
      expect(byId["toggle-window"].label).toBe("Show NVIDIA Broadcast");

      // Toggle pref via tray menu
      byId["pref-start-minimized"].click({ checked: true });
      expect(prefs.startMinimized).toBe(true);
      expect(loadUiPrefs({ xdgConfigHome: dir }).startMinimized).toBe(true);

      // Quit via tray menu
      byId["quit"].click();
      expect(quitCount).toBe(1);

      ctrl.destroy();
      expect(ctrl.isAvailable()).toBe(false);
      expect(trayDestroyed).toBe(true);

      // Verify X-NVB-Token was sent on every backend request
      expect(receivedRequests.length).toBeGreaterThanOrEqual(4);
      for (const req of receivedRequests) {
        expect(req.token).toBe(token);
      }
    } finally {
      await new Promise((resolve) => server.close(resolve));
    }
  });

  test("handles Tray constructor failure gracefully without throwing", () => {
    class FailingTray {
      constructor() {
        throw new Error("No AppIndicator service available");
      }
    }
    const ctrl = createTrayController({
      Tray: FailingTray,
      Menu: { buildFromTemplate: (t) => t },
      nativeImage: { createFromBuffer: (b) => b },
      pollIntervalMs: 0,
    });
    expect(ctrl.init()).toBe(false);
    expect(ctrl.isAvailable()).toBe(false);
    ctrl.destroy();
  });
});

describe("daemonArgs", () => {
  const { daemonArgs } = require("../ui/daemon");

  test("spawned daemon is discoverable via --daemon-file", () => {
    const args = daemonArgs({});
    expect(args).toContain("--daemon-file");
    expect(args).toContain("--host");
    expect(args).toContain("127.0.0.1");
  });

  test("NVB_CONFIG_PATH is still forwarded", () => {
    const args = daemonArgs({ NVB_CONFIG_PATH: "/tmp/cfg.json" });
    expect(args).toContain("--config");
    expect(args).toContain("/tmp/cfg.json");
  });
});

describe("resolveDaemonBin", () => {
  const { resolveDaemonBin } = require("../ui/daemon");

  function fakeExe(p) {
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, "#!/bin/sh\n");
    fs.chmodSync(p, 0o755);
    return p;
  }

  test("prefers NVB_DAEMON_BIN, then release, then debug, then PATH", () => {
    const root = makeTempDir();
    const release = fakeExe(path.join(root, "rust/target/release/nvb-daemon"));
    const debug = fakeExe(path.join(root, "rust/target/debug/nvb-daemon"));
    const envBin = fakeExe(path.join(root, "custom-daemon"));
    const binDir = path.join(root, "bin");
    fakeExe(path.join(binDir, "nvb-daemon"));

    expect(resolveDaemonBin({ root, env: { NVB_DAEMON_BIN: envBin, PATH: binDir } })).toBe(envBin);
    expect(resolveDaemonBin({ root, env: { PATH: binDir } })).toBe(release);
    fs.rmSync(release);
    expect(resolveDaemonBin({ root, env: { PATH: binDir } })).toBe(debug);
    fs.rmSync(debug);
    expect(resolveDaemonBin({ root, env: { PATH: binDir } })).toBe(path.join(binDir, "nvb-daemon"));
  });

  test("ignores non-executable NVB_DAEMON_BIN and returns null when nothing found", () => {
    const root = makeTempDir();
    const notExe = path.join(root, "nope");
    fs.writeFileSync(notExe, "x");
    fs.chmodSync(notExe, 0o644);
    expect(resolveDaemonBin({ root, env: { NVB_DAEMON_BIN: notExe, PATH: "" } })).toBeNull();
    expect(resolveDaemonBin({ root, env: {} })).toBeNull();
  });
});

describe("report view-models (mic compare, live meters, chips)", () => {
  const R = require("../ui/report.js");
  const res = {
    noise_floor_reduction_db: 12,
    raw_rms_db: -30,
    processed_rms_db: -42,
    duration_sec: 5,
    quality_raw: { noise_floor_dbfs: -38.2, score_0_100: 52, voice_snr_db: 14, verdict: "poor" },
    quality: { noise_floor_dbfs: -73.9, score_0_100: 86, voice_snr_db: 38.5, verdict: "studio" },
  };

  test("mic compare badge shows noise floor and score before -> after", () => {
    expect(R.micCompareBadge(res)).toBe("Noise floor −38 → −74 dBFS · Score 52 → 86");
    expect(R.micCompareInfo(res)).toContain("Voice SNR 38.5 dB (studio)");
  });

  test("badge falls back when the daemon returns no quality", () => {
    expect(R.micCompareBadge({ noise_floor_reduction_db: 7 })).toBe("−7 dB noise");
  });

  test("live meter: dual bar fills and noise-removed chip", () => {
    const m = R.liveMeter({ running: true, input_dbfs: -45, output_dbfs: -90, noise_removed_db: 32.4, vad: true });
    expect(m.inPct).toBeCloseTo(50);
    expect(m.outPct).toBe(0);
    expect(m.chip).toBe("−32 dB noise removed");
    expect(m.vad).toBe(true);
    expect(R.liveMeter({ running: false, noise_removed_db: 30 }).chip).toBe("");
    // old daemons without the additive keys still render
    expect(R.liveMeter({ running: true, meter: { input_rms_db: -30, output_rms_db: -60 } }).inPct).toBeCloseTo(66.67, 1);
  });

  test("face chip and file quality text", () => {
    expect(R.faceChipText({ running: true, face_backend: "onnx_face_mesh_cuda", fps: 46.8 })).toBe(
      "face: onnx_face_mesh_cuda · 47 fps"
    );
    expect(R.faceChipText({ running: false })).toBe("");
    expect(R.fileQualityText({ quality: { score_0_100: 81, verdict: "good", voice_snr_db: 30, noise_floor_dbfs: -61 } })).toContain(
      "81/100 (good)"
    );
    expect(R.fileQualityText({})).toBe("");
  });

  test("file compare mode picks audio A/B or video thumbnails only when completed", () => {
    expect(R.fileCompareMode({ status: "completed", media_kind: "audio", output_path: "/o.wav" })).toBe("audio");
    expect(R.fileCompareMode({ status: "completed", media_kind: "video", output_path: "/o.mp4" })).toBe("video");
    expect(R.fileCompareMode({ status: "running", media_kind: "audio", output_path: "/o.wav" })).toBe("");
  });

  test("debounce coalesces rapid calls into one trailing call", () => {
    const calls = [];
    let pending = null;
    const timers = { set: (f) => ((pending = f), 1), clear: () => (pending = null) };
    const d = R.debounce((v) => calls.push(v), 150, timers);
    d(1);
    d(2);
    d(3);
    pending();
    expect(calls).toEqual([3]);
  });
});
