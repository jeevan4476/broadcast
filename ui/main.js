"use strict";

const { app, BrowserWindow, ipcMain, dialog, shell, clipboard, Menu, Tray, nativeImage } = require("electron");
const { spawn } = require("child_process");
const http = require("http");
const os = require("os");
const path = require("path");
const fs = require("fs");
const { loadUiPrefs, saveUiPrefs, parseCliArgs, createTrayController } = require("./tray");
const { resolveDaemonBin, daemonArgs, DAEMON_NOT_FOUND_MESSAGE } = require("./daemon");
const {
  parseSmokeMode,
  formatSmokeOk,
  formatSmokeFail,
  formatSmokeOrigin,
  formatReconnectOk,
} = require("./smoke");

let smokeMode = null;
try {
  smokeMode = parseSmokeMode(process.env.NVB_UI_SMOKE);
} catch (err) {
  console.log(formatSmokeFail(err));
  process.exit(1);
}
let smokeLoaded = false;
let smokeRendererReady = false;
let smokeOrigin = "";
let smokeDone = false;
let smokeTimer = null;

function maybeSmokeOk() {
  if (smokeMode !== "smoke" || smokeDone || !smokeLoaded || !smokeRendererReady) return;
  smokeDone = true;
  if (smokeTimer) clearTimeout(smokeTimer);
  console.log(formatSmokeOk(backendInfo.url));
  if (smokeOrigin) console.log(formatSmokeOrigin(smokeOrigin));
  isQuitting = true;
  app.quit();
}

function smokeFail(reason) {
  if (smokeDone) return;
  smokeDone = true;
  if (smokeTimer) clearTimeout(smokeTimer);
  console.log(formatSmokeFail(reason));
  process.exitCode = 1;
  isQuitting = true;
  app.quit();
}

const NVB_ROOT = path.resolve(__dirname, "..");
let mainWin = null;
let backendProc = null;
let backendChildExited = false;
let attachedToDaemon = false;
let backendInfo = { url: "", token: "" };
let initialTab = "mic";
let isQuitting = false;
let trayController = null;
let uiPrefs = loadUiPrefs();

const cliArgs = parseCliArgs(process.argv);
if (cliArgs.tab) {
  initialTab = cliArgs.tab;
}
if (process.env.NVB_INITIAL_TAB) {
  initialTab = process.env.NVB_INITIAL_TAB;
}
const startMinimizedFlag = cliArgs.minimized;

const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.quit();
}

function startBackend() {
  return new Promise((resolve, reject) => {
    const daemonBin = resolveDaemonBin({ root: NVB_ROOT });
    if (!daemonBin) {
      reject(new Error(DAEMON_NOT_FOUND_MESSAGE));
      return;
    }
    const args = daemonArgs(process.env);
    const env = { ...process.env };
    delete env.PYTHONPATH;
    delete env.PYTHONUNBUFFERED;

    const proc = spawn(daemonBin, args, { env, stdio: ["ignore", "pipe", "pipe"] });
    backendProc = proc;
    backendChildExited = false;
    let stdoutBuf = "";
    let stderrBuf = "";
    let resolved = false;

    const timer = setTimeout(() => {
      if (!resolved) {
        resolved = true;
        reject(new Error(`Backend startup timed out. stderr: ${stderrBuf}`));
      }
    }, 15000);

    proc.stdout.on("data", (chunk) => {
      stdoutBuf += chunk.toString("utf8");
      const nl = stdoutBuf.indexOf("\n");
      if (nl !== -1 && !resolved) {
        const line = stdoutBuf.slice(0, nl).trim();
        const m = line.match(/^READY\s+(http:\/\/\S+)\s+(\S+)$/);
        if (m) {
          resolved = true;
          clearTimeout(timer);
          backendInfo = { url: m[1], token: m[2] };
          resolve(backendInfo);
        }
      }
    });

    proc.stderr.on("data", (chunk) => {
      stderrBuf += chunk.toString("utf8");
    });

    proc.on("exit", (code) => {
      backendChildExited = true;
      if (backendProc === proc) backendProc = null;
      if (!resolved) {
        resolved = true;
        clearTimeout(timer);
        const err = new Error(`Backend exited early (${code}): ${stderrBuf}`);
        err.exitCode = code;
        reject(err);
      }
    });
  });
}

function daemonHealth(info) {
  return new Promise((resolve) => {
    if (!info || !info.url || !info.token) return resolve(false);
    const req = http.get(
      `${info.url}/api/health`,
      { headers: { "X-NVB-Token": info.token }, timeout: 1200 },
      (res) => {
        res.resume();
        resolve(res.statusCode === 200);
      }
    );
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function tryAttachExistingDaemon() {
  const xdg = process.env.XDG_CONFIG_HOME || path.join(os.homedir(), ".config");
  const stateFile = path.join(xdg, "nv-broadcast", "daemon.json");
  if (!fs.existsSync(stateFile)) return null;
  let info;
  try {
    info = JSON.parse(fs.readFileSync(stateFile, "utf8"));
  } catch (_) {
    return null;
  }
  if (!info || !info.url || !info.token) return null;
  const healthy = await daemonHealth(info);
  return healthy ? { url: info.url, token: info.token } : null;
}

async function reconnectDaemon() {
  if (attachedToDaemon) {
    const existing = await tryAttachExistingDaemon();
    if (existing) {
      backendInfo = existing;
      return { ...existing };
    }
    return null;
  }
  if (backendProc && !backendChildExited) {
    if (await daemonHealth(backendInfo)) {
      return { ...backendInfo };
    }
    try {
      backendProc.kill("SIGTERM");
    } catch (_) {
      // ignore
    }
    backendProc = null;
    backendChildExited = true;
  }
  try {
    const info = await startBackend();
    return { ...info };
  } catch (_) {
    const existing = await tryAttachExistingDaemon();
    if (existing) {
      backendInfo = existing;
      attachedToDaemon = true;
      backendProc = null;
      return { ...existing };
    }
    return null;
  }
}

function stopBackend() {
  if (attachedToDaemon) return; // Leave background systemd daemon alive for Discord/Meet!
  if (backendProc && !backendProc.killed) {
    try {
      backendProc.kill("SIGTERM");
    } catch (_) {
      // ignore
    }
    backendProc = null;
  }
}

function shouldHideOnClose() {
  return Boolean(!isQuitting && uiPrefs.minimizeToTray && trayController && trayController.isAvailable());
}

function showMainWindow() {
  if (!mainWin || mainWin.isDestroyed()) {
    createWindow({ show: true });
    return;
  }
  if (mainWin.isMinimized()) mainWin.restore();
  mainWin.show();
  mainWin.focus();
  trayController?.rebuildMenu();
}

function sendSwitchTab(tab) {
  if (!tab || !mainWin || mainWin.isDestroyed()) return;
  if (mainWin.webContents.isLoading()) {
    mainWin.webContents.once("did-finish-load", () => {
      if (mainWin && !mainWin.isDestroyed()) {
        mainWin.webContents.send("nvb:switch-tab", tab);
      }
    });
  } else {
    mainWin.webContents.send("nvb:switch-tab", tab);
  }
}

function createWindow({ show = true } = {}) {
  Menu.setApplicationMenu(null);
  mainWin = new BrowserWindow({
    width: 1280,
    height: 780,
    minWidth: 960,
    minHeight: 640,
    backgroundColor: "#191919",
    frame: false,
    roundedCorners: false,
    show: Boolean(show),
    title: "NVIDIA Broadcast",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  if (smokeMode === "smoke") {
    mainWin.webContents.on("did-finish-load", () => {
      smokeLoaded = true;
      maybeSmokeOk();
    });
    mainWin.webContents.on("did-fail-load", (_ev, _code, desc) => {
      smokeFail(new Error(`did-fail-load: ${desc || "unknown"}`));
    });
  }

  mainWin.loadFile(path.join(__dirname, "index.html"));
  mainWin.on("close", (e) => {
    if (shouldHideOnClose()) {
      e.preventDefault();
      mainWin.hide();
      trayController?.rebuildMenu();
    }
  });
  mainWin.on("show", () => trayController?.rebuildMenu());
  mainWin.on("hide", () => trayController?.rebuildMenu());
  mainWin.on("minimize", () => trayController?.rebuildMenu());
  mainWin.on("restore", () => trayController?.rebuildMenu());
  mainWin.on("closed", () => {
    mainWin = null;
    trayController?.rebuildMenu();
  });
}

ipcMain.handle("nvb:get-bootstrap", () => ({
  url: backendInfo.url,
  token: backendInfo.token,
  initialTab,
  smoke: smokeMode,
}));

ipcMain.handle("nvb:smoke-ready", (_ev, info) => {
  smokeRendererReady = true;
  smokeOrigin = info && info.origin ? String(info.origin) : "";
  maybeSmokeOk();
  return true;
});

ipcMain.handle("nvb:reconnect-daemon", async () => {
  try {
    return await reconnectDaemon();
  } catch (_) {
    return null;
  }
});

ipcMain.handle("nvb:smoke-reconnected", (_ev, info) => {
  if (smokeMode === "reconnect" && !smokeDone) {
    smokeDone = true;
    if (smokeTimer) clearTimeout(smokeTimer);
    console.log(formatReconnectOk(info && info.url ? info.url : backendInfo.url));
    isQuitting = true;
    app.quit();
  }
  return true;
});

ipcMain.handle("nvb:window-control", (_ev, action) => {
  if (!mainWin || mainWin.isDestroyed()) return false;
  if (action === "minimize") mainWin.minimize();
  else if (action === "maximize") {
    if (mainWin.isMaximized()) mainWin.unmaximize();
    else mainWin.maximize();
  } else if (action === "close") {
    if (shouldHideOnClose()) {
      mainWin.hide();
      trayController?.rebuildMenu();
    } else {
      mainWin.close();
    }
  }
  return true;
});

ipcMain.handle("nvb:get-ui-prefs", () => ({ ...uiPrefs }));

ipcMain.handle("nvb:set-ui-prefs", (_ev, patch) => {
  uiPrefs = saveUiPrefs(patch || {}, { currentPrefs: uiPrefs });
  trayController?.rebuildMenu();
  return { ...uiPrefs };
});

ipcMain.handle("nvb:pick-image", async () => {
  if (!mainWin) return "";
  const res = await dialog.showOpenDialog(mainWin, {
    title: "Select Background Image",
    properties: ["openFile"],
    filters: [{ name: "Images", extensions: ["png", "jpg", "jpeg", "webp", "bmp"] }],
  });
  return res.canceled || !res.filePaths.length ? "" : res.filePaths[0];
});

ipcMain.handle("nvb:pick-media-file", async () => {
  if (!mainWin) return "";
  const res = await dialog.showOpenDialog(mainWin, {
    title: "Select Audio or Video File",
    properties: ["openFile"],
    filters: [
      {
        name: "Audio & Video",
        extensions: ["wav", "mp3", "m4a", "flac", "ogg", "aac", "mp4", "mkv", "webm", "mov", "avi"],
      },
    ],
  });
  return res.canceled || !res.filePaths.length ? "" : res.filePaths[0];
});

ipcMain.handle("nvb:reveal-path", (_ev, targetPath) => {
  if (targetPath && fs.existsSync(targetPath)) {
    shell.showItemInFolder(targetPath);
    return true;
  }
  return false;
});

ipcMain.handle("nvb:copy-text", async (_ev, text) => {
  await clipboard.writeText(String(text || ""));
  return true;
});

if (gotSingleInstanceLock) {
  app.on("second-instance", (_event, argv) => {
    const parsed = parseCliArgs(argv);
    if (parsed.tab) {
      initialTab = parsed.tab;
    }
    showMainWindow();
    if (parsed.tab) {
      sendSwitchTab(parsed.tab);
    }
  });

  app.whenReady().then(async () => {
    try {
      const existing = await tryAttachExistingDaemon();
      if (existing) {
        backendInfo = existing;
        attachedToDaemon = true;
      } else {
        try {
          await startBackend();
        } catch (err) {
          if (err && err.exitCode === 75) {
            const attached = await tryAttachExistingDaemon();
            if (!attached) throw err;
            backendInfo = attached;
            attachedToDaemon = true;
            backendProc = null;
          } else {
            throw err;
          }
        }
      }

      trayController = createTrayController({
        Tray,
        Menu,
        nativeImage,
        getWindow: () => mainWin,
        getBackendInfo: () => backendInfo,
        getPrefs: () => uiPrefs,
        updatePrefs: (patch) => {
          uiPrefs = saveUiPrefs(patch || {}, { currentPrefs: uiPrefs });
          return uiPrefs;
        },
        onQuit: () => {
          isQuitting = true;
          app.quit();
        },
        pollIntervalMs: 5000,
      });

      const trayReady = trayController.init();
      const startHidden = Boolean((startMinimizedFlag || uiPrefs.startMinimized) && trayReady);
      createWindow({ show: !startHidden });
      trayController.rebuildMenu();
      if (smokeMode === "smoke") {
        smokeTimer = setTimeout(
          () => smokeFail(new Error("timeout waiting for renderer boot and /api/state")),
          30000
        );
      } else if (smokeMode === "reconnect") {
        smokeTimer = setTimeout(
          () => smokeFail(new Error("timeout waiting for daemon reconnect")),
          90000
        );
      }
    } catch (err) {
      if (smokeMode) {
        smokeFail(err);
        return;
      }
      console.error("Failed to start NVIDIA Broadcast backend:", err);
      try {
        dialog.showErrorBox("NVIDIA Broadcast backend not found", String(err && err.message ? err.message : err));
      } catch (_) {
        // ignore dialog failures (headless)
      }
      isQuitting = true;
      app.quit();
    }
  });

  app.on("before-quit", () => {
    isQuitting = true;
    trayController?.destroy();
    stopBackend();
  });

  app.on("window-all-closed", () => {
    if (isQuitting || !trayController || !trayController.isAvailable()) {
      stopBackend();
      app.quit();
    }
  });
}
