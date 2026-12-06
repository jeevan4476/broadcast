# `ui` — Broadcast 2.3.0 Electron Desktop UI

Frameless dark desktop interface modeled on NVIDIA Broadcast 2.3.0, communicating with the Rust `nvb-daemon` over localhost HTTP + SSE API. If no daemon is already running (discovered via `daemon.json`), the UI spawns `nvb-daemon --host 127.0.0.1 --port 0 --daemon-file` itself, so the spawned daemon is discoverable by the CLI and other UI instances. If the daemon restarts (new port/token), the renderer reconnects automatically: after SSE/fetch failures or a 401 it enters a "Reconnecting…" state and retries with backoff through the main process, which re-reads `daemon.json` (when attached to a service daemon) or respawns its own daemon (when the child it spawned exited; a child exiting 75 — another daemon already holds the single-daemon lock — attaches to that daemon instead). Binary resolution order (`ui/daemon.js` `resolveDaemonBin`): `$NVB_DAEMON_BIN`, `<repo>/rust/target/release/nvb-daemon`, `<repo>/rust/target/debug/nvb-daemon`, then `nvb-daemon` on `PATH`. If none is found, build it first: `cd rust && cargo build --release` (or set `NVB_DAEMON_BIN`).

## Package Manager Policy (Bun Only)

This workspace strictly enforces **Bun** via `packageManager`, `engines`, `preinstall`, and `.npmrc` (`engine-strict=true`). Never use `npm`, `npx`, `yarn`, or `pnpm`.

```bash
cd ui
bun install
```

## Files

| File | Responsibility |
| --- | --- |
| `main.js` | Electron main process: discovers running daemon via `~/.config/nv-broadcast/daemon.json` (or spawns `nvb-daemon` via `daemon.js`), manages frameless `BrowserWindow`, IPC handlers, file picker, and single-instance lock; also services renderer reconnect requests (`nvb:reconnect-daemon`) |
| `daemon.js` | `resolveDaemonBin` / `daemonArgs`: locate the Rust `nvb-daemon` binary (env, release, debug, PATH) and build spawn args (including `--daemon-file`); unit-tested with Bun |
| `smoke.js` | Pure `NVB_UI_SMOKE` headless-smoke helpers: mode parsing (`1`/`true` → `smoke`, `reconnect` → reconnect proof) and `UI_SMOKE_OK`/`UI_SMOKE_FAIL`/`UI_RECONNECT_OK` line formatting; unit-tested with Bun |
| `reconnect.js` | Pure renderer reconnect decision logic (UMD `NvbReconnect`): 0.5s→5s backoff schedule, 401-vs-network classification, single-flight retry loop; unit-tested with Bun |
| `tray.js` | System tray icon generator (32x32 RGBA PNG), quick-toggle tray menu, and atomic UI preferences (`~/.config/nv-broadcast/ui-prefs.json` for `minimizeToTray` and `startMinimized`) |
| `preload.js` | Context-isolated IPC bridge (`window.nvBroadcast` / `window.nvb`) |
| `index.html` & `styles.css` | Broadcast 2.3.0 dark layout (62px icon rail, Mic / Speakers / Camera / Files / Settings tabs) |
| `renderer.js` | Frontend controller binding sliders/toggles to `/api/effect`, rendering live 15-pill audio meters, waveform preview, camera stage, and Files tab progress from `/api/events` SSE |

## Running & Testing

```bash
# Launch from repository root
./nv-broadcast gui

# Run Bun unit tests & syntax checks from repository root
bun test ./tests/*.test.js
```

The UI runs Electron 45 (`electron@^45`); since Electron 42 the binary downloads itself on first launch rather than in a postinstall script. Headless smoke checks (used in CI-style verification against a temp daemon with temp `XDG_*` dirs and a separate `--user-data-dir`):

```bash
# Prints UI_SMOKE_OK <daemon-url> and quits once the renderer has booted and /api/state succeeded
NVB_UI_SMOKE=1 NVB_DAEMON_BIN=<repo>/rust/target/release/nvb-daemon bunx electron --user-data-dir=<tmp-profile> .

# Prints UI_RECONNECT_OK <new-daemon-url> after the daemon is killed and restarted with a new port/token
NVB_UI_SMOKE=reconnect bunx electron --user-data-dir=<tmp-profile> .
```

On any smoke error the UI prints `UI_SMOKE_FAIL <reason>` and exits 1. Smoke mode does not change normal behaviour.
