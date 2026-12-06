# `ui` — Broadcast 2.3.0 Electron Desktop UI

Frameless dark desktop interface modeled on NVIDIA Broadcast 2.3.0, communicating with the Rust `nvb-daemon` over localhost HTTP + SSE API. If no daemon is already running (discovered via `daemon.json`), the UI spawns `nvb-daemon --host 127.0.0.1 --port 0` itself. Binary resolution order (`ui/daemon.js` `resolveDaemonBin`): `$NVB_DAEMON_BIN`, `<repo>/rust/target/release/nvb-daemon`, `<repo>/rust/target/debug/nvb-daemon`, then `nvb-daemon` on `PATH`. If none is found, build it first: `cd rust && cargo build --release` (or set `NVB_DAEMON_BIN`).

## Package Manager Policy (Bun Only)

This workspace strictly enforces **Bun** via `packageManager`, `engines`, `preinstall`, and `.npmrc` (`engine-strict=true`). Never use `npm`, `npx`, `yarn`, or `pnpm`.

```bash
cd ui
bun install
```

## Files

| File | Responsibility |
| --- | --- |
| `main.js` | Electron main process: discovers running daemon via `~/.config/nv-broadcast/daemon.json` (or spawns `nvb-daemon` via `daemon.js`), manages frameless `BrowserWindow`, IPC handlers, file picker, and single-instance lock |
| `daemon.js` | `resolveDaemonBin` / `daemonArgs`: locate the Rust `nvb-daemon` binary (env, release, debug, PATH) and build spawn args; unit-tested with Bun |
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
