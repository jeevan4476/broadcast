"use strict";

const fs = require("fs");
const path = require("path");

function isExecutable(filePath) {
  if (!filePath) return false;
  try {
    fs.accessSync(filePath, fs.constants.X_OK);
    return fs.statSync(filePath).isFile();
  } catch (_) {
    return false;
  }
}

function resolveDaemonBin({ root, env = process.env } = {}) {
  const repoRoot = root || path.resolve(__dirname, "..");
  const candidates = [];
  if (env && env.NVB_DAEMON_BIN) candidates.push(env.NVB_DAEMON_BIN);
  candidates.push(path.join(repoRoot, "rust", "target", "release", "nvb-daemon"));
  candidates.push(path.join(repoRoot, "rust", "target", "debug", "nvb-daemon"));
  for (const cand of candidates) {
    if (isExecutable(cand)) return cand;
  }
  const pathEnv = (env && env.PATH) || "";
  for (const dir of pathEnv.split(path.delimiter)) {
    if (!dir) continue;
    const cand = path.join(dir, "nvb-daemon");
    if (isExecutable(cand)) return cand;
  }
  return null;
}

const DAEMON_NOT_FOUND_MESSAGE =
  "nvb-daemon not found. Build the Rust daemon with `cargo build --release` in the `rust/` directory, or set NVB_DAEMON_BIN to its path.";

function daemonArgs(env = process.env) {
  const args = ["--host", "127.0.0.1", "--port", "0", "--daemon-file"];
  const configPath = env && env.NVB_CONFIG_PATH;
  if (configPath) args.push("--config", configPath);
  return args;
}

module.exports = { resolveDaemonBin, isExecutable, daemonArgs, DAEMON_NOT_FOUND_MESSAGE };
