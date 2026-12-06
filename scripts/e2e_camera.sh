#!/usr/bin/env bash
# Opt-in end-to-end camera test for the Rust daemon (never run in CI).
#
# This stops the live nv-broadcast.service, runs the worktree's release
# binaries (rust/target/release/) against the real webcam and the real
# /dev/video10 loopback with temp XDG dirs (real XDG_DATA_HOME is used
# read-only for models/ORT), then restarts the service via trap EXIT.
#
# Usage: scripts/e2e_camera.sh --i-understand-this-stops-the-service
set -euo pipefail

if [[ "${1:-}" != "--i-understand-this-stops-the-service" ]]; then
    echo "Refusing to run: this stops nv-broadcast.service while it tests." >&2
    echo "Usage: $0 --i-understand-this-stops-the-service" >&2
    exit 2
fi

# systemctl --user needs the real runtime dir (user bus), even though the
# test daemon below runs with a temp XDG_RUNTIME_DIR.
REAL_XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DAEMON_BIN="$ROOT/rust/target/release/nvb-daemon"
WORKER_BIN="$ROOT/rust/target/release/nvb-camera-worker"
TOKEN="e2e-camera-token"
IDLE_TIMEOUT_SEC=3
FAILURES=0
DAEMON_PID=""
BASE_URL=""
TMPROOT=""
READER_PID=""

cleanup_test_daemon() {
    if [[ -n "${READER_PID}" ]]; then
        kill "${READER_PID}" 2>/dev/null || true
        wait "${READER_PID}" 2>/dev/null || true
        READER_PID=""
    fi
    if [[ -n "${DAEMON_PID}" ]] && kill -0 "${DAEMON_PID}" 2>/dev/null; then
        kill "${DAEMON_PID}" 2>/dev/null || true
        for _ in $(seq 1 20); do
            kill -0 "${DAEMON_PID}" 2>/dev/null || break
            sleep 0.25
        done
        kill -9 "${DAEMON_PID}" 2>/dev/null || true
        wait "${DAEMON_PID}" 2>/dev/null || true
    fi
    DAEMON_PID=""
}

# The live service must come back even if a check fails or the script aborts.
trap 'cleanup_test_daemon; env XDG_RUNTIME_DIR="${REAL_XDG_RUNTIME_DIR}" systemctl --user start nv-broadcast' EXIT

pass() { echo "PASS $1"; }
fail() {
    echo "FAIL $1"
    FAILURES=$((FAILURES + 1))
}

now_s() { date +%s.%N; }
elapsed_since() { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.3f", b - a}'; }
# True while now < $1 (epoch seconds, float). Use this for poll deadlines;
# comparing negative elapsed strings is error-prone.
before_deadline() { awk -v d="$1" -v n="$(now_s)" 'BEGIN{exit !(n < d)}'; }

api_get() {
    curl -sS --max-time 10 -H "X-NVB-Token: ${TOKEN}" "${BASE_URL}$1" 2>/dev/null || true
}
api_post() {
    curl -sS --max-time 15 -X POST -H "X-NVB-Token: ${TOKEN}" -H 'Content-Type: application/json' \
        -d "$2" "${BASE_URL}$1" 2>/dev/null || true
}
state_fps() {
    local v
    v="$(api_get /api/state | jq -r '.telemetry.camera.fps // 0' 2>/dev/null || true)"
    [[ -n "${v}" ]] || v=0
    echo "${v}"
}
state_field() {
    api_get /api/state | jq -r "$1 // empty" 2>/dev/null || true
}

# First direct child of the test daemon that is the camera worker and whose
# cmdline contains $1 (stream|standby|hold). Prints nothing when absent.
worker_pid_for() {
    local want="$1" p comm cmd
    [[ -n "${DAEMON_PID}" ]] || return 0
    for p in $(pgrep -P "${DAEMON_PID}" 2>/dev/null || true); do
        [[ -r "/proc/${p}/comm" && -r "/proc/${p}/cmdline" ]] || continue
        comm="$(cat "/proc/${p}/comm" 2>/dev/null || true)"
        cmd="$(tr '\0' ' ' < "/proc/${p}/cmdline" 2>/dev/null || true)"
        # /proc comm is truncated to 15 chars ("nvb-camera-work"), so also
        # accept the full binary name at the start of the cmdline.
        if [[ ( "${comm}" == "nvb-camera-work" || "${cmd}" == nvb-camera-worker* ) && "${cmd}" == *"${want}"* ]]; then
            echo "${p}"
            return 0
        fi
    done
    return 0
}

pid_is_zombie() {
    local st
    [[ -r "/proc/$1/stat" ]] || return 1
    st="$(awk '{print $3}' "/proc/$1/stat" 2>/dev/null || echo Z)"
    [[ "${st}" == "Z" ]]
}

wait_pid_gone() {
    local pid="$1" deadline="$2" end
    end="$(awk -v a="$(now_s)" -v b="${deadline}" 'BEGIN{printf "%.3f", a + b}')"
    while [[ -d "/proc/${pid}" ]]; do
        if ! before_deadline "${end}"; then
            return 1
        fi
        sleep 0.2
    done
    return 0
}

start_daemon() {
    local label="$1" log deadline
    # Never leak a previous test daemon by overwriting its pid.
    cleanup_test_daemon
    log="${TMPROOT}/daemon-${label}.log"
    "${DAEMON_BIN}" --host 127.0.0.1 --port 0 --config "${NVB_CONFIG_PATH}" \
        --camera-standby --token "${TOKEN}" >"${log}" 2>&1 &
    DAEMON_PID=$!
    deadline="$(awk -v a="$(now_s)" 'BEGIN{printf "%.3f", a + 15}')"
    while :; do
        if grep -q '^READY ' "${log}" 2>/dev/null; then
            BASE_URL="$(awk '/^READY /{print $2; exit}' "${log}")"
            return 0
        fi
        kill -0 "${DAEMON_PID}" 2>/dev/null || return 1
        if ! before_deadline "${deadline}"; then
            return 1
        fi
        sleep 0.25
    done
}

# --- Preflight (before stopping anything) -----------------------------------
preflight_ok=1
for bin in "${DAEMON_BIN}" "${WORKER_BIN}"; do
    if [[ ! -x "${bin}" ]]; then
        echo "FAIL preflight missing executable ${bin} (run: cargo build --release in rust/)"
        preflight_ok=0
    fi
done
for tool in curl jq ffmpeg nvidia-smi; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "FAIL preflight missing tool ${tool}"
        preflight_ok=0
    fi
done
if [[ "${preflight_ok}" -ne 1 ]]; then
    FAILURES=$((FAILURES + 1))
    echo "RESULT FAIL preflight"
    exit 1
fi

TMPROOT="$(mktemp -d /tmp/nvb_e2e_camera.XXXXXX)"
mkdir -p "${TMPROOT}/runtime" "${TMPROOT}/config/nv-broadcast" "${TMPROOT}/snapshots"
chmod 700 "${TMPROOT}/runtime"
export XDG_RUNTIME_DIR="${TMPROOT}/runtime"
export XDG_CONFIG_HOME="${TMPROOT}/config"
export XDG_DATA_HOME="${XDG_DATA_HOME:-${HOME}/.local/share}"
export NVB_SNAPSHOT_DIR="${TMPROOT}/snapshots"
export NVB_CONFIG_PATH="${TMPROOT}/config/nv-broadcast/config.json"
export NVB_CAMERA_WORKER="${WORKER_BIN}"
cat >"${NVB_CONFIG_PATH}" <<'JSON'
{
  "segmentation_backend": "rvm_cuda",
  "camera": {
    "device": "auto",
    "output_device": "auto",
    "width": 1280,
    "height": 720,
    "fps": 30,
    "on_demand": true,
    "idle_timeout_sec": 3
  }
}
JSON
echo "INFO worktree=${ROOT} tmp=${TMPROOT} data_home=${XDG_DATA_HOME}"

env XDG_RUNTIME_DIR="${REAL_XDG_RUNTIME_DIR}" systemctl --user stop nv-broadcast
echo "INFO stopped nv-broadcast.service (trap will restart it: systemctl --user start nv-broadcast)"

# --- a. Daemon start + health ------------------------------------------------
if start_daemon 1; then
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 \
        -H "X-NVB-Token: ${TOKEN}" "${BASE_URL}/api/health" 2>/dev/null || true)"
    # Let the standby worker settle (writer negotiated) before manual start;
    # starting the camera during standby-worker startup races its writer.
    for _ in $(seq 1 12); do
        [[ "$(state_field '.telemetry.camera.standby_active')" == "true" ]] && break
        sleep 0.5
    done
    if [[ "${code}" == "200" ]]; then
        pass "a daemon-start base=${BASE_URL} health=200"
    else
        fail "a daemon-start health_code=${code:-none} base=${BASE_URL}"
    fi
else
    fail "a daemon-start daemon did not print READY (see ${TMPROOT}/daemon-1.log)"
fi

# --- b. Manual camera start: worker, fps, loopback frames, snapshot ---------
STREAM_PID=""
B_OK=0
if [[ -n "${BASE_URL}" ]]; then
    echo "INFO b start_resp=$(api_post /api/camera/start '{"preview_only":false}' | jq -c '{ok,message}' 2>/dev/null || true)"
    b_deadline="$(awk -v a="$(now_s)" 'BEGIN{printf "%.3f", a + 10}')"
    fps=0
    while before_deadline "${b_deadline}"; do
        STREAM_PID="$(worker_pid_for stream)"
        fps="$(state_fps)"
        if [[ -n "${STREAM_PID}" ]] && awk -v f="${fps}" 'BEGIN{exit !(f > 0)}'; then
            B_OK=1
            break
        fi
        sleep 0.5
    done
fi
ffmpeg_ok=0
if [[ -n "${STREAM_PID}" ]]; then
    if timeout 25 ffmpeg -hide_banner -loglevel error -f v4l2 -i /dev/video10 \
        -frames:v 30 -f null - >"${TMPROOT}/ffmpeg-read.log" 2>&1; then
        ffmpeg_ok=1
    fi
fi
snapshot_ok=0
snapshot_path=""
if [[ -n "${STREAM_PID}" ]]; then
    for _ in $(seq 1 10); do
        resp="$(api_post /api/camera/snapshot '{}')"
        ok="$(printf '%s' "${resp}" | jq -r '.ok // false' 2>/dev/null || true)"
        if [[ "${ok}" == "true" ]]; then
            snapshot_path="$(printf '%s' "${resp}" | jq -r '.path // empty' 2>/dev/null || true)"
            if [[ -n "${snapshot_path}" && -f "${snapshot_path}" ]] \
                && [[ "$(head -c 2 "${snapshot_path}" 2>/dev/null | od -An -tx1 | tr -d ' \n')" == "ffd8" ]]; then
                snapshot_ok=1
                break
            fi
        fi
        sleep 1
    done
fi
if [[ "${B_OK}" -eq 1 && "${ffmpeg_ok}" -eq 1 && "${snapshot_ok}" -eq 1 ]]; then
    pass "b manual-start worker=${STREAM_PID} fps=${fps} loopback_frames=30 snapshot=${snapshot_path}"
else
    fail "b manual-start worker=${STREAM_PID:-none} fps=${fps:-0} ffmpeg_ok=${ffmpeg_ok} snapshot_ok=${snapshot_ok} last_error=$(state_field '.telemetry.camera.last_error')"
    echo "--- daemon-1.log ---"
    cat "${TMPROOT}/daemon-1.log" 2>/dev/null || true
fi

# --- c. Stop: worker gone, no zombie, VRAM gone, daemon PSS <= 25 MB ---------
C_OK=0
pss_mb="unknown"
vram_state="unknown"
zombie_state="unknown"
if [[ -n "${BASE_URL}" && -n "${STREAM_PID}" ]]; then
    stop_t0="$(now_s)"
    api_post /api/camera/stop '{}' >/dev/null
    gone=0
    wait_pid_gone "${STREAM_PID}" 5 && gone=1
    sleep 3
    if [[ -r "/proc/${DAEMON_PID}/smaps_rollup" ]]; then
        pss_kb="$(awk '/^Pss:/{print $2; exit}' "/proc/${DAEMON_PID}/smaps_rollup")"
        pss_mb="$(awk -v k="${pss_kb}" 'BEGIN{printf "%.1f", k / 1024}')"
    fi
    if pid_is_zombie "${STREAM_PID}"; then
        zombie_state="zombie"
    elif [[ -d "/proc/${STREAM_PID}" ]]; then
        zombie_state="still-present"
    else
        zombie_state="gone"
    fi
    gpu_apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null || true)"
    if grep -qE "^${STREAM_PID}," <<< "${gpu_apps}"; then
        vram_state="still-present"
    else
        vram_state="absent"
    fi
    if [[ "${gone}" -eq 1 && "${zombie_state}" == "gone" && "${vram_state}" == "absent" ]] \
        && awk -v p="${pss_mb}" 'BEGIN{exit !(p <= 25.0)}' 2>/dev/null; then
        C_OK=1
    fi
    echo "INFO c stop_elapsed_s=$(elapsed_since "${stop_t0}" "$(now_s)")"
fi
if [[ "${C_OK}" -eq 1 ]]; then
    pass "c camera-stop-reclaim worker_gone zombie=${zombie_state} vram=${vram_state} daemon_pss_mb=${pss_mb}"
else
    fail "c camera-stop-reclaim zombie=${zombie_state} vram=${vram_state} daemon_pss_mb=${pss_mb}"
fi

# --- d. On-demand wake from standby, then idle exit ---------------------------
D_OK=0
wake_ms="unknown"
exit_after_ms="unknown"
if [[ -n "${BASE_URL}" ]]; then
    standby_pid=""
    for _ in $(seq 1 10); do
        if [[ "$(state_field '.telemetry.camera.standby_active')" == "true" ]]; then
            standby_pid="$(worker_pid_for standby)"
            [[ -n "${standby_pid}" ]] && break
        fi
        sleep 0.5
    done
    if [[ -n "${standby_pid}" ]]; then
        ffmpeg -hide_banner -loglevel error -f v4l2 -i /dev/video10 -f null - \
            >"${TMPROOT}/ffmpeg-reader.log" 2>&1 &
        READER_PID=$!
        wake_t0="$(now_s)"
        woken_pid=""
        wake_deadline="$(awk -v a="${wake_t0}" 'BEGIN{printf "%.3f", a + 15}')"
        while before_deadline "${wake_deadline}"; do
            candidate="$(worker_pid_for stream)"
            if [[ -n "${candidate}" && "${candidate}" != "${standby_pid}" ]]; then
                woken_pid="${candidate}"
                break
            fi
            sleep 0.25
        done
        wake_ms="$(awk -v a="${wake_t0}" -v b="$(now_s)" 'BEGIN{printf "%d", (b - a) * 1000}')"
        reader_stop_t0="$(now_s)"
        kill "${READER_PID}" 2>/dev/null || true
        wait "${READER_PID}" 2>/dev/null || true
        READER_PID=""
        exited=0
        if [[ -n "${woken_pid}" ]]; then
            exit_budget=$((IDLE_TIMEOUT_SEC + 5))
            wait_pid_gone "${woken_pid}" "${exit_budget}" && exited=1
        fi
        exit_after_ms="$(awk -v a="${reader_stop_t0}" -v b="$(now_s)" 'BEGIN{printf "%d", (b - a) * 1000}')"
        if [[ -n "${woken_pid}" && "${exited}" -eq 1 ]]; then
            D_OK=1
        fi
        echo "INFO d standby_pid=${standby_pid} woken_pid=${woken_pid:-none} wake_latency_ms=${wake_ms} exit_after_reader_ms=${exit_after_ms}"
    else
        echo "INFO d camera never reached standby"
    fi
fi
if [[ "${D_OK}" -eq 1 ]]; then
    pass "d on-demand-wake wake_latency_ms=${wake_ms} exit_after_reader_ms=${exit_after_ms} (debounce=${IDLE_TIMEOUT_SEC}s)"
else
    fail "d on-demand-wake wake_latency_ms=${wake_ms} exit_after_reader_ms=${exit_after_ms}"
fi

# --- e. Crash safety: kill -9 daemon, worker must die with it ----------------
E_OK=0
crash_pid=""
if [[ -n "${BASE_URL}" ]]; then
    api_post /api/camera/start '{"preview_only":false}' >/dev/null
    e_deadline="$(awk -v a="$(now_s)" 'BEGIN{printf "%.3f", a + 10}')"
    while before_deadline "${e_deadline}"; do
        crash_pid="$(worker_pid_for stream)"
        [[ -n "${crash_pid}" ]] && break
        sleep 0.5
    done
    if [[ -n "${DAEMON_PID}" ]]; then
        kill -9 "${DAEMON_PID}" 2>/dev/null || true
        wait "${DAEMON_PID}" 2>/dev/null || true
        DAEMON_PID=""
        if [[ -n "${crash_pid}" ]] && wait_pid_gone "${crash_pid}" 5; then
            E_OK=1
        fi
    fi
fi
if [[ "${E_OK}" -eq 1 ]]; then
    pass "e crash-safety worker=${crash_pid} gone_within_5s_after_kill9=1"
else
    fail "e crash-safety worker=${crash_pid:-none} gone_within_5s_after_kill9=0"
fi

# --- f. Effects smoke: background_blur on CUDA backend, fps >= 28 ------------
F_OK=0
max_fps=0
seg_backend="unknown"
if start_daemon 2; then
    for _ in $(seq 1 12); do
        [[ "$(state_field '.telemetry.camera.standby_active')" == "true" ]] && break
        sleep 0.5
    done
    api_post /api/effect '{"effect_id":"background_blur","enabled":true,"params":{"strength":0.7,"mode":"quality"}}' >/dev/null
    api_post /api/camera/start '{"preview_only":false}' >/dev/null
    f_deadline="$(awk -v a="$(now_s)" 'BEGIN{printf "%.3f", a + 20}')"
    while before_deadline "${f_deadline}"; do
        fps="$(state_fps)"
        seg_backend="$(state_field '.telemetry.camera.segmentation_backend')"
        if awk -v f="${fps}" -v m="${max_fps}" 'BEGIN{exit !(f > m)}'; then
            max_fps="${fps}"
        fi
        if awk -v f="${fps}" 'BEGIN{exit !(f >= 28)}'; then
            break
        fi
        sleep 0.5
    done
    if awk -v f="${max_fps}" 'BEGIN{exit !(f >= 28)}'; then
        F_OK=1
    fi
    F_LAST_ERROR="$(state_field '.telemetry.camera.last_error')"
    api_post /api/camera/stop '{}' >/dev/null
    cleanup_test_daemon
else
    echo "INFO f second daemon did not start (see ${TMPROOT}/daemon-2.log)"
fi
if [[ "${F_OK}" -eq 1 ]]; then
    pass "f effects-smoke background_blur seg=${seg_backend} max_fps=${max_fps}"
else
    fail "f effects-smoke background_blur seg=${seg_backend} max_fps=${max_fps} last_error=${F_LAST_ERROR:-}"
    echo "--- daemon-2.log ---"
    cat "${TMPROOT}/daemon-2.log" 2>/dev/null || true
fi

if [[ "${FAILURES}" -eq 0 ]]; then
    echo "RESULT PASS all camera e2e checks"
    exit 0
fi
echo "RESULT FAIL failures=${FAILURES}"
exit 1
