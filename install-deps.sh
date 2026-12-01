#!/usr/bin/env bash
# Helper to install optional Linux dependencies for NVIDIA Broadcast (Linux)
# Usage:
#   ./install-deps.sh --fedora     # Install ffmpeg, pipewire, v4l2loopback, v4l-utils, RNNoise LADSPA via dnf
#   ./install-deps.sh --load-cam   # Load v4l2loopback virtual camera kernel module
#   ./install-deps.sh --models     # Download neural models + ONNX Runtime GPU libs (no Python needed)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

show_help() {
    cat <<EOF
NVIDIA Broadcast (Linux) Dependency Setup Helper

Options:
  --fedora     Install Fedora system packages (ffmpeg, pipewire, akmod-v4l2loopback, v4l-utils, RNNoise LADSPA)
  --load-cam   Load v4l2loopback module as "NVIDIA Broadcast Camera" (/dev/video10)
  --models     Download verified neural models and the ONNX Runtime GPU libraries via nvb-cli
  --all        Run --fedora, --load-cam, and --models
EOF
}

find_cli() {
    local c
    for c in "${SCRIPT_DIR}/rust/target/release/nvb-cli" "${SCRIPT_DIR}/rust/target/debug/nvb-cli"; do
        if [[ -x "${c}" ]]; then
            echo "${c}"
            return 0
        fi
    done
    return 1
}

install_fedora() {
    echo "==> Installing Fedora packages (requires RPM Fusion for v4l2loopback)..."
    if ! sudo dnf install -y ffmpeg-free pipewire pipewire-utils akmod-v4l2loopback v4l2loopback v4l-utils ladspa-noise-suppression-for-voice; then
        echo "Note: If akmod-v4l2loopback was not found, enable RPM Fusion Free first:"
        echo "  sudo dnf install https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-\$(rpm -E %fedora).noarch.rpm"
        return 1
    fi
}

load_cam() {
    echo "==> Loading v4l2loopback virtual camera (/dev/video10)..."
    sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="NVIDIA Broadcast Camera" exclusive_caps=1
    echo "Loaded! Verify with: ${SCRIPT_DIR}/nv-broadcast devices --all"
}

install_models() {
    local cli
    if ! cli="$(find_cli)"; then
        echo "nvb-cli not built yet. Build it first: (cd rust && cargo build --release)" >&2
        return 1
    fi
    echo "==> Downloading verified neural models and ONNX Runtime..."
    "${cli}" download-models --all --runtime
}

if [[ $# -eq 0 ]]; then
    show_help
    exit 0
fi

for arg in "$@"; do
    case "${arg}" in
        --fedora) install_fedora ;;
        --load-cam) load_cam ;;
        --models) install_models ;;
        --all) install_fedora && load_cam && install_models ;;
        -h|--help) show_help ;;
        *) echo "Unknown option: ${arg}"; show_help; exit 1 ;;
    esac
done
