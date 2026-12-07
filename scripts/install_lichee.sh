#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -m)" != "riscv64" ]]; then
  echo "ERROR: This installer is for Lichee Pi 4A (riscv64), detected: $(uname -m)" >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHON_VERSION="$($PYTHON_BIN -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$PYTHON_VERSION" != "3.11" ]]; then
  echo "ERROR: Official TH1520 wheel in this setup is CPython 3.11; found Python ${PYTHON_VERSION}." >&2
  echo "Use the documented RevyOS image with Python 3.11, or obtain a matching wheel." >&2
  exit 3
fi

sudo apt-get update
sudo apt-get install -y python3 python3-pip python3-tk python3-opencv python3-numpy \
  python3-pil python3-yaml python3-venv libgl1 libglib2.0-0 ffmpeg curl wget

$PYTHON_BIN -m pip install --break-system-packages --no-cache-dir \
  -r requirements-lichee.txt shl-python

WHEEL="/tmp/hhb_onnxruntime_th1520-2.6.0-cp311-cp311-linux_riscv64.whl"
wget -O "$WHEEL" \
  https://github.com/zhangwm-pt/onnxruntime/releases/download/riscv_whl_v2.6.0/hhb_onnxruntime_th1520-2.6.0-cp311-cp311-linux_riscv64.whl
$PYTHON_BIN -m pip install --break-system-packages --no-cache-dir "$WHEEL"
rm -f "$WHEEL"

# Sipeed documents copying the TH1520 SHL shared libraries into /usr/lib.
SHL_DIR="$($PYTHON_BIN -m shl --whereis th1520 2>/dev/null | tail -n 1 | tr -d '\r')" || true
if [[ -n "${SHL_DIR:-}" && -d "$SHL_DIR/lib" ]]; then
  sudo cp -n "$SHL_DIR"/lib/*.so* /usr/lib/ 2>/dev/null || true
  sudo ldconfig
else
  echo "WARNING: Could not locate SHL TH1520 libraries automatically. Check: python3 -m shl --whereis th1520"
fi

mkdir -p logs events
$PYTHON_BIN scripts/check_lichee_runtime.py
cat <<'MSG'

Installation finished.
Start the GUI from the project directory with:
  ./run_lichee.sh

If the desktop is not available, set DISPLAY to the active X11 display.
MSG
