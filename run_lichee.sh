#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 scripts/check_lichee_runtime.py
exec python3 scripts/gui_app.py
