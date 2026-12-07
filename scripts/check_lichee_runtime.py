#!/usr/bin/env python3
"""Preflight checks for the Lichee Pi 4A runtime."""
from __future__ import annotations
import importlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
print("=== Industrial Vision / Lichee Pi 4A preflight ===")
print("Architecture:", platform.machine())
print("Python:", sys.version.split()[0])
if platform.machine() not in {"riscv64", "riscv64gc"}:
    print("WARNING: this is not a RISC-V host; the board-specific runtime cannot be verified here.")

missing = []
for module in ("cv2", "numpy", "yaml", "PIL", "customtkinter", "onnxruntime"):
    try:
        loaded = importlib.import_module(module)
        print(f"[OK] {module}: {getattr(loaded, '__version__', 'installed')}")
    except Exception as exc:
        missing.append(module)
        print(f"[MISSING] {module}: {exc}")

try:
    import onnxruntime as ort
    providers = ort.get_available_providers()
    print("ONNX Runtime providers:", providers)
    non_cpu = [p for p in providers if p != "CPUExecutionProvider"]
    if non_cpu:
        print("[OK] Non-CPU provider(s) detected:", non_cpu)
    else:
        print("[WARNING] Only CPUExecutionProvider is available; NPU acceleration is not active.")
except Exception:
    pass

models = ["yolov8n.onnx", "ppe_v2.onnx", "smoke_fire_detector.onnx", "spill_detector.onnx"]
for model in models:
    path = ROOT / "models" / model
    print(f"[{'OK' if path.is_file() else 'MISSING'}] {path.relative_to(ROOT)}")

print("Display:", __import__("os").environ.get("DISPLAY", "<not set>"))
print("Preflight complete. A successful provider listing does not by itself prove every model executes on the NPU.")
if missing:
    print("Missing required Python modules:", ", ".join(missing))
    raise SystemExit(1)
