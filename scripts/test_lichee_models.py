#!/usr/bin/env python3
"""Load and execute every model configured for the GUI on the current host."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.inference.detector import Detector


def main() -> int:
    config = load_config(str(ROOT / "configs" / "configuration.yaml"))
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    failures = []
    for key in ("person_tracker", "ppe_detector", "smoke_fire_detector", "spill_detector"):
        cfg = config["models"][key]
        try:
            detector = Detector(cfg["path"], cfg.get("confidence", 0.5), cfg.get("imgsz", 480), cfg.get("class_names"))
            detections = detector.predict(frame)
            print(f"[OK] {key}: {len(detections)} detections; providers={detector.session.get_providers()}")
        except Exception as exc:
            failures.append((key, str(exc)))
            print(f"[FAIL] {key}: {exc}")
    if failures:
        print("\nOne or more models could not be loaded/executed:")
        for key, error in failures:
            print(f" - {key}: {error}")
        return 1
    print("\nAll GUI ONNX models loaded and completed a dummy-frame inference.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
