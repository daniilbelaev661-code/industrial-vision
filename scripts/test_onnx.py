"""Standalone smoke test for the project's ONNX Runtime detector.

Usage: python scripts/test_onnx.py --source data/test.mp4
       python scripts/test_onnx.py --source 0
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import cv2



def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/yolov8n.onnx")
    parser.add_argument("--source", default="0", help="video path or camera index")
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    if not Path(args.model).is_file():
        raise SystemExit(f"Model not found: {args.model}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {source}")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Cannot read first frame")
    from src.inference.detector import Detector
    detector = Detector(args.model, confidence=0.25)
    for _ in range(3):
        detector.predict(frame)
    times = []
    detections = []
    for _ in range(max(1, args.runs)):
        start = time.perf_counter()
        detections = detector.predict(frame)
        times.append((time.perf_counter() - start) * 1000)
    avg = sum(times) / len(times)
    print(f"Detections: {len(detections)}")
    print(f"Average inference: {avg:.2f} ms ({1000.0 / avg:.2f} FPS)")
    print(f"Providers: {detector.session.get_providers()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
