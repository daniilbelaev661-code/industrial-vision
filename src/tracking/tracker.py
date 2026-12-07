"""Lightweight IoU tracker independent of Ultralytics/torch.

The detector is executed once per frame by ONNX Runtime. Track IDs are assigned
using class-aware IoU matching and remain stable while an object is visible.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from src.inference.detector import Detector
from src.inference.types import Detection

logger = logging.getLogger(__name__)


def _iou(a: Detection, b: Detection) -> float:
    x1, y1 = max(a.x1, b.x1), max(a.y1, b.y1)
    x2, y2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a.x2 - a.x1) * max(0, a.y2 - a.y1)
    area_b = max(0, b.x2 - b.x1) * max(0, b.y2 - b.y1)
    return inter / max(1.0, area_a + area_b - inter)


class Tracker:
    """YOLO ONNX detector + greedy class-aware IoU association."""

    DEFAULT_CLASSES = [0, 2, 3, 5, 7]

    def __init__(self, model_path: str | Path, confidence: float = 0.3,
                 classes: list[int] | None = None, tracker_config: str = "",
                 image_size: int = 480, class_names: dict | list | None = None,
                 max_age: int = 25, iou_threshold: float = 0.25):
        self.classes = set(classes if classes is not None else self.DEFAULT_CLASSES)
        self.detector = Detector(model_path, confidence, image_size, class_names)
        self.max_age = max(1, int(max_age))
        self.iou_threshold = float(iou_threshold)
        self.next_id = 1
        self.tracks: dict[int, tuple[Detection, int]] = {}
        logger.info("IoU tracker ready for classes=%s", sorted(self.classes))

    def update(self, frame: np.ndarray) -> list[Detection]:
        detections = [d for d in self.detector.predict(frame) if d.class_id in self.classes]
        candidates = []
        for det_index, det in enumerate(detections):
            for track_id, (previous, missed) in self.tracks.items():
                if previous.class_id != det.class_id:
                    continue
                score = _iou(det, previous)
                if score >= self.iou_threshold:
                    candidates.append((score, det_index, track_id))
        candidates.sort(reverse=True)
        matched_dets: set[int] = set()
        matched_tracks: set[int] = set()
        assigned: dict[int, int] = {}
        for score, det_index, track_id in candidates:
            if det_index in matched_dets or track_id in matched_tracks:
                continue
            matched_dets.add(det_index)
            matched_tracks.add(track_id)
            assigned[det_index] = track_id

        new_tracks: dict[int, tuple[Detection, int]] = {}
        for index, det in enumerate(detections):
            track_id = assigned.get(index)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
            det.track_id = track_id
            new_tracks[track_id] = (det, 0)

        for track_id, (previous, missed) in self.tracks.items():
            if track_id not in matched_tracks and missed + 1 <= self.max_age:
                new_tracks[track_id] = (previous, missed + 1)
        self.tracks = new_tracks
        return detections
