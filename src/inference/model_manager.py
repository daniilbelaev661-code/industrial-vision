"""Lazy model manager for ONNX Runtime inference."""
from __future__ import annotations

import logging
from typing import Any

from src.inference.detector import Detector
from src.tracking.tracker import Tracker

logger = logging.getLogger(__name__)


class ModelManager:
    def __init__(self, config: dict):
        self.config = config
        self._models: dict[str, Any] = {}

    def get_detector(self, model_key: str) -> Detector:
        if model_key not in self._models:
            cfg = self.config["models"][model_key]
            self._models[model_key] = Detector(
                model_path=cfg["path"], confidence=cfg.get("confidence", 0.5),
                image_size=cfg.get("imgsz", 480), class_names=cfg.get("class_names"),
            )
        return self._models[model_key]

    def get_tracker(self, model_key: str) -> Tracker:
        if model_key not in self._models:
            cfg = self.config["models"][model_key]
            self._models[model_key] = Tracker(
                model_path=cfg["path"], confidence=cfg.get("confidence", 0.3),
                classes=cfg.get("classes"), tracker_config=cfg.get("tracker", ""),
                image_size=cfg.get("imgsz", 480), class_names=cfg.get("class_names"),
                max_age=cfg.get("max_age", 25), iou_threshold=cfg.get("iou_threshold", 0.25),
            )
        return self._models[model_key]
