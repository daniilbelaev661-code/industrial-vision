"""Трекинг людей и транспорта с помощью Ultralytics YOLO + ByteTrack."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from src.inference.types import Detection

logger = logging.getLogger(__name__)


class Tracker:
    """Один YOLO-инференс на кадр и общий ByteTrack для выбранных классов.

    Для стандартной COCO-модели используются классы:
      0 person, 2 car, 3 motorcycle, 5 bus, 7 truck.

    Поэтому люди и транспорт получают track_id в одном видеопотоке,
    без запуска отдельной YOLO-модели для автомобилей.
    """

    DEFAULT_CLASSES = [0, 2, 3, 5, 7]

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.3,
        classes: list[int] | None = None,
        tracker_config: str = "configs/custom_botsort.yaml",
        image_size: int = 480,
    ):
        self.model_path = str(model_path)
        self.confidence = float(confidence)
        self.classes = list(classes) if classes is not None else self.DEFAULT_CLASSES.copy()
        self.tracker_config = tracker_config
        self.image_size = int(image_size)
        logger.info(
            "Loading tracking model %s (classes=%s, tracker=%s)",
            self.model_path,
            self.classes,
            self.tracker_config,
        )
        self.model = YOLO(self.model_path, task="detect")

    def update(self, frame: np.ndarray) -> list[Detection]:
        """Обрабатывает один BGR-кадр и возвращает людей/машины с track_id."""
        results = self.model.track(
            source=frame,
            persist=True,
            conf=self.confidence,
            classes=self.classes,
            tracker=self.tracker_config,
            imgsz=self.image_size,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results:
            return detections

        result = results[0]
        if result.boxes is None:
            return detections

        names = result.names
        boxes = result.boxes
        # Batch tensor transfers avoid one GPU synchronization per scalar.
        xyxy = boxes.xyxy.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int, copy=False)
        confidences = boxes.conf.detach().cpu().numpy()
        track_ids = (
            boxes.id.detach().cpu().numpy().astype(int, copy=False)
            if boxes.id is not None
            else None
        )
        for index, (coords, cls_id, confidence) in enumerate(
            zip(xyxy, classes, confidences)
        ):
            x1, y1, x2, y2 = map(int, coords)
            cls_id = int(cls_id)
            track_id = int(track_ids[index]) if track_ids is not None else None
            class_name = names[cls_id]
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=str(class_name),
                    confidence=float(confidence),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    track_id=track_id,
                )
            )

        return detections
