"""ONNX Runtime detector for YOLOv8/YOLOv5-style detection exports.

Uses the best available ONNX Runtime Execution Provider (TH1520/SHL when
installed, CPU otherwise). Does not depend on Ultralytics or PyTorch.
"""
from __future__ import annotations

import ast
import json
import logging
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from .types import Detection

logger = logging.getLogger(__name__)

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def _providers(ort) -> list[str]:
    available = ort.get_available_providers()
    requested = os.getenv("IV_ORT_PROVIDER", "auto").strip()
    if requested.lower() not in {"", "auto", "default"}:
        if requested in available:
            return [requested, "CPUExecutionProvider"] if requested != "CPUExecutionProvider" else [requested]
        logger.warning("Requested ORT provider %s is unavailable; available=%s", requested, available)
    preferred = ("THeadExecutionProvider", "TH1520ExecutionProvider", "SHLExecutionProvider")
    for provider in preferred:
        if provider in available:
            return [provider, "CPUExecutionProvider"]
    accelerators = [p for p in available if p != "CPUExecutionProvider"]
    return accelerators + ["CPUExecutionProvider"] if accelerators else ["CPUExecutionProvider"]


class Detector:
    """Runs one ONNX detection model and returns project Detection objects."""

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.5,
        image_size: int = 480,
        class_names: dict | list | None = None,
        nms_iou: float = 0.45,
    ):
        self.model_path = str(model_path)
        self.confidence = float(confidence)
        self.image_size = int(image_size)
        self.nms_iou = float(nms_iou)
        path = Path(self.model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is not installed. Install the platform-specific ONNX Runtime package."
            ) from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(os.getenv("IV_ORT_THREADS", "4")))
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = _providers(ort)
        logger.info("Loading ONNX model %s; providers=%s", path, providers)
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        self.input = self.session.get_inputs()[0]
        self.output_names = [out.name for out in self.session.get_outputs()]
        shape = self.input.shape
        self.input_height = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else self.image_size
        self.input_width = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else self.image_size
        self.names = self._load_names(class_names)
        logger.info(
            "Model ready: input=%s (%dx%d), outputs=%s, active providers=%s",
            self.input.name, self.input_width, self.input_height,
            self.output_names, self.session.get_providers(),
        )

    def _load_names(self, configured: dict | list | None):
        if configured is not None:
            if isinstance(configured, list):
                return {i: str(v) for i, v in enumerate(configured)}
            return {int(k): str(v) for k, v in configured.items()}
        metadata = self.session.get_modelmeta().custom_metadata_map or {}
        raw = metadata.get("names")
        if raw:
            try:
                value = json.loads(raw)
            except Exception:
                try:
                    value = ast.literal_eval(raw)
                except Exception:
                    value = None
            if isinstance(value, dict):
                return {int(k): str(v) for k, v in value.items()}
            if isinstance(value, list):
                return {i: str(v) for i, v in enumerate(value)}
        return {i: name for i, name in enumerate(COCO_NAMES)}

    @staticmethod
    def _letterbox(frame: np.ndarray, size: tuple[int, int]):
        target_w, target_h = size
        h, w = frame.shape[:2]
        ratio = min(target_w / w, target_h / h)
        new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w, pad_h = target_w - new_w, target_h - new_h
        left, top = int(round(pad_w / 2 - 0.1)), int(round(pad_h / 2 - 0.1))
        right, bottom = pad_w - left, pad_h - top
        canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None]
        return np.ascontiguousarray(tensor), ratio, left, top

    def _decode(self, output: np.ndarray, frame_shape, ratio: float, pad_x: int, pad_y: int) -> list[Detection]:
        pred = np.asarray(output)
        while pred.ndim > 2 and pred.shape[0] == 1:
            pred = pred[0]
        if pred.ndim != 2:
            raise RuntimeError(f"Unsupported YOLO output shape: {output.shape}")
        # YOLOv8: [4+classes, candidates] or [candidates, 4+classes].
        feature_axis_first = 5 <= pred.shape[0] <= 512
        feature_axis_second = 5 <= pred.shape[1] <= 512
        if feature_axis_first and (not feature_axis_second or pred.shape[0] < pred.shape[1]):
            pred = pred.T
        if pred.shape[1] < 5:
            raise RuntimeError(f"Unsupported YOLO output layout: {output.shape}")

        # YOLOv5 exports include objectness at index 4; YOLOv8 exports do not.
        is_yolov5 = pred.shape[1] == 85
        if is_yolov5:
            scores = pred[:, 5:] * pred[:, 4:5]
            class_ids = np.argmax(scores, axis=1)
            confidences = scores[np.arange(len(scores)), class_ids]
        else:
            scores = pred[:, 4:]
            class_ids = np.argmax(scores, axis=1)
            confidences = scores[np.arange(len(scores)), class_ids]

        valid = confidences >= self.confidence
        if not np.any(valid):
            return []
        rows = pred[valid]
        class_ids = class_ids[valid]
        confidences = confidences[valid]
        boxes = rows[:, :4].copy()
        # YOLO detection head emits center-x, center-y, width, height.
        boxes[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        boxes[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        boxes[:, 2] = boxes[:, 0] + rows[:, 2]
        boxes[:, 3] = boxes[:, 1] + rows[:, 3]
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / ratio
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / ratio
        h, w = frame_shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)

        results: list[Detection] = []
        for class_id in np.unique(class_ids):
            idx = np.where(class_ids == class_id)[0]
            b = boxes[idx]
            xywh = np.column_stack((b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])).tolist()
            keep = cv2.dnn.NMSBoxes(xywh, confidences[idx].astype(float).tolist(), self.confidence, self.nms_iou)
            if len(keep) == 0:
                continue
            for local_index in np.asarray(keep).reshape(-1):
                x1, y1, x2, y2 = boxes[idx[local_index]].astype(int)
                cid = int(class_id)
                name = self.names.get(cid, str(cid))
                results.append(Detection(cid, name, float(confidences[idx[local_index]]), int(x1), int(y1), int(x2), int(y2)))
        return results

    def predict(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []
        tensor, ratio, pad_x, pad_y = self._letterbox(frame, (self.input_width, self.input_height))
        outputs = self.session.run(self.output_names, {self.input.name: tensor})
        # Standard Ultralytics ONNX detection export has one output tensor.
        return self._decode(outputs[0], frame.shape, ratio, pad_x, pad_y)

    def predict_batch(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        # Sequential execution is deliberate: the Lichee NPU session is generally
        # configured for batch=1 and this avoids allocating large batch tensors.
        return [self.predict(frame) for frame in frames]
