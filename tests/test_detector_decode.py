"""Tests for YOLO ONNX output decoding; does not require ONNX Runtime."""
from __future__ import annotations
import numpy as np
from src.inference.detector import Detector


def _decoder():
    obj = Detector.__new__(Detector)
    obj.confidence = 0.25
    obj.nms_iou = 0.45
    obj.names = {0: "person", 1: "car"}
    return obj


def test_decode_yolov8_feature_first_output():
    # [1, 4 + classes, candidates], one person at center (320, 320).
    output = np.array([[[320.0], [320.0], [100.0], [200.0], [0.9], [0.1]]], dtype=np.float32)
    detections = _decoder()._decode(output, (640, 640, 3), 1.0, 0, 0)
    assert len(detections) == 1
    assert detections[0].class_name == "person"
    assert detections[0].bbox == (270, 220, 370, 420)


def test_decode_yolov8_candidate_first_output():
    # [1, candidates, 4 + classes]
    output = np.array([[[320.0, 320.0, 100.0, 200.0, 0.1, 0.95]]], dtype=np.float32)
    detections = _decoder()._decode(output, (640, 640, 3), 1.0, 0, 0)
    assert len(detections) == 1
    assert detections[0].class_name == "car"


def test_decode_restores_letterbox_coordinates():
    output = np.array([[[320.0], [320.0], [100.0], [100.0], [0.9], [0.1]]], dtype=np.float32)
    detections = _decoder()._decode(output, (320, 640, 3), 0.5, 0, 240)
    assert len(detections) == 1
    assert detections[0].bbox == (540, 60, 639, 260)
