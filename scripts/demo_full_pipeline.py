"""Full pipeline: people + appearance Re-ID + vehicles + safety analytics."""
from __future__ import annotations

import sys
from pathlib import Path

# Allow both `python scripts/demo_full_pipeline.py` and `python -m scripts.demo_full_pipeline`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from src.capture.fps import FPSMeter
from src.inference.model_manager import ModelManager
from src.capture.video_capture import VideoSource
from src.config import load_config
from src.events.event_engine import EventEngine
from src.events.evidence import EvidenceManager
from src.logging.setup import setup_logging
from src.tracking.reid import PersonReID

SPILL_SKIP = 5
FIRE_SKIP = 3
EVENT_SKIP = 5


def _camera_source(value):
    """Convert numeric camera values from YAML/.env strings to integer indices."""
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return value


def main() -> int:
    config = load_config()
    log_cfg = config["logging"]
    setup_logging(log_cfg["dir"], log_cfg["level"], log_cfg["max_bytes"], log_cfg["backup_count"])

    video_path = _camera_source(config["camera"]["source"])
    manager = ModelManager(config)

    person_tracker = manager.get_tracker("person_tracker")
    ppe_detector = manager.get_detector("ppe_detector")
    sf_detector = manager.get_detector("smoke_fire_detector")
    spill_detector = manager.get_detector("spill_detector")

    reid_cfg = config.get("reid", {})
    person_reid = PersonReID(
        enabled=reid_cfg.get("enabled", True),
        similarity_threshold=float(reid_cfg.get("similarity_threshold", 0.78)),
        max_age_sec=float(reid_cfg.get("max_age_sec", 30)),
        update_interval=int(reid_cfg.get("update_interval", 5)),
        device=reid_cfg.get("device", "auto"),
    )

    event_engine = EventEngine(config)
    meter = FPSMeter(window=30)
    evidence_mgr = EvidenceManager(config["events"]["evidence_dir"], config["events"]["snapshot_format"])

    with VideoSource(video_path) as src:
        frame_idx = 0
        last_ppe_boxes = []
        last_spill_dets = []
        last_sf_dets = []

        while True:
            fps = meter.tick()
            try:
                frame = src.read()
            except RuntimeError as exc:
                print(f"[ERROR] Не удалось получить кадр: {exc}")
                break

            frame_idx += 1

            # Independent tracker instances: separate IDs/state for people and vehicles.
            tracked_objects = person_tracker.update(frame)
            persons = [d for d in tracked_objects if d.class_name == "person"]
            vehicles = [d for d in tracked_objects if d.class_name in {"car", "motorcycle", "bus", "truck"}]
            persons = person_reid.update(persons, frame, frame_idx)

            if frame_idx % FIRE_SKIP == 0:
                last_sf_dets = sf_detector.predict(frame)
            sf_dets = last_sf_dets

            if frame_idx % SPILL_SKIP == 0:
                last_spill_dets = spill_detector.predict(frame)
            spill_dets = last_spill_dets

            if frame_idx % EVENT_SKIP == 0:
                events = event_engine.process_frame(persons, ppe_detector, sf_dets, spill_dets, frame)
                last_ppe_boxes = event_engine.last_ppe_detections
            else:
                events = []

            # People: green boxes, global appearance ID.
            for det in persons:
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Person ID:{det.track_id}", (det.x1, max(18, det.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Vehicles: blue boxes, IDs from the independent ByteTrack instance.
            for det in vehicles:
                label = f"{det.class_name} ID:{det.track_id if det.track_id is not None else '?'}"
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), (255, 120, 0), 2)
                cv2.putText(frame, label, (det.x1, max(18, det.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 2)

            for det in last_ppe_boxes:
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), (0, 255, 255), 1)
                cv2.putText(frame, det.class_name, (det.x1, det.y2 + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

            for det in sf_dets:
                color = (0, 0, 255) if det.class_name == "Fire" else (128, 128, 128)
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
                cv2.putText(frame, f"{det.class_name} {det.confidence:.2f}", (det.x1, max(18, det.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            for det in spill_dets:
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), (255, 0, 255), 2)
                cv2.putText(frame, f"Spill {det.confidence:.2f}", (det.x1, max(18, det.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

            for event in events:
                saved_path = evidence_mgr.save(event, frame)
                print(f"[EVIDENCE] Сохранено: {saved_path}")
                cv2.putText(frame, f"ALERT: {event.event_type}", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            reid_status = "ON" if person_reid.enabled else "OFF"
            cv2.putText(frame, f"FPS: {fps:5.1f} | ReID: {reid_status}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("Industrial Vision - People ReID + Vehicle Tracking", frame)

            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())