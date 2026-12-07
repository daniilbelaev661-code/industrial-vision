import sys
import time
import logging
import argparse # <-- Добавили для аргументов
from collections import defaultdict, deque
from pathlib import Path

import cv2

from src.capture.video_capture import VideoSource
from src.capture.fps import FPSMeter
from src.inference.model_manager import ModelManager
from src.config import load_config
from src.events.event_engine import EventEngine
from src.events.evidence import EvidenceManager
from src.logging.setup import setup_logging
from src.tracking.reid import PersonReID

# Увеличенные пропуски кадров для Lichee Pi
SPILL_SKIP = 15
FIRE_SKIP = 10
EVENT_SKIP = 15

logger = logging.getLogger(__name__)

def main():
    # Парсим аргументы командной строки
    parser = argparse.ArgumentParser(description="Industrial Vision Headless for Lichee Pi")
    parser.add_argument("source", nargs='?', default=0, help="Путь к видео или индекс камеры")
    parser.add_argument("--no-reid", action="store_true", help="Отключить Re-ID для проверки FPS")
    args = parser.parse_args()

    source = args.source
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    config = load_config()
    log_cfg = config["logging"]
    setup_logging(log_cfg["dir"], log_cfg["level"], log_cfg["max_bytes"], log_cfg["backup_count"])

    model_manager = ModelManager(config)
    event_engine = EventEngine(config)
    evidence_mgr = EvidenceManager(
        config["events"]["evidence_dir"],
        config["events"]["snapshot_format"],
    )

    logger.info(f"Открытие источника видео: {source}")
    src = VideoSource(source, reconnect_sec=1.0)
    try:
        src.open()
    except Exception as exc:
        logger.error(f"Ошибка открытия видео: {exc}")
        return

    try:
        logger.info("Загрузка моделей...")
        person_tracker = model_manager.get_tracker("person_tracker")
        ppe_detector = model_manager.get_detector("ppe_detector")
        sf_detector = model_manager.get_detector("smoke_fire_detector")
        spill_detector = model_manager.get_detector("spill_detector")
    except Exception as exc:
        logger.error(f"Ошибка загрузки моделей: {exc}")
        src.close()
        return

    # 👇 УПРАВЛЕНИЕ RE-ID ИЗ КОМАНДНОЙ СТРОКИ 👇
    reid_cfg = config.get("reid", {})
    reid_enabled = reid_cfg.get("enabled", True) and not args.no_reid
    
    if args.no_reid:
        logger.warning("⚠️ RE-ID ПРИНУДИТЕЛЬНО ОТКЛЮЧЕН ФЛАГОМ --no-reid")
    
    person_reid = PersonReID(
        enabled=reid_enabled,
        similarity_threshold=float(reid_cfg.get("similarity_threshold", 0.78)),
        max_age_sec=float(reid_cfg.get("max_age_sec", 30)),
        update_interval=int(reid_cfg.get("update_interval", 5)),
        device=reid_cfg.get("device", "auto"),
    )
    # 👆 ---------------------------------------- 👆

    try:
        frame = src.read()
    except RuntimeError:
        logger.error("Не удалось прочитать первый кадр.")
        src.close()
        return

    w, h = 640, 480 # Фиксированное разрешение
    output_path = "output_lichee.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 20.0, (w, h))
    logger.info(f"Запись результата в файл: {output_path}")

    meter = FPSMeter(window=30)
    frame_idx = 0
    last_ppe_boxes = []
    last_spill_dets = []
    last_sf_dets = []

    vehicle_trails = defaultdict(lambda: deque(maxlen=30))
    last_seen_vehicle = {}
    vehicle_classes = {"car", "motorcycle", "bus", "truck"}

    logger.info("Начинаем обработку видео. Нажмите Ctrl+C для остановки...")

    try:
        while True:
            if frame_idx > 0:
                try:
                    frame = src.read()
                except RuntimeError:
                    logger.info("Видео закончилось.")
                    break

            if frame is not None and (frame.shape[1] > 640 or frame.shape[0] > 480):
                frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)

            frame_idx += 1

            tracked_objects = person_tracker.update(frame)

            persons = []
            vehicles = []
            for detection in tracked_objects:
                if detection.class_name == "person":
                    width = detection.x2 - detection.x1
                    height = detection.y2 - detection.y1
                    if height > width * 0.8:
                        persons.append(detection)
                elif detection.class_name in vehicle_classes:
                    vehicles.append(detection)

            # ReID
            if person_reid.enabled:
                persons = person_reid.update(persons, frame, frame_idx)
            
            people_count = len(persons)
            vehicle_count = len(vehicles)

            if frame_idx % FIRE_SKIP == 0:
                last_sf_dets = sf_detector.predict(frame)
            sf_dets = last_sf_dets

            if frame_idx % SPILL_SKIP == 0:
                last_spill_dets = spill_detector.predict(frame)
            spill_dets = last_spill_dets

            if frame_idx % EVENT_SKIP == 0:
                events = event_engine.process_frame(
                    persons, ppe_detector, sf_dets, spill_dets, frame
                )
                last_ppe_boxes = event_engine.last_ppe_detections
                for ev in events:
                    evidence_mgr.save(ev, frame)
                    logger.info(f"Событие: {ev.event_type} (ID: {ev.track_id})")

            # Отрисовка
            for det in persons:
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Person ID:{det.track_id}", (det.x1, max(18, det.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            for det in vehicles:
                vehicle_id = det.track_id
                label_id = str(vehicle_id) if vehicle_id is not None else "new"
                label = f"{det.class_name} ID:{label_id}"
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), (255, 120, 0), 2)
                cv2.putText(frame, label, (det.x1, max(18, det.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 2)

                if vehicle_id is not None:
                    center = det.center
                    vehicle_trails[vehicle_id].append(center)
                    last_seen_vehicle[vehicle_id] = frame_idx
                    points = list(vehicle_trails[vehicle_id])
                    for index in range(1, len(points)):
                        cv2.line(frame, points[index - 1], points[index], (255, 120, 0), 2)

            stale_ids = [vid for vid, seen in last_seen_vehicle.items() if frame_idx - seen > 90]
            for vid in stale_ids:
                last_seen_vehicle.pop(vid, None)
                vehicle_trails.pop(vid, None)

            unique_ppe_for_draw = {}
            for det in last_ppe_boxes:
                if det.class_name not in unique_ppe_for_draw or det.confidence > unique_ppe_for_draw[det.class_name].confidence:
                    unique_ppe_for_draw[det.class_name] = det
            
            for det in unique_ppe_for_draw.values():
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

            fps_value = meter.tick()
            reid_status = "ON" if person_reid.enabled else "OFF"
            
            # Красный цвет для ReID: OFF, чтобы бросалось в глаза
            reid_color = (0, 255, 0) if person_reid.enabled else (0, 0, 255) 
            
            cv2.putText(
                frame,
                f"FPS: {fps_value:.1f} | People: {people_count} | ReID: {reid_status}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, reid_color, 2, cv2.LINE_AA)

            out.write(frame)
            
            if frame_idx % 30 == 0:
                logger.info(f"Обработано кадров: {frame_idx} | FPS: {fps_value:.1f} | ReID: {reid_status}")

    except KeyboardInterrupt:
        logger.info("Остановлено пользователем.")
    finally:
        src.close()
        out.release()
        logger.info(f"Видео сохранено в {output_path}")

if __name__ == "__main__":
    main()