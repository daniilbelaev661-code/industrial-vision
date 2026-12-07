"""GUI для Industrial Vision на CustomTkinter с поддержкой ReID и машин."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image

from src.capture.video_capture import VideoSource
from src.capture.fps import FPSMeter
from src.inference.model_manager import ModelManager
from src.config import load_config
from src.events.event_engine import EventEngine
from src.events.evidence import EvidenceManager
from src.logging.setup import setup_logging
from src.tracking.reid import PersonReID

# Константы пропуска кадров
SPILL_SKIP = 15
FIRE_SKIP = 10
EVENT_SKIP = 15


class VisionApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Industrial Vision — Промышленный контроль")
        self.geometry("1400x900")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # Состояние
        self.is_running = False
        self.video_thread: threading.Thread | None = None
        self.current_frame = None
        # Latest-frame mailbox: UI renders newest frame instead of queueing every frame.
        self._frame_lock = threading.Lock()
        self._latest_frame = None
        self.fps_value = 0.0
        self.event_count = 0
        self.people_count = 0
        self.vehicle_count = 0

        # Конфиг и модели
        self.config = load_config()
        log_cfg = self.config["logging"]
        setup_logging(log_cfg["dir"], log_cfg["level"], log_cfg["max_bytes"], log_cfg["backup_count"])

        self.model_manager = ModelManager(self.config)
        self.event_engine = EventEngine(self.config)
        self.evidence_mgr = EvidenceManager(
            self.config["events"]["evidence_dir"],
            self.config["events"]["snapshot_format"],
        )

        self._build_ui()
        self._update_stats_loop()
        self._poll_latest_frame()

    def _build_ui(self):
        # Левая панель
        left = ctk.CTkFrame(self, width=320, corner_radius=10)
        left.pack(side="left", fill="y", padx=10, pady=10)
        left.pack_propagate(False)

        ctk.CTkLabel(
            left, text="Industrial Vision",
            font=ctk.CTkFont(size=20, weight="bold"),
        ).pack(pady=(20, 10))

        ctk.CTkLabel(left, text="Источник видео", anchor="w").pack(pady=(10, 0), padx=10, fill="x")
        self.source_type = ctk.CTkOptionMenu(left, values=["Файл", "Камера", "RTSP"])
        self.source_type.pack(pady=5, padx=10, fill="x")

        self.source_entry = ctk.CTkEntry(left, placeholder_text="Путь к файлу / индекс / URL")
        self.source_entry.pack(pady=5, padx=10, fill="x")

        ctk.CTkButton(
            left, text="📁 Выбрать файл",
            command=self._pick_file,
            fg_color="gray30", hover_color="gray40",
        ).pack(pady=5, padx=10, fill="x")

        ctk.CTkButton(
            left, text="▶  Старт",
            command=self._start,
            fg_color="#2e7d32", hover_color="#1b5e20",
            height=45, font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(pady=(20, 5), padx=10, fill="x")

        ctk.CTkButton(
            left, text="⏹  Стоп",
            command=self._stop,
            fg_color="#c62828", hover_color="#8e0000",
            height=45, font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(pady=5, padx=10, fill="x")

        stats_frame = ctk.CTkFrame(left, corner_radius=10)
        stats_frame.pack(pady=20, padx=10, fill="x")

        ctk.CTkLabel(stats_frame, text="Статистика", font=ctk.CTkFont(size=14, weight="bold")).pack(pady=5)
        self.fps_label = ctk.CTkLabel(stats_frame, text="FPS: —", font=ctk.CTkFont(size=16))
        self.fps_label.pack(pady=2)
        self.objects_label = ctk.CTkLabel(stats_frame, text="Людей: 0 | Транспорта: 0", font=ctk.CTkFont(size=13))
        self.objects_label.pack(pady=2)
        self.events_label = ctk.CTkLabel(stats_frame, text="Событий: 0", font=ctk.CTkFont(size=14))
        self.events_label.pack(pady=(2, 10))

        ctk.CTkLabel(left, text="Последние события", anchor="w").pack(pady=(5, 0), padx=10, fill="x")
        self.events_box = ctk.CTkTextbox(left, height=200)
        self.events_box.pack(pady=5, padx=10, fill="both", expand=True)

        right = ctk.CTkFrame(self, corner_radius=10)
        right.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        self.video_label = ctk.CTkLabel(right, text="Нажмите «Старт» для запуска", font=ctk.CTkFont(size=16))
        self.video_label.pack(fill="both", expand=True, padx=10, pady=10)

    def _pick_file(self):
        path = filedialog.askopenfilename(
            title="Выберите видео",
            filetypes=[("Видео", "*.mp4 *.avi *.mkv *.mov"), ("Все файлы", "*.*")],
        )
        if path:
            self.source_entry.delete(0, "end")
            self.source_entry.insert(0, path)

    def _start(self):
        if self.is_running:
            return

        raw_source = self.source_entry.get().strip()
        if not raw_source:
            messagebox.showwarning("Ошибка", "Укажите источник видео")
            return

        if self.source_type.get() == "Камера":
            try:
                source = int(raw_source)
            except ValueError:
                messagebox.showerror("Ошибка", "Для камеры нужен индекс (0, 1, ...)")
                return
        else:
            source = raw_source

        self.is_running = True
        self.events_box.delete("1.0", "end")
        self.event_count = 0
        self.people_count = 0
        self.vehicle_count = 0

        self.video_thread = threading.Thread(target=self._video_loop, args=(source,), daemon=True)
        self.video_thread.start()

    def _stop(self):
        self.is_running = False
        self.video_label.configure(image="", text="Остановлено")

    def _video_loop(self, source):
        try:
            src = VideoSource(source, reconnect_sec=1.0)
            src.open()
        except Exception as exc:
            self._log_event(f"ОШИБКА: {exc}")
            self.is_running = False
            return

        # Загружаем модели. Ошибка загрузки должна попасть в GUI-лог, а не
        # завершить поток молча и оставить интерфейс в состоянии "работает".
        try:
            person_tracker = self.model_manager.get_tracker("person_tracker")
            ppe_detector = self.model_manager.get_detector("ppe_detector")
            sf_detector = self.model_manager.get_detector("smoke_fire_detector")
            spill_detector = self.model_manager.get_detector("spill_detector")
        except Exception as exc:
            self._log_event(f"ОШИБКА ЗАГРУЗКИ МОДЕЛЕЙ: {exc}")
            src.close()
            self.is_running = False
            return

        # Инициализируем ReID
        reid_cfg = self.config.get("reid", {})
        person_reid = PersonReID(
            enabled=reid_cfg.get("enabled", True),
            similarity_threshold=float(reid_cfg.get("similarity_threshold", 0.78)),
            max_age_sec=float(reid_cfg.get("max_age_sec", 30)),
            update_interval=int(reid_cfg.get("update_interval", 5)),
            device=reid_cfg.get("device", "auto"),
        )

        meter = FPSMeter(window=30)
        frame_idx = 0
        last_ppe_boxes = []
        last_spill_dets = []
        last_sf_dets = []

        # Истории координат нужны только для визуализации траекторий транспорта.
        # Ключ — ID IoU-трекера; храним последние 30 центров каждого объекта.
        vehicle_trails = defaultdict(lambda: deque(maxlen=30))
        last_seen_vehicle = {}
        vehicle_classes = {"car", "motorcycle", "bus", "truck"}

        while self.is_running:
            try:
                frame = src.read()
            except RuntimeError:
                break

            
            if frame is not None and (frame.shape[1] > 800 or frame.shape[0] > 600):
                frame = cv2.resize(frame, (800, 600), interpolation=cv2.INTER_AREA)
            

            frame_idx += 1

            # Один ONNX-инференс + сопоставление IoU на кадр: люди и транспорт.
            # Классы транспорта приходят из COCO-модели: car, motorcycle, bus, truck.
            tracked_objects = person_tracker.update(frame)

            persons = []
            vehicles = []
            for detection in tracked_objects:
                if detection.class_name == "person":
                    width = detection.x2 - detection.x1
                    height = detection.y2 - detection.y1
                    # Небольшой геометрический фильтр против явно некорректных боксов.
                    if height > width * 0.8:
                        persons.append(detection)
                elif detection.class_name in vehicle_classes:
                    vehicles.append(detection)

            # Опциональный Re-ID применяется только к людям; по умолчанию выключен.
            persons = person_reid.update(persons, frame, frame_idx)
            self.people_count = len(persons)
            self.vehicle_count = len(vehicles)

            # Пропуск кадров для тяжелых моделей
            if frame_idx % FIRE_SKIP == 0:
                last_sf_dets = sf_detector.predict(frame)
            sf_dets = last_sf_dets

            if frame_idx % SPILL_SKIP == 0:
                last_spill_dets = spill_detector.predict(frame)
            spill_dets = last_spill_dets

            if frame_idx % EVENT_SKIP == 0:
                events = self.event_engine.process_frame(
                    persons, ppe_detector, sf_dets, spill_dets, frame
                )
                last_ppe_boxes = self.event_engine.last_ppe_detections
                for ev in events:
                    self.evidence_mgr.save(ev, frame)
                    self._log_event(f"{ev.event_type}  (ID: {ev.track_id})")
            else:
                events = []

            # Отрисовка
            # Люди (Зеленый)
            for det in persons:
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Person ID:{det.track_id}", (det.x1, max(18, det.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Транспорт (синий): рамка, класс, постоянный ID и короткая траектория.
            for det in vehicles:
                vehicle_id = det.track_id
                label_id = str(vehicle_id) if vehicle_id is not None else "new"
                label = f"{det.class_name} ID:{label_id}"
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), (255, 120, 0), 2)
                cv2.putText(
                    frame, label, (det.x1, max(18, det.y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 2,
                )

                if vehicle_id is not None:
                    center = det.center
                    vehicle_trails[vehicle_id].append(center)
                    last_seen_vehicle[vehicle_id] = frame_idx
                    points = list(vehicle_trails[vehicle_id])
                    for index in range(1, len(points)):
                        cv2.line(frame, points[index - 1], points[index], (255, 120, 0), 2)

            # Удаляем историю давно потерянных объектов, чтобы словарь не рос бесконечно.
            stale_ids = [
                vehicle_id for vehicle_id, seen_frame in last_seen_vehicle.items()
                if frame_idx - seen_frame > 90
            ]
            for vehicle_id in stale_ids:
                last_seen_vehicle.pop(vehicle_id, None)
                vehicle_trails.pop(vehicle_id, None)

            # СИЗ (Желтый) - с фильтром дубликатов для отрисовки
            unique_ppe_for_draw = {}
            for det in last_ppe_boxes:
                # Оставляем только одну рамку на класс
                if det.class_name not in unique_ppe_for_draw or det.confidence > unique_ppe_for_draw[det.class_name].confidence:
                    unique_ppe_for_draw[det.class_name] = det
            
            for det in unique_ppe_for_draw.values():
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), (0, 255, 255), 1)
                cv2.putText(frame, det.class_name, (det.x1, det.y2 + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            # Огонь/Дым
            for det in sf_dets:
                color = (0, 0, 255) if det.class_name == "Fire" else (128, 128, 128)
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
                cv2.putText(frame, f"{det.class_name} {det.confidence:.2f}", (det.x1, max(18, det.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Разливы (Фиолетовый)
            for det in spill_dets:
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), (255, 0, 255), 2)
                cv2.putText(frame, f"Spill {det.confidence:.2f}", (det.x1, max(18, det.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

            self.fps_value = meter.tick()
            
            # Выводим FPS и статус ReID
            reid_status = "ON" if person_reid.enabled else "OFF"
            cv2.putText(
                frame,
                f"FPS: {self.fps_value:.1f} | People: {self.people_count} | Vehicles: {self.vehicle_count} | ReID: {reid_status}",
                (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)

            # Overwrite stale frame; the Tk thread polls at display cadence.
            with self._frame_lock:
                self._latest_frame = frame

        src.close()
        self.is_running = False

    def _poll_latest_frame(self):
        """Render at most one newest frame per UI tick; never build an unbounded queue."""
        frame = None
        with self._frame_lock:
            if self._latest_frame is not None:
                frame = self._latest_frame
                self._latest_frame = None
        if frame is not None:
            self._update_frame(frame)
        self.after(33, self._poll_latest_frame)

    def _update_frame(self, frame):
        # Resize in OpenCV before RGB conversion. This avoids Pillow's slower
        # high-quality LANCZOS resize on every UI refresh; INTER_AREA is suited
        # to downscaling video frames and keeps the UI path lightweight.
        label_w = max(self.video_label.winfo_width(), 400)
        label_h = max(self.video_label.winfo_height(), 300)
        frame_h, frame_w = frame.shape[:2]
        scale = min(label_w / frame_w, label_h / frame_h, 1.0)
        if scale < 1.0:
            target_w = max(1, int(frame_w * scale))
            target_h = max(1, int(frame_h * scale))
            frame = cv2.resize(
                frame, (target_w, target_h), interpolation=cv2.INTER_AREA
            )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)

        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
        self.video_label.configure(image=ctk_img, text="")
        self.video_label.image = ctk_img

    def _log_event(self, text: str):
        ts = time.strftime("%H:%M:%S")
        self.event_count += 1
        self.after(0, lambda: (
            self.events_box.insert("end", f"[{ts}] {text}\n"),
            self.events_box.see("end"),
        ))

    def _update_stats_loop(self):
        self.fps_label.configure(text=f"FPS: {self.fps_value:.1f}")
        self.events_label.configure(text=f"Событий: {self.event_count}")
        self.objects_label.configure(
            text=f"Людей: {self.people_count} | Транспорта: {self.vehicle_count}"
        )
        self.after(200, self._update_stats_loop)


if __name__ == "__main__":
    app = VisionApp()
    app.mainloop()