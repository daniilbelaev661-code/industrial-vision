"""Lightweight appearance Re-ID using pretrained OSNet with batching."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torchreid.utils import FeatureExtractor

from src.inference.types import Detection

logger = logging.getLogger(__name__)


@dataclass
class _Identity:
    embedding: np.ndarray
    last_seen: float
    global_id: int
    hits: int = 1


class PersonReID:
    def __init__(
        self,
        enabled: bool = True,
        similarity_threshold: float = 0.45,
        max_age_sec: float = 30.0,
        update_interval: int = 10,
        device: str = "auto",
        model_path: str = "models/osnet_x0_25_imagenet.pth",
    ):
        self.enabled = enabled
        self.similarity_threshold = similarity_threshold
        self.max_age_sec = max_age_sec
        self.update_interval = max(1, update_interval)
        self.next_global_id = 1
        self.identities: dict[int, _Identity] = {}
        self.local_to_global: dict[int, int] = {}
        self.last_embedding_frame: dict[int, int] = {}
        self.extractor = None

        if not enabled:
            return
        try:
            # Если передан "auto", проверяем наличие CUDA
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            
            logger.info(f"Loading OSNet Re-ID model from {model_path} on {device}...")
            self.extractor = FeatureExtractor(
                model_name='osnet_x0_25',
                model_path=model_path,
                device=device,
            )
            logger.info("OSNet Re-ID model loaded successfully.")
        except Exception as exc:
            self.enabled = False
            logger.exception("Could not load OSNet weights; Re-ID disabled: %s", exc)

    def update(self, persons: list[Detection], frame: np.ndarray, frame_index: int) -> list[Detection]:
        if not self.enabled or self.extractor is None:
            return persons
        
        now = time.monotonic()
        # Очистка старых личностей
        expired = [gid for gid, item in self.identities.items() if now - item.last_seen > self.max_age_sec]
        for gid in expired:
            self.identities.pop(gid, None)
            
        active_local_ids = {
            person.track_id for person in persons
            if person.class_name == "person" and person.track_id is not None
        }
        occupied_global_ids = {
            self.local_to_global[local_id]
            for local_id in active_local_ids
            if local_id in self.local_to_global
        }

        # Шаг 1: Собираем кропы для батчевой обработки
        crops_to_process = []
        persons_to_process = []
        
        for person in persons:
            if person.class_name != "person" or person.track_id is None:
                continue
            local_id = person.track_id
            
            # Если трек недавно обновлялся, пропускаем
            if (local_id in self.local_to_global and
                    frame_index - self.last_embedding_frame.get(local_id, -self.update_interval) < self.update_interval):
                gid = self.local_to_global[local_id]
                person.track_id = gid
                if gid in self.identities:
                    self.identities[gid].last_seen = now
                continue

            # Вырезаем с отступами (padding 10%)
            h, w = frame.shape[:2]
            bw, bh = person.x2 - person.x1, person.y2 - person.y1
            pad_x, pad_y = int(bw * 0.1), int(bh * 0.1)
            
            x1, y1 = max(0, person.x1 - pad_x), max(0, person.y1 - pad_y)
            x2, y2 = min(w, person.x2 + pad_x), min(h, person.y2 + pad_y)
            
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                crops_to_process.append(crop)
                persons_to_process.append(person)
                self.last_embedding_frame[local_id] = frame_index

        if not crops_to_process:
            return persons

        # Шаг 2: Батчевый инференс (все кропы за раз)
        try:
            # OSNet ожидает BGR (OpenCV), FeatureExtractor сделает все сам
            features = self.extractor(crops_to_process)
        except Exception:
            logger.exception("Failed to extract batch embeddings.")
            return persons

        # Шаг 3: Сопоставление
                # Шаг 3: Сопоставление
        for person, embedding_tensor in zip(persons_to_process, features):
            local_id = person.track_id
            embedding = embedding_tensor.cpu().numpy()
            embedding = embedding / (np.linalg.norm(embedding) + 1e-12)
            
            current_gid = self.local_to_global.get(local_id)
            best_gid, best_score = None, -1.0
            
            for gid, identity in self.identities.items():
                if current_gid == gid or gid in occupied_global_ids:
                    continue
                score = float(np.dot(embedding, identity.embedding))
                if score > best_score:
                    best_gid, best_score = gid, score
            
            # Если мы нашли совпадение, добавляем этот ID в список занятых,
            # чтобы второй человек в этом же кадре не забрал его себе.
            if best_gid is not None and best_score >= self.similarity_threshold:
                occupied_global_ids.add(best_gid)

            if current_gid is not None and current_gid in self.identities:
                gid = current_gid
            elif best_gid is not None and best_score >= self.similarity_threshold:
                gid = best_gid
                identity = self.identities[gid]
                # Обновляем эмбеддинг
                merged = identity.embedding * 0.8 + embedding * 0.2
                identity.embedding = merged / (np.linalg.norm(merged) + 1e-12)
                identity.hits += 1
                identity.last_seen = now
                self.local_to_global[local_id] = gid
                logger.debug("Re-ID matched local track %s to global ID %s (score: %.3f)", local_id, gid, best_score)
            else:
                gid = self.next_global_id
                self.next_global_id += 1
                self.identities[gid] = _Identity(embedding, now, gid)
                self.local_to_global[local_id] = gid
            occupied_global_ids.add(gid)
            if gid in self.identities:
                self.identities[gid].last_seen = now
            person.track_id = gid

        # Очистка локальных привязок
        for local_id in list(self.local_to_global):
            if local_id not in active_local_ids and local_id not in self.last_embedding_frame:
                self.local_to_global.pop(local_id, None)
                
        return persons