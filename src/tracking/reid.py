"""Optional OSNet appearance Re-ID.

Torch/TorchReID are imported only when Re-ID is explicitly enabled. The
Lichee Pi profile disables this optional module by default, so the complete
application does not require PyTorch on RISC-V.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.inference.types import Detection

logger = logging.getLogger(__name__)


@dataclass
class _Identity:
    embedding: np.ndarray
    last_seen: float
    global_id: int
    hits: int = 1


class PersonReID:
    def __init__(self, enabled: bool = False, similarity_threshold: float = 0.78,
                 max_age_sec: float = 30.0, update_interval: int = 5,
                 device: str = "cpu", model_path: str = "models/osnet_x0_25_imagenet.pth"):
        self.enabled = bool(enabled)
        self.similarity_threshold = float(similarity_threshold)
        self.max_age_sec = float(max_age_sec)
        self.update_interval = max(1, int(update_interval))
        self.next_global_id = 1
        self.identities: dict[int, _Identity] = {}
        self.local_to_global: dict[int, int] = {}
        self.last_embedding_frame: dict[int, int] = {}
        self.extractor = None
        if not self.enabled:
            logger.info("Re-ID disabled by configuration; using detector tracker IDs")
            return
        try:
            import torch
            from torchreid.utils import FeatureExtractor
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self.extractor = FeatureExtractor(
                model_name="osnet_x0_25", model_path=model_path, device=device
            )
            logger.info("OSNet Re-ID loaded on %s", device)
        except Exception as exc:
            self.enabled = False
            logger.warning("OSNet Re-ID unavailable; continuing without Re-ID: %s", exc)

    def update(self, persons: list[Detection], frame: np.ndarray, frame_index: int) -> list[Detection]:
        if not self.enabled or self.extractor is None:
            return persons
        now = time.monotonic()
        for gid in [gid for gid, item in self.identities.items() if now - item.last_seen > self.max_age_sec]:
            self.identities.pop(gid, None)
        active = {p.track_id for p in persons if p.class_name == "person" and p.track_id is not None}
        occupied = {self.local_to_global[i] for i in active if i in self.local_to_global}
        crops, selected = [], []
        h, w = frame.shape[:2]
        for person in persons:
            if person.class_name != "person" or person.track_id is None:
                continue
            local_id = person.track_id
            if local_id in self.local_to_global and frame_index - self.last_embedding_frame.get(local_id, -self.update_interval) < self.update_interval:
                person.track_id = self.local_to_global[local_id]
                gid = person.track_id
                if gid in self.identities:
                    self.identities[gid].last_seen = now
                continue
            bw, bh = person.x2 - person.x1, person.y2 - person.y1
            px, py = int(bw * .1), int(bh * .1)
            crop = frame[max(0, person.y1-py):min(h, person.y2+py), max(0, person.x1-px):min(w, person.x2+px)]
            if crop.size:
                crops.append(crop)
                selected.append(person)
                self.last_embedding_frame[local_id] = frame_index
        if not crops:
            return persons
        try:
            features = self.extractor(crops)
        except Exception:
            logger.exception("Re-ID feature extraction failed; keeping tracker IDs")
            return persons
        for person, feature in zip(selected, features):
            local_id = person.track_id
            embedding = feature.detach().cpu().numpy().reshape(-1)
            embedding /= np.linalg.norm(embedding) + 1e-12
            current = self.local_to_global.get(local_id)
            best_gid, best_score = None, -1.0
            for gid, identity in self.identities.items():
                if gid == current or gid in occupied:
                    continue
                score = float(np.dot(embedding, identity.embedding))
                if score > best_score:
                    best_gid, best_score = gid, score
            if current in self.identities:
                gid = current
            elif best_gid is not None and best_score >= self.similarity_threshold:
                gid = best_gid
                identity = self.identities[gid]
                merged = identity.embedding * .8 + embedding * .2
                identity.embedding = merged / (np.linalg.norm(merged) + 1e-12)
                identity.hits += 1
            else:
                gid = self.next_global_id
                self.next_global_id += 1
                self.identities[gid] = _Identity(embedding, now, gid)
            self.local_to_global[local_id] = gid
            self.identities[gid].last_seen = now
            occupied.add(gid)
            person.track_id = gid
        return persons
