import cv2
import numpy as np
import onnxruntime as ort
import logging

logger = logging.getLogger(__name__)

class PersonReID:
    def __init__(self, enabled: bool = False, similarity_threshold: float = 0.78, model_path: str = "models/osnet_x0_25.onnx", **kwargs):
        self.enabled = enabled
        self.similarity_threshold = similarity_threshold
        self.session = None
        self.max_age_sec = kwargs.get('max_age_sec', 5.0)
        self.gallery = [] 
        self.gallery_ids = []
        self.next_id = 0
        if not self.enabled:
            return
            
        try:
            # Загружаем ONNX модель
            self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            logger.info("OSNet ONNX Re-ID loaded successfully.")
        except Exception as e:
            self.enabled = False
            logger.error(f"Failed to load ONNX Re-ID model: {e}")

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        """Подготовка картинки (crop) для OSNet"""
        # Ресайз до 256x128 (ширина x высота)
        img = cv2.resize(crop, (128, 256))
        # BGR -> RGB (так как OpenCV читает в BGR, а OSNet обучали на RGB)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Нормализация (стандарт ImageNet)
        img = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = (img - mean) / std
        # HWC -> CHW (Height, Width, Channels -> Channels, Height, Width)
        img = img.transpose(2, 0, 1)
        return img

    def extract_features(self, crops: list[np.ndarray]) -> np.ndarray:
        """Извлечение признаков из списка вырезанных картинок (bounding boxes)"""
        if not self.enabled or not crops or self.session is None:
            return np.array([])

        # Подготавливаем батч
        batch = np.stack([self._preprocess(c) for c in crops], axis=0)
        
        batch = batch.astype(np.float32) 
        
        # Инференс ONNX
        input_name = self.session.get_inputs()[0].name
        features = self.session.run(None, {input_name: batch})[0]
        
        
        # ВАЖНО: Для Re-ID нужно нормализовать вектор (L2-нормализация)
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features = features / np.maximum(norms, 1e-12)
        
        return features

    def update(self, persons, frame, frame_idx):
        """
        Принимает список объектов (людей), текущий кадр и индекс кадра.
        Вырезает людей, считает эмбеддинги и присваивает им ID.
        """
        if not self.enabled or not persons:
            return persons

        crops = []
        valid_indices = []

        # 1. Вырезаем картинки (crops) из кадра
        for i, p in enumerate(persons):
            try:
                if isinstance(p, dict):
                    bbox = p.get('bbox') or p.get('box') or p.get('xyxy')
                else:
                    bbox = getattr(p, 'bbox', None) or getattr(p, 'box', None)
                    if bbox is None and hasattr(p, 'tlbr'):
                        bbox = p.tlbr
                
                if bbox is not None:
                    x1, y1, x2, y2 = map(int, bbox[:4])
                    h, w = frame.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    
                    if x2 > x1 and y2 > y1:
                        crop = frame[y1:y2, x1:x2]
                        if crop.size > 0:
                            crops.append(crop)
                            valid_indices.append(i)
            except Exception as e:
                logger.warning(f"Не удалось вырезать человека {i}: {e}")
                continue

        if not crops:
            return persons

        # 2. Считаем эмбеддинги
        features = self.extract_features(crops)
        if features.size == 0:
            return persons

        # 3. Сопоставляем и назначаем ID
        for idx, feat in zip(valid_indices, features):
            person = persons[idx]
            
            if len(self.gallery) == 0:
                self.gallery.append(feat)
                self.gallery_ids.append(self.next_id)
                assigned_id = self.next_id
                self.next_id += 1
            else:
                gallery_arr = np.array(self.gallery)
                sims = np.dot(gallery_arr, feat)
                best_match_idx = np.argmax(sims)
                best_sim = sims[best_match_idx]

                if best_sim > self.similarity_threshold:
                    assigned_id = self.gallery_ids[best_match_idx]
                else:
                    self.gallery.append(feat)
                    self.gallery_ids.append(self.next_id)
                    assigned_id = self.next_id
                    self.next_id += 1

            # Записываем ID обратно в объект person
            if isinstance(person, dict):
                person['reid_id'] = assigned_id
            else:
                setattr(person, 'reid_id', assigned_id)

        return persons