from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np

from app.config import Settings


class ModelUnavailable(Exception):
    pass


class Detector:
    """Lazy, process-local YOLO model wrapper. Uploads are never written to disk."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._model: Any = None
        self._lock = Lock()
        self._load_error: str | None = None

    @property
    def ready(self) -> bool:
        return self.settings.resolved_model_path.is_file()

    def _get_model(self):
        model_path = self.settings.resolved_model_path
        if not model_path.is_file():
            raise ModelUnavailable(f"Model weights were not found at {model_path}.")
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from ultralytics import YOLO
                        self._model = YOLO(str(model_path))
                    except Exception as exc:
                        self._load_error = str(exc)
                        raise ModelUnavailable(f"The detector could not load its weights: {exc}") from exc
        return self._model

    def detect(self, encoded: bytes, confidence: float):
        array = np.frombuffer(encoded, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("The uploaded file is not a readable image.")
        model = self._get_model()
        try:
            results = model.predict(source=image, conf=confidence, imgsz=self.settings.image_size, verbose=False)
        except Exception as exc:
            raise RuntimeError(f"Inference failed: {exc}") from exc
        result = results[0]
        names = result.names
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                label = str(names[class_id]) if isinstance(names, (dict, list)) else str(class_id)
                xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                detections.append({"category": label, "confidence": round(float(box.conf.item()), 4), "box": xyxy})
        annotated = result.plot()  # BGR, original input dimensions; boxes map to the preview directly.
        ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise RuntimeError("Could not encode the annotated result image.")
        return detections, jpg.tobytes(), image.shape[1], image.shape[0]
