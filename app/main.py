import base64
from collections import Counter
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.config import ROOT, get_settings
from app.detector import Detector, ModelUnavailable

settings = get_settings()
detector = Detector(settings)
ALLOWED = {"image/jpeg", "image/png", "image/webp"}
MAX_BYTES = settings.max_upload_mb * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield

app = FastAPI(title="EcoSort Vision", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def home():
    return (ROOT / "app" / "templates" / "index.html").read_text(encoding="utf-8")

@app.get("/api/health")
async def health():
    return {"status": "ready" if detector.ready else "model_missing", "weights_available": detector.ready,
            "model_path": str(settings.resolved_model_path), "confidence_threshold": settings.confidence_threshold,
            "max_upload_mb": settings.max_upload_mb}


@app.post("/api/detect")
async def detect(file: UploadFile = File(...), confidence: float | None = Query(default=None, ge=0.01, le=1.0)):
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED:
        raise HTTPException(415, "Unsupported file type. Upload a JPG, PNG, or WEBP image.")
    data = await file.read(MAX_BYTES + 1)
    await file.close()
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Image exceeds the {settings.max_upload_mb} MB upload limit.")
    # Decode up front to reject corrupt or disguised files and enforce pixel limits.
    image = cv2.imdecode(__import__("numpy").frombuffer(data, dtype="uint8"), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "This image could not be read. Try another file.")
    if image.shape[0] * image.shape[1] > 25_000_000:
        raise HTTPException(413, "Image dimensions are too large (maximum 25 megapixels).")
    try:
        threshold = confidence if confidence is not None else settings.confidence_threshold
        detections, annotated, width, height = detector.detect(data, threshold)
    except ModelUnavailable as exc:
        raise HTTPException(503, {"code": "model_missing", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(500, str(exc)) from exc
    counts = dict(Counter(item["category"] for item in detections))
    return {"detections": detections, "counts": counts, "total": len(detections),
            "image": f"data:image/jpeg;base64,{base64.b64encode(annotated).decode('ascii')}",
            "width": width, "height": height, "confidence_threshold": threshold,
            "message": "" if detections else "No items confidently detected"}
