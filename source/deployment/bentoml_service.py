#!/usr/bin/env python3
"""
FastAPI Detection Service – YOLOv8 ONNX inference with Prometheus metrics.
Exposes REST API for wildlife detection and /metrics for Prometheus scraping.
"""

import io
import time
import logging
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, Response
from prometheus_client import (
    Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
)

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------
REQUEST_COUNT = Counter(
    "detection_requests_total",
    "Total prediction requests",
    ["endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "detection_request_duration_seconds",
    "Prediction request latency",
    ["endpoint"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)
INFERENCE_TIME = Histogram(
    "detection_inference_seconds",
    "ONNX inference time",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
)
DETECTIONS_COUNT = Histogram(
    "detections_per_image",
    "Number of detections per image",
    buckets=[0, 1, 2, 5, 10, 20, 50],
)
ACTIVE_REQUESTS = Gauge(
    "detection_active_requests",
    "Currently active prediction requests",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("detection-api")

app = FastAPI(
    title="Wildlife Detection API",
    description="YOLOv8 ONNX-based wildlife detection service with monitoring",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
model_session = None
class_names = ["Bear", "Brown bear", "Deer", "Fox", "Hare", "Wolf"]
MODEL_PATH = "/workspace/experiments/onnx_models/best.onnx"
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_model():
    """Load ONNX model with ONNX Runtime."""
    import onnxruntime as ort
    global model_session
    providers = ["CPUExecutionProvider"]
    model_session = ort.InferenceSession(MODEL_PATH, providers=providers)
    logger.info("ONNX model loaded from %s", MODEL_PATH)


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Decode image and preprocess for YOLOv8 ONNX (640x640, BGR->RGB, NCHW)."""
    img_array = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")

    orig_h, orig_w = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (640, 640))
    img_float = img_resized.astype(np.float32) / 255.0
    blob = np.transpose(img_float, (2, 0, 1))  # HWC -> NCHW
    blob = np.expand_dims(blob, axis=0)  # add batch dim
    return blob, orig_h, orig_w


def postprocess(output: np.ndarray, orig_h: int, orig_w: int, conf_thres: float):
    """
    Parse YOLOv8 ONNX output.
    Output shape: (1, 4+num_classes, 8400)
    Format per anchor: cx, cy, w, h, class1_score, class2_score, ...
    NO objectness score in YOLOv8!
    """
    predictions = output[0]  # (4+classes, 8400)
    num_classes = predictions.shape[0] - 4

    detections = []
    for i in range(predictions.shape[1]):
        pred = predictions[:, i]
        cx, cy, w, h = pred[0], pred[1], pred[2], pred[3]
        class_scores = pred[4:]  # NO objectness
        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])

        if confidence < conf_thres:
            continue

        # Convert from YOLO format to corner coordinates (relative to 640x640)
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        # Scale to original image size
        scale_x = orig_w / 640
        scale_y = orig_h / 640
        x1 *= scale_x
        y1 *= scale_y
        x2 *= scale_x
        y2 *= scale_y

        detections.append({
            "class_id": class_id,
            "class_name": class_names[class_id] if class_id < len(class_names) else f"class_{class_id}",
            "confidence": round(confidence, 4),
            "bbox": {
                "x1": round(float(x1), 2),
                "y1": round(float(y1), 2),
                "x2": round(float(x2), 2),
                "y2": round(float(y2), 2),
            },
        })

    # NMS (simple IoU-based)
    detections = nms(detections, IOU_THRESHOLD)
    return detections


def nms(detections: list, iou_threshold: float) -> list:
    """Non-Maximum Suppression."""
    if not detections:
        return []
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    kept = []
    for det in detections:
        overlap = False
        for k in kept:
            if iou(det["bbox"], k["bbox"]) >= iou_threshold:
                overlap = True
                break
        if not overlap:
            kept.append(det)
    return kept


def iou(box_a: dict, box_b: dict) -> float:
    """Calculate IoU between two bounding boxes."""
    x1 = max(box_a["x1"], box_b["x1"])
    y1 = max(box_a["y1"], box_b["y1"])
    x2 = min(box_a["x2"], box_b["x2"])
    y2 = min(box_a["y2"], box_b["y2"])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a["x2"] - box_a["x1"]) * (box_a["y2"] - box_a["y1"])
    area_b = (box_b["x2"] - box_b["x1"]) * (box_b["y2"] - box_b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup():
    load_model()


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model": MODEL_PATH,
        "classes": class_names,
        "num_classes": len(class_names),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Run wildlife detection on uploaded image."""
    ACTIVE_REQUESTS.inc()
    start = time.time()

    try:
        image_bytes = await file.read()

        # Preprocess
        blob, orig_h, orig_w = preprocess(image_bytes)

        # Inference
        t0 = time.time()
        input_name = model_session.get_inputs()[0].name
        output = model_session.run(None, {input_name: blob})
        inference_time = time.time() - t0
        INFERENCE_TIME.observe(inference_time)

        # Postprocess
        detections = postprocess(output[0], orig_h, orig_w, CONFIDENCE_THRESHOLD)
        DETECTIONS_COUNT.observe(len(detections))

        total_time = time.time() - start
        REQUEST_LATENCY.labels(endpoint="/predict").observe(total_time)
        REQUEST_COUNT.labels(endpoint="/predict", status="success").inc()

        return JSONResponse(content={
            "success": True,
            "inference_time_seconds": round(inference_time, 4),
            "total_time_seconds": round(total_time, 4),
            "num_detections": len(detections),
            "detections": detections,
        })

    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/predict", status="error").inc()
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        ACTIVE_REQUESTS.dec()


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
