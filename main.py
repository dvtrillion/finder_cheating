import base64
import io
import json
import os
import time
import urllib.request
from typing import Any, Dict, Optional
import numpy as np
from PIL import Image
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="AI Cheating & Mini Camera Detector Server", version="1.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FIREBASE_DB_URL = "https://firebaseio.com"
MODEL_PATH = "best.onnx"
onnx_session = None
input_name = None

if os.path.exists(MODEL_PATH):
    try:
        import onnxruntime as ort
        onnx_session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
        input_name = onnx_session.get_inputs()[0].name
    except Exception as e:
        print(f"ONNX 모델 로드 실패: {e}")

server_dataset = {"pos": [], "neg": [], "luxRgb": [], "updatedAt": 0}

def restore_from_firebase():
    global server_dataset
    try:
        req = urllib.request.urlopen(f"{FIREBASE_DB_URL}/cnn_dataset.json", timeout=5)
        if req.status == 200:
            data = json.loads(req.read().decode("utf-8"))
            if isinstance(data, dict):
                server_dataset["pos"] = data.get("pos") or []
                server_dataset["neg"] = data.get("neg") or []
                server_dataset["luxRgb"] = data.get("luxRgb") or []
                server_dataset["updatedAt"] = data.get("updatedAt") or 0
    except Exception as e:
        print(f"Firebase 복구 건너뜀: {e}")

restore_from_firebase()

class DetectPayload(BaseModel):
    version: str
    confidence: int
    position: Dict[str, int]
    meta: Dict[str, Any]
    image_b64: Optional[str] = None
    timestamp: Optional[int] = None

class DatasetPayload(BaseModel):
    pos: list
    neg: list
    luxRgb: list
    updatedAt: Optional[int] = None

def run_yolo_onnx(image_b64: str, conf_thresh: float = 0.30):
    if onnx_session is None or not image_b64:
        return []
    try:
        raw_b64 = image_b64.split(",")[-1]
        img = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB").resize((640, 640))
        arr = np.transpose(np.asarray(img, dtype=np.float32) / 255.0, (2, 0, 1))[None, ...]
        preds = np.squeeze(onnx_session.run(None, {input_name: arr})[0], axis=0)
        if preds.shape[0] <= 4:
            return []
        boxes, scores = preds[:4, :].T, np.max(preds[4:, :], axis=0)
        mask = scores >= conf_thresh
        boxes, scores = boxes[mask], scores[mask]
        if len(scores) == 0:
            return []
        return [
            {
                "x": round(float(boxes[i][0]) / 640, 4),
                "y": round(float(boxes[i][1]) / 640, 4),
                "conf": int(round(float(scores[i]) * 100))
            }
            for i in np.argsort(scores)[::-1][:2]
        ]
    except Exception:
        return []

@app.get("/")
def health_check():
    if not server_dataset["pos"] and not server_dataset["neg"]:
        restore_from_firebase()
    return {
        "status": "online",
        "server_version": "1.3.0",
        "onnx_model_loaded": onnx_session is not None,
        "dataset_counts": {
            "pos": len(server_dataset["pos"]),
            "neg": len(server_dataset["neg"]),
            "luxRgb": len(server_dataset["luxRgb"]),
        },
        "server_time": int(time.time() * 1000),
    }

@app.get("/api/v1/dataset")
def get_dataset():
    if not server_dataset["pos"] and not server_dataset["neg"]:
        restore_from_firebase()
    return {"ok": True, "data": server_dataset}

@app.post("/api/v1/dataset")
def save_dataset(payload: DatasetPayload):
    global server_dataset
    server_dataset = {
        "pos": payload.pos[-300:],
        "neg": payload.neg[-300:],
        "luxRgb": payload.luxRgb[-300:],
        "updatedAt": payload.updatedAt or int(time.time() * 1000),
    }
    return {
        "ok": True,
        "counts": {
            "pos": len(server_dataset["pos"]),
            "neg": len(server_dataset["neg"]),
            "luxRgb": len(server_dataset["luxRgb"]),
        }
    }

@app.post("/api/v1/detect-camera")
def detect_camera(payload: DetectPayload):
    detections = run_yolo_onnx(payload.image_b64) if payload.image_b64 else []
    onnx_conf = detections[0]["conf"] if detections else 0
    bonus = (8 if payload.meta.get("irSensor") else 0) + (8 if payload.meta.get("rfSensor") else 0)
    final_conf = min(99, max(payload.confidence, onnx_conf) + bonus)
    return {
        "ok": True,
        "final_confidence": final_conf,
        "onnx_confidence": onnx_conf,
        "detections": detections,
        "risk_level": "HIGH" if final_conf >= 80 else "LOW",
        "model_mode": "onnx_active" if onnx_session else "hybrid_rule"
    }
