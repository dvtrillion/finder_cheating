import base64
import io
import os
import time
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

class DetectPayload(BaseModel):
    version: str
    confidence: int
    position: Dict[str, int]
    meta: Dict[str, Any]
    image_b64: Optional[str] = None
    timestamp: Optional[int] = None

def run_yolo_onnx(image_b64: str) -> float:
    if onnx_session is None or not image_b64:
        return 0.0
    try:
        raw_b64 = image_b64.split(",")[-1]
        img_bytes = base64.b64decode(raw_b64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((640, 640))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, 640, 640)

        outputs = onnx_session.run(None, {input_name: arr})[0]  # (1, 4+num_classes, 8400)
        preds = np.squeeze(outputs, axis=0)
        if preds.shape[0] > 4:
            class_scores = preds[4:, :]
            max_prob = float(np.max(class_scores))
            return max(0.0, min(1.0, max_prob))
    except Exception as e:
        print(f"ONNX 추론 오류: {e}")
    return 0.0

@app.get("/")
def health_check():
    return {
        "status": "online",
        "server_version": "1.3.0",
        "onnx_model_loaded": onnx_session is not None,
        "server_time": int(time.time() * 1000),
    }

@app.post("/api/v1/detect-camera")
def detect_camera(payload: DetectPayload):
    base_conf = payload.confidence
    ir_active = bool(payload.meta.get("irSensor", False))
    rf_active = bool(payload.meta.get("rfSensor", False))

    onnx_prob = run_yolo_onnx(payload.image_b64) if payload.image_b64 else 0.0
    onnx_conf = int(round(onnx_prob * 100))

    # ONNX AI 모델 점수가 있으면 광학 점수와 가중 결합, 없으면 광학 점수 사용
    if onnx_session is not None and payload.image_b64:
        combined = int(round(base_conf * 0.45 + onnx_conf * 0.55))
    else:
        combined = base_conf

    bonus = (8 if ir_active else 0) + (8 if rf_active else 0)
    final_conf = min(99, combined + bonus)
    risk_level = "HIGH" if final_conf >= 80 else ("MEDIUM" if final_conf >= 65 else "LOW")

    return {
        "ok": True,
        "final_confidence": final_conf,
        "onnx_confidence": onnx_conf,
        "risk_level": risk_level,
        "model_mode": "onnx_active" if onnx_session is not None else "hybrid_rule",
        "received_at": int(time.time() * 1000),
    }
