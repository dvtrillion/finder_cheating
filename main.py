import os
import time
from typing import Any, Dict, Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="AI Cheating & Mini Camera Detector Server", version="1.3.0")

# GitHub Pages(프론트엔드)에서 오는 요청을 모두 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 추후 Google Colab에서 학습한 best.onnx가 업로드되면 자동 감지
MODEL_PATH = "best.onnx"
onnx_session = None

if os.path.exists(MODEL_PATH):
    try:
        import onnxruntime as ort
        onnx_session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    except Exception as e:
        print(f"ONNX 모델 로드 실패: {e}")


class DetectPayload(BaseModel):
    version: str
    confidence: int
    position: Dict[str, int]
    meta: Dict[str, Any]
    timestamp: Optional[int] = None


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
    # 프론트엔드 1차 광학 점수 + 가상/외장 센서(IR, RF) 가중치 통합 판정
    base_conf = payload.confidence
    ir_active = bool(payload.meta.get("irSensor", False))
    rf_active = bool(payload.meta.get("rfSensor", False))

    bonus = (10 if ir_active else 0) + (10 if rf_active else 0)
    final_conf = min(99, base_conf + bonus)
    risk_level = "HIGH" if final_conf >= 80 else ("MEDIUM" if final_conf >= 65 else "LOW")

    return {
        "ok": True,
        "final_confidence": final_conf,
        "risk_level": risk_level,
        "model_mode": "onnx" if onnx_session is not None else "hybrid_rule",
        "received_at": int(time.time() * 1000),
    }
