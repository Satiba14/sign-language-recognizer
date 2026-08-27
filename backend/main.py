"""
Sign Language Recognizer - FastAPI Backend
--------------------------------------------
Wraps the trained CNN (best_model.keras) behind a REST API so the React
frontend can send webcam frames and get back predicted letters.

Endpoints:
    GET  /health          - simple liveness check
    POST /predict          - takes a base64-encoded cropped hand image, returns
                              the predicted letter + confidence

Run locally:
    uvicorn main:app --reload --port 8000

Deploy:
    Same pattern as ant-colony-sim - Render, with:
    Start Command: uvicorn main:app --host 0.0.0.0 --port $PORT
"""

import base64
import io
import json
import os

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

IMG_SIZE = 128
CONFIDENCE_THRESHOLD = 0.6

MODEL_PATH = os.environ.get("MODEL_PATH", "models/best_model.keras")
LABELS_PATH = os.environ.get("LABELS_PATH", "models/class_names.json")

app = FastAPI(title="Sign Language Recognizer API")

# Allow the React frontend (any origin during development; lock this down
# to your actual Vercel domain once deployed, same as ant-colony-sim)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, "r") as f:
    class_names = json.load(f)
print(f"Model loaded. Classes: {class_names}")


class PredictRequest(BaseModel):
    image_base64: str  # cropped hand image, base64-encoded (data URL or raw)


class PredictResponse(BaseModel):
    letter: str
    confidence: float
    is_confident: bool


@app.get("/health")
def health():
    return {"status": "ok", "num_classes": len(class_names)}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        # Handle both raw base64 and data URLs (e.g. "data:image/jpeg;base64,...")
        raw = req.image_base64
        if "," in raw:
            raw = raw.split(",", 1)[1]

        image_bytes = base64.b64decode(raw)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image = image.resize((IMG_SIZE, IMG_SIZE))

        batch = np.expand_dims(np.array(image, dtype="float32"), axis=0)

        preds = model.predict(batch, verbose=0)[0]
        top_idx = int(np.argmax(preds))
        confidence = float(preds[top_idx])

        return PredictResponse(
            letter=class_names[top_idx],
            confidence=confidence,
            is_confident=confidence >= CONFIDENCE_THRESHOLD,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")
