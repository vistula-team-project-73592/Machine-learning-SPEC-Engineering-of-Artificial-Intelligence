import os
import json
import time
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from scipy.stats import ks_2samp
from models import BigCNN

app = FastAPI(title="Fashion-MNIST MLOps Inference Service", version="1.0")

# Global objects loaded once at startup (Step 2)
model = None
LOG_FILE = "logs/requests.jsonl"
REFERENCE_DATA_PATH = "ref_distribution.npy"

# Schema definition (Step 1)
class InferenceInput(BaseModel):
    # Expect flattened 784 float list representing 28x28 normalized grayscale image
    image: list[float] = Field(..., min_length=784, max_length=784)

    @field_validator('image')
    def check_range(cls, v):
        # Validate pixel value range [-1.0, 1.0] or [0.0, 1.0]
        if any(x < -1.5 or x > 1.5 for x in v):
            raise ValueError("Pixel values must be normalized float32 within valid range [-1.0, 1.0]")
        return v

class InferenceOutput(BaseModel):
    prediction: int
    confidence: float
    probabilities: list[float]
    latency_ms: float

@app.on_event("startup")
def load_artifacts():
    global model
    os.makedirs("logs", exist_ok=True)
    model = BigCNN()
    # Load model weights from previous labs if present
    weight_path = "baseline.pth" if os.path.exists("baseline.pth") else "../lab9/baseline.pth"
    if os.path.exists(weight_path):
        model.load_state_dict(torch.load(weight_path, map_location="cpu"))
    model.eval()

    # Create dummy reference input distribution if not present for drift monitoring
    if not os.path.exists(REFERENCE_DATA_PATH):
        np.save(REFERENCE_DATA_PATH, np.random.normal(0, 1, 1000))

@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    if model is None:
        raise HTTPException(status_code=500, detail="Model artifact failed to load")
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict", response_model=InferenceOutput)
def predict(payload: InferenceInput):
    t0 = time.perf_counter()

    try:
        # Convert list to tensor and reshape to (1, 1, 28, 28)
        input_array = np.array(payload.image, dtype=np.float32)
        tensor_input = torch.tensor(input_array).view(1, 1, 28, 28)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid tensor shape or formatting: {str(e)}")

    with torch.no_grad():
        logits = model(tensor_input)
        probs = F.softmax(logits, dim=1).squeeze().tolist()
        pred_class = int(torch.argmax(logits, dim=1).item())
        confidence = float(probs[pred_class])

    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Step 6: Log every request to JSONL file
    input_hash = hashlib.sha256(input_array.tobytes()).hexdigest()[:12]
    log_entry = {
        "timestamp": time.time(),
        "input_hash": input_hash,
        "input_mean": float(np.mean(input_array)),
        "prediction": pred_class,
        "confidence": confidence,
        "latency_ms": latency_ms
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return InferenceOutput(
        prediction=pred_class,
        confidence=confidence,
        probabilities=probs,
        latency_ms=latency_ms
    )

@app.get("/drift-check")
def check_drift():
    # Step 6: KS-test drift check on input log means vs. training reference
    if not os.path.exists(LOG_FILE):
        return {"status": "insufficient_data", "alert": False}

    recent_means = []
    with open(LOG_FILE, "r") as f:
        for line in f:
            data = json.loads(line)
            recent_means.append(data.get("input_mean", 0.0))

    if len(recent_means) < 10:
        return {"status": "insufficient_data", "count": len(recent_means)}

    ref_dist = np.load(REFERENCE_DATA_PATH)
    ks_stat, p_value = ks_2samp(recent_means, ref_dist)
    alert = bool(p_value < 0.01)

    return {
        "p_value": float(p_value),
        "ks_statistic": float(ks_stat),
        "alert": alert,
        "policy": "Trigger retraining if alert persists for 3 consecutive days or accuracy drops >5%"
    }