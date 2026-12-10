import os
import pytest
import numpy as np
import torch
from fastapi.testclient import TestClient
from main import app
from models import BigCNN, get_dataloaders

client = TestClient(app)

# Step 3: Preprocessing Unit Test
def test_preprocessing_shape():
    raw_input = [0.0] * 784
    arr = np.array(raw_input, dtype=np.float32)
    tensor = torch.tensor(arr).view(1, 1, 28, 28)
    assert tensor.shape == (1, 1, 28, 28)

# Step 3: API Unit Tests
def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_validation_error():
    # Sending wrong input dimension (700 elements instead of 784)
    response = client.post("/predict", json={"image": [0.0] * 700})
    assert response.status_code == 422 or response.status_code == 400

def test_predict_valid_input():
    sample_image = [0.1] * 784
    response = client.post("/predict", json={"image": sample_image})
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert len(data["probabilities"]) == 10

# Step 3: Regression Test (Lab 8 baseline accuracy - 0.02 threshold)
def test_model_accuracy_regression():
    weight_path = "baseline.pth" if os.path.exists("baseline.pth") else "../lab9/baseline.pth"
    if not os.path.exists(weight_path):
        pytest.skip("baseline.pth model file not found for regression test")

    model = BigCNN()
    model.load_state_dict(torch.load(weight_path, map_location="cpu"))
    model.eval()

    _, test_loader = get_dataloaders(batch_size=100)
    correct = 0
    total = 0

    with torch.no_grad():
        for i, (images, labels) in enumerate(test_loader):
            if total >= 1000:
                break
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = correct / total
    # Threshold: set to baseline accuracy (e.g., 0.88) minus 0.02
    threshold = 0.86
    assert acc >= threshold, f"Regression failure: Model accuracy {acc:.4f} is below threshold {threshold}"