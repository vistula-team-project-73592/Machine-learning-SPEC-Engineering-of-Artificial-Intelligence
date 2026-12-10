import numpy as np
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def run_drift_simulation():
    print("--- Simulating Out-Of-Distribution (Shifted) Input Drift ---")
    # Send 50 shifted samples (mean shifted from 0.0 to 1.2)
    for _ in range(50):
        shifted_image = np.random.normal(1.2, 0.5, 784).tolist()
        client.post("/predict", json={"image": shifted_image})

    # Query drift endpoint
    response = client.get("/drift-check")
    data = response.json()
    print(f"Drift Check Result:")
    print(f"  p-value:      {data.get('p_value')}")
    print(f"  KS Statistic: {data.get('ks_statistic')}")
    print(f"  Drift Alert:  {data.get('alert')}")
    print(f"  Policy:       {data.get('policy')}")

if __name__ == "__main__":
    run_drift_simulation()