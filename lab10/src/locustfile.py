from locust import HttpUser, task, between
import random

class InferenceUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task
    def predict_image(self):
        # Generate a dummy input payload
        payload = {"image": [random.uniform(-1.0, 1.0) for _ in range(784)]}
        self.client.post("/predict", json=payload)