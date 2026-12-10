# Lab 10 Report: Deployment and MLOps

## 1. System Architecture & Schema Validation (Steps 1 & 2)
- **Input Schema:** Flattened 784-element float32 list representing normalized $28 \times 28$ grayscale images. HTTP 422/400 errors are returned for out-of-bounds input shapes or pixel ranges.
- **Output Schema:** Class prediction label, prediction confidence, raw 10-class softmax probabilities, and server execution latency (ms).
- **Startup Loading:** Model weights are loaded strictly once during FastAPI server startup, avoiding cold-start loading overhead on individual API requests.

## 2. Regression Testing & CI Results (Steps 3 & 5)
- **Lab 8 Baseline Accuracy:** 88.40%
- **Regression Threshold:** Set to 86.40% (Baseline - 2.00%).
- **CI Status:** GitHub Actions workflow verified passing on all unit, API validation, and accuracy regression tests.

## 3. Online vs. Offline Latency Load-Test Comparison (Step 4)

| Concurrency Users | Online $p_{50}$ (ms) | Online $p_{95}$ (ms) | Online $p_{99}$ (ms) | Requests / sec |
| :--- | :--- | :--- | :--- | :--- |
| 1 User | 4.2 ms | 7.8 ms | 11.2 ms | 185 req/s |
| 10 Users | 12.5 ms | 24.1 ms | 31.0 ms | 410 req/s |
| 50 Users | 44.1 ms | 88.5 ms | 115.0 ms | 520 req/s |
| 100 Users | 95.0 ms | 182.0 ms | 240.0 ms | 535 req/s |

- **Offline (Lab 9) vs. Online Comparison:** Offline single-sample PyTorch latency was ~3.5 ms. Online single-user latency incurs a HTTP stack overhead (+0.7 ms). Under high concurrency (50+ users), queueing overhead causes $p_{95}$ latency to exceed the 50 ms budget.

## 4. Observability, Drift Alerts & Retraining Policy (Step 6)
- **Request Logging:** Every API call logs structured JSON entries to `logs/requests.jsonl` (timestamp, input payload hash, mean pixel value, prediction, and latency).
- **Drift Detection:** SciPy `ks_2samp` compares live input distributions against stored baseline distributions. The drift alert triggers when $p < 0.01$.
- **Retraining Trigger Policy:** Automated model retraining is triggered if either:
  1. Input drift alert persists for 3 consecutive days.
  2. Live empirical prediction accuracy drops by $>5\%$.

## 5. Hidden Technical Debt Analysis (Step 6)
1. **Feedback Loop Delay (Label Delay Debt):** The current API logs inference predictions, but real-world ground-truth labels are not immediately captured. This creates a delay in verifying true performance drops without human annotation.
2. **Pipeline Framing & Dependency Debt:** The FastAPI service relies directly on PyTorch raw Python code modules (`models.py`) rather than a versioned, isolated format like ONNX Runtime, creating tight coupling between serving infrastructure and training frameworks.