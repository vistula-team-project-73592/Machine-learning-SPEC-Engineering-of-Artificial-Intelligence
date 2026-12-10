import os
import time
import numpy as np
import torch
import onnxruntime as ort
from models import BigCNN

def main():
    torch.set_num_threads(1)
    dummy_input_pt = torch.randn(1, 1, 28, 28)
    dummy_input_np = dummy_input_pt.numpy()

    # PyTorch setup
    pt_model = BigCNN()
    if os.path.exists("baseline.pth"):
        pt_model.load_state_dict(torch.load("baseline.pth"))
    pt_model.eval()

    # ONNX setup
    if not os.path.exists("baseline.onnx"):
        torch.onnx.export(pt_model, dummy_input_pt, "baseline.onnx", opset_version=13)
    ort_session = ort.InferenceSession("baseline.onnx", providers=["CPUExecutionProvider"])

    # Benchmark PyTorch
    with torch.no_grad():
        for _ in range(10): _ = pt_model(dummy_input_pt)  # Warmup
    pt_times = []
    with torch.no_grad():
        for _ in range(100):
            t0 = time.perf_counter()
            _ = pt_model(dummy_input_pt)
            pt_times.append((time.perf_counter() - t0) * 1000.0)

    # Benchmark ONNX Runtime
    for _ in range(10): _ = ort_session.run(None, {"input": dummy_input_np})  # Warmup
    ort_times = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = ort_session.run(None, {"input": dummy_input_np})
        ort_times.append((time.perf_counter() - t0) * 1000.0)

    pt_mean, pt_std = np.mean(pt_times), np.std(pt_times)
    ort_mean, ort_std = np.mean(ort_times), np.std(ort_times)
    diff = abs(pt_mean - ort_mean)

    print("--- Step 7: PyTorch vs ONNX Runtime ---")
    print(f"PyTorch Latency:      {pt_mean:.3f} ms ± {pt_std:.3f} ms")
    print(f"ONNX Runtime Latency: {ort_mean:.3f} ms ± {ort_std:.3f} ms")
    print(f"Absolute Difference:  {diff:.3f} ms")

    if diff > (pt_std + ort_std):
        print("Verdict: The performance difference is STATISTICALLY SIGNIFICANT (exceeds noise).")
    else:
        print("Verdict: The performance difference is WITHIN RUN-TO-RUN VARIATION (noise).")

if __name__ == "__main__":
    main()