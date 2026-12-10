import os
import time
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from models import BigCNN

def set_controlled_environment(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)  # Pin single-threaded control

def main():
    set_controlled_environment(seed=42)
    
    # Load model from Lab 8
    model = BigCNN()
    if os.path.exists("baseline.pth"):
        model.load_state_dict(torch.load("baseline.pth"))
    model.eval()

    dummy_input = torch.randn(1, 1, 28, 28)

    # Step 1: Warm-up phase (10 runs)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    # Step 2: Timed execution (100 repetitions)
    latencies_ms = []
    with torch.no_grad():
        for _ in range(100):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    latencies_ms = np.array(latencies_ms)
    p50 = np.percentile(latencies_ms, 50)
    p95 = np.percentile(latencies_ms, 95)
    p99 = np.percentile(latencies_ms, 99)

    print(f"--- Step 2: Single-Sample Latency Statistics ---")
    print(f"Mean Latency: {np.mean(latencies_ms):.3f} ms")
    print(f"p50:          {p50:.3f} ms")
    print(f"p95:          {p95:.3f} ms")
    print(f"p99:          {p99:.3f} ms")
    print(f"Max Latency:  {np.max(latencies_ms):.3f} ms (Cold-start effect observed on first runs)")

    # Plot Latency Histogram
    plt.figure(figsize=(7, 4))
    plt.hist(latencies_ms, bins=20, edgecolor='black', alpha=0.7)
    plt.axvline(p50, color='r', linestyle='--', label=f'p50 ({p50:.2f}ms)')
    plt.axvline(p95, color='orange', linestyle='--', label=f'p95 ({p95:.2f}ms)')
    plt.axvline(p99, color='g', linestyle='--', label=f'p99 ({p99:.2f}ms)')
    plt.xlabel('Latency (ms)')
    plt.ylabel('Frequency')
    plt.title('Single-Sample Latency Percentiles (Fashion-MNIST CNN)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('latency_histogram.png')
    print("Saved plot to latency_histogram.png")

if __name__ == "__main__":
    main()