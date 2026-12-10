import os
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from models import BigCNN

def main():
    model = BigCNN()
    if os.path.exists("baseline.pth"):
        model.load_state_dict(torch.load("baseline.pth"))
    model.eval()

    # --- Step 3: Batch Size Scaling ---
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    throughputs = []

    print("--- Step 3: Throughput vs Batch Size ---")
    with torch.no_grad():
        for b in batch_sizes:
            dummy_batch = torch.randn(b, 1, 28, 28)
            # Warmup
            for _ in range(5):
                _ = model(dummy_batch)
            
            t0 = time.perf_counter()
            runs = 50
            for _ in range(runs):
                _ = model(dummy_batch)
            elapsed = time.perf_counter() - t0
            
            total_samples = b * runs
            fps = total_samples / elapsed
            throughputs.append(fps)
            print(f"Batch Size {b:<3}: {fps:.2f} samples/sec")

    # --- Step 4: Multi-Threading Speedup ---
    max_threads = os.cpu_count() or 4
    thread_counts = [1, 2, 4, 8]
    if max_threads not in thread_counts and max_threads > 1:
        thread_counts.append(max_threads)
    thread_counts = sorted(list(set([t for t in thread_counts if t <= max_threads])))

    dummy_input = torch.randn(64, 1, 28, 28)
    latencies_thread = []

    print(f"\n--- Step 4: Thread Scaling (Max Cores: {max_threads}) ---")
    with torch.no_grad():
        for t in thread_counts:
            torch.set_num_threads(t)
            # Warmup
            for _ in range(5):
                _ = model(dummy_input)
            
            t0 = time.perf_counter()
            runs = 30
            for _ in range(runs):
                _ = model(dummy_input)
            elapsed = time.perf_counter() - t0
            avg_time = elapsed / runs
            latencies_thread.append(avg_time)
            print(f"Threads {t:<2}: Average Batch Time = {avg_time*1000:.2f} ms")

    base_time = latencies_thread[0]
    actual_speedup = [base_time / t_time for t_time in latencies_thread]
    ideal_speedup = [t / thread_counts[0] for t in thread_counts]

    # Plot Scaling Results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(batch_sizes, throughputs, marker='o', color='b')
    ax1.set_xscale('log', base=2)
    ax1.set_xlabel('Batch Size')
    ax1.set_ylabel('Throughput (samples/sec)')
    ax1.set_title('Throughput vs. Batch Size')
    ax1.grid(True)

    ax2.plot(thread_counts, actual_speedup, marker='s', label='Measured Speedup', color='g')
    ax2.plot(thread_counts, ideal_speedup, linestyle='--', label='Ideal Linear Speedup', color='r')
    ax2.set_xlabel('CPU Thread Count')
    ax2.set_ylabel('Speedup Factor')
    ax2.set_title('Multi-Thread CPU Speedup')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('throughput_and_threading.png')
    print("\nSaved scaling plots to throughput_and_threading.png")

if __name__ == "__main__":
    main()