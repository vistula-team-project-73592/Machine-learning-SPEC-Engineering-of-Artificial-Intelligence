import time
import torch

def measure_gemm_flops():
    sizes = [128, 256, 512, 1024, 2048]
    print(f"{'Matrix Size (N)':<16} | {'Time (s)':<12} | {'Achieved GFLOP/s':<16}")
    print("-" * 50)
    for N in sizes:
        A = torch.randn(N, N)
        B = torch.randn(N, N)
        
        # Warmup
        for _ in range(3):
            _ = torch.matmul(A, B)
            
        t0 = time.perf_counter()
        runs = 10
        for _ in range(runs):
            _ = torch.matmul(A, B)
        t_avg = (time.perf_counter() - t0) / runs
        
        # 2 * N^3 operations per GEMM
        flops = 2.0 * (N ** 3)
        gflops = (flops / t_avg) / 1e9
        print(f"{N:<16} | {t_avg:<12.5f} | {gflops:<16.2f}")

def measure_memory_bandwidth():
    num_elements = [1000000, 10000000, 50000000]
    print(f"\n{'Elements (N)':<16} | {'Time (s)':<12} | {'Achieved Bandwidth (GB/s)':<25}")
    print("-" * 60)
    for N in num_elements:
        X = torch.randn(N, dtype=torch.float32)
        Y = torch.randn(N, dtype=torch.float32)
        
        # Warmup
        for _ in range(3):
            Z = X + Y
            
        t0 = time.perf_counter()
        runs = 20
        for _ in range(runs):
            Z = X + Y
        t_avg = (time.perf_counter() - t0) / runs
        
        # Elementwise add: read X, read Y, write Z = 3 arrays * 4 bytes/float32
        bytes_transferred = 3.0 * 4.0 * N
        gbps = (bytes_transferred / t_avg) / 1e9
        print(f"{N:<16} | {t_avg:<12.5f} | {gbps:<25.2f}")

def main():
    print("--- Step 5: Roofline-Style Microbenchmarks ---\n")
    print("1. Matrix Multiplication (GEMM):")
    measure_gemm_flops()
    
    print("\n2. Element-wise Vector Addition:")
    measure_memory_bandwidth()

if __name__ == "__main__":
    main()