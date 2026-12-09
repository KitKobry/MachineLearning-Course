import time
import numpy as np
import torch

def run(cfg):
    rows = []
    for n in cfg["matrix_sizes"]:
        a, b = torch.randn(n, n), torch.randn(n, n)
        _ = a @ b
        ts = []
        for _ in range(5):
            t = time.perf_counter(); _ = a @ b; ts.append(time.perf_counter()-t)
        sec = float(np.median(ts)); flops = 2.0*n**3
        rows.append({"workload":"matrix_multiplication","size":n,"time_seconds":sec,
                     "operations_or_bytes":flops,"achieved_flops_per_second":flops/sec,
                     "achieved_gflops":flops/sec/1e9})
    n = int(cfg["elementwise_elements"])
    x, y = torch.randn(n), torch.randn(n)
    _ = x+y; ts=[]
    for _ in range(10):
        t=time.perf_counter(); z=x+y; _=z[0].item(); ts.append(time.perf_counter()-t)
    sec=float(np.median(ts)); byte_count=3*4*n
    rows.append({"workload":"elementwise_add","size":n,"time_seconds":sec,
                 "operations_or_bytes":byte_count,
                 "estimated_memory_bandwidth_bytes_per_second":byte_count/sec,
                 "estimated_memory_bandwidth_gb_per_second":byte_count/sec/1e9})
    return rows
