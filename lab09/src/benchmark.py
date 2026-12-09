import json, os, platform, statistics, time
from pathlib import Path
import numpy as np
import torch

def timed(fn):
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1000.0

def summary(values):
    a = np.asarray(values, dtype=float)
    return {"count": int(a.size), "mean_ms": float(a.mean()),
            "std_ms": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)),
            "min_ms": float(a.min()), "max_ms": float(a.max())}

def latency(model, sample, warmup, reps):
    model.eval()
    with torch.inference_mode():
        cold = timed(lambda: model(sample))
        for _ in range(warmup): model(sample)
        values = [timed(lambda: model(sample)) for _ in range(reps)]
    out = summary(values)
    out.update({"cold_start_ms": cold, "warmup_runs": warmup, "repetitions": reps})
    return out, values

def throughput(model, batch, sizes, warmup, reps):
    rows = []
    model.eval()
    with torch.inference_mode():
        for n in sizes:
            x = batch[:n]
            for _ in range(warmup): model(x)
            vals = [timed(lambda: model(x)) for _ in range(reps)]
            avg = statistics.mean(vals)
            rows.append({"batch_size": n, "mean_batch_latency_ms": avg,
                         "latency_ms_per_image": avg/n,
                         "throughput_images_per_second": n/(avg/1000),
                         "repetitions": reps})
    return rows

def thread_scaling(model, sample, counts, warmup, reps):
    original = torch.get_num_threads()
    max_threads = os.cpu_count() or original
    rows = []
    try:
        for c in counts:
            n = max_threads if c == "max" else int(c)
            torch.set_num_threads(n)
            model.eval()
            with torch.inference_mode():
                for _ in range(warmup): model(sample)
                vals = [timed(lambda: model(sample)) for _ in range(reps)]
            rows.append({"requested_threads": str(c), "threads": n,
                         "mean_latency_ms": float(np.mean(vals)),
                         "p50_latency_ms": float(np.percentile(vals, 50))})
    finally:
        torch.set_num_threads(original)
    base = next((r["mean_latency_ms"] for r in rows if r["threads"] == 1), None)
    for r in rows:
        r["speedup_vs_one_thread"] = base/r["mean_latency_ms"] if base else None
        r["ideal_linear_speedup"] = r["threads"]
    return rows

def hardware_info():
    return {"platform": platform.platform(), "processor": platform.processor() or "Not reported",
            "logical_cpu_count": os.cpu_count(), "torch_version": torch.__version__,
            "torch_threads_default": torch.get_num_threads()}

def write_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")

def write_csv(rows, path):
    import csv
    if not rows: return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
