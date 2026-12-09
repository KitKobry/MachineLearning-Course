# Lab 9: Benchmarking and Acceleration Concepts

**Student:** Bohdan Nikolenko
**Course:** Machine Learning

## 1. Benchmark Protocol

The benchmark was performed using the Fashion-MNIST CNN model from Lab 7.

The following protocol was established before measurements:

- Workload: single-sample Fashion-MNIST CNN inference.
- Random seed: 42.
- Warm-up runs: 10.
- Latency repetitions: 100.
- Throughput batch sizes: 1, 2, 4, 8, 16, 32, 64, 128.
- CPU thread counts: 1, 2, 4, 8, and maximum available.
- Device: CPU.
- Timing method: Python `time.perf_counter()`.
- Laptop connected to power; unnecessary applications closed.
- The first model invocation was recorded separately as cold-start latency.

### Hardware and software environment

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 5 3500U |
| Physical cores | 4 |
| Logical processors | 8 |
| Base frequency | 2.1 GHz |
| Maximum boost frequency | Up to 3.7 GHz |
| RAM | 8 GB DDR4-2400 (2 × 4 GB modules) |
| Operating system | Windows 10 |
| PyTorch | 2.3.1+cpu |
| Execution device | CPU |

## 2. Single-Sample Latency

The benchmark performed 100 measurements after 10 warm-up runs.

| Metric | Result |
|---|---:|
| Cold-start latency | 344.125 ms |
| Mean latency | 1.909 ms |
| Standard deviation | 0.404 ms |
| p50 | 1.795 ms |
| p95 | 2.921 ms |
| p99 | 3.279 ms |
| Minimum | 1.495 ms |
| Maximum | 3.324 ms |

The cold-start latency is significantly higher than steady-state latency. This is expected because the first invocation includes initialization and runtime overhead that is not present in subsequent warmed-up calls.

The p95 and p99 values are higher than the median, indicating occasional slower inference calls.

![Single-sample latency histogram](figures/latency_histogram.png)

## 3. Throughput Scaling

Throughput was measured for batch sizes from 1 to 128, with 30 repetitions for each batch size.

| Batch size | Mean batch latency (ms) | Throughput (images/s) |
|---:|---:|---:|
| 1 | 1.506 | 664.18 |
| 2 | 2.498 | 800.65 |
| 4 | 3.135 | 1275.74 |
| 8 | 4.808 | 1663.98 |
| 16 | 8.024 | 1994.07 |
| 32 | 22.751 | 1406.55 |
| 64 | 29.172 | 2193.85 |
| 128 | 53.553 | 2390.13 |

The highest measured throughput was approximately 2390 images per second at batch size 128.

Throughput generally increased with batch size, although a noticeable decrease occurred at batch size 32. This non-monotonic result may be caused by measurement variability, CPU scheduling, cache behavior, or background system activity.

The experiment did not establish a definitive throughput saturation point. The largest tested batch size still produced the highest throughput.

![Throughput scaling](figures/throughput.png)

## 4. CPU Thread Scaling

The experiment compared inference latency using different PyTorch CPU thread counts.

| Threads | Mean latency (ms) | Speedup |
|---:|---:|---:|
| 1 | 1.706 | 1.000× |
| 2 | 1.668 | 1.023× |
| 4 | 1.595 | 1.070× |
| 8 | 1.706 | 1.000× |
| max (8) | 1.672 | 1.020× |

Four threads produced the lowest measured mean latency, with approximately 1.07× speedup compared with one thread.

Increasing the thread count did not produce proportional speedup. The workload is relatively small, so thread scheduling, synchronization, and parallelization overhead can offset the benefits of additional threads.

The 8-thread and maximum-thread configurations are equivalent on this machine because the CPU exposes eight logical processors.

![CPU thread scaling](figures/thread_scaling.png)

## 5. Roofline-Style Experiment

### Matrix multiplication

Matrix multiplication was measured for five matrix sizes. Achieved performance was calculated using:

`FLOP/s = 2 * n^3 / time`

| Matrix size | Time (s) | Achieved performance (GFLOP/s) |
|---:|---:|---:|
| 128 | 0.000104 | 40.25 |
| 256 | 0.000913 | 36.75 |
| 512 | 0.005930 | 45.27 |
| 1024 | 0.040809 | 52.62 |
| 2048 | 0.232599 | 73.86 |

The highest measured performance was approximately 73.86 GFLOP/s for a matrix size of 2048.

The Ryzen 5 3500U supports four physical cores, a maximum boost frequency of 3.7 GHz, and the Zen-family CPU architecture.

For a simplified theoretical FP32 peak estimate, assuming 16 floating-point operations per cycle per core:

`4 cores * 16 FLOPs/cycle * 3.7 GHz = 236.8 GFLOP/s`

This is an architectural upper-bound estimate, not a sustained measured CPU frequency or guaranteed application performance.

The largest matrix multiplication achieved approximately 31.2% of this simplified theoretical peak.

Matrix multiplication has relatively high computational intensity because it performs many arithmetic operations for the data transferred. Therefore, it is classified as predominantly compute-bound in this experiment.

### Element-wise addition

The element-wise addition benchmark used 10,000,000 FP32 elements.

The estimated memory bandwidth was calculated using:

`Bandwidth = 3 * 4 * N / time`

| Metric | Result |
|---|---:|
| Number of elements | 10,000,000 |
| Estimated bytes transferred | 120,000,000 |
| Median execution time | 0.008815 s |
| Estimated bandwidth | 13.61 GB/s |

Element-wise addition performs very little computation relative to the amount of data accessed. It is therefore classified as predominantly memory-bound.

The processor supports two memory channels and DDR4 memory up to 2400 MT/s. A theoretical dual-channel bandwidth of 38.4 GB/s can be calculated from these specifications. However, the actual active memory-channel configuration was not independently verified, so this value is only a conditional theoretical reference.

The measured 13.61 GB/s represents the result of this particular experiment, not the theoretical maximum memory bandwidth.

### Roofline conclusion

The two workloads demonstrate different performance characteristics:

- Matrix multiplication is predominantly compute-bound.
- Element-wise addition is predominantly memory-bound.

This illustrates why hardware acceleration depends on the relationship between computational work and memory traffic, rather than processor frequency alone.

## 6. Energy and Carbon Estimation

CodeCarbon was used to estimate emissions for one training run and one inference run.

### Training

| Metric | Result |
|---|---:|
| Epochs | 1 |
| Training steps | 469 |
| Duration | 172.016 s |
| Estimated emissions | 0.000294412 kg CO₂eq |

This corresponds to approximately 0.294 g CO₂eq.

### Inference

| Metric | Result |
|---|---:|
| Samples | 1000 |
| Duration | 0.738 s |
| Estimated emissions | 0.000001264 kg CO₂eq |

This corresponds to approximately 0.00126 g CO₂eq.

Training produced a higher estimated carbon footprint because it involved repeated forward passes, backpropagation, and optimizer updates.

These values are estimates rather than direct measurements of wall-power consumption. CodeCarbon relies on hardware power models and electricity-emission assumptions. Background activity, power management, temperature, and the actual hardware configuration can affect accuracy.

## 7. PyTorch vs ONNX Runtime

Both runtimes were evaluated using the same single-sample input shape `(1, 1, 28, 28)`, 10 warm-up runs, and 100 repetitions.

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| p50 latency | 1.537 ms | 0.727 ms |
| p95 latency | 1.867 ms | 0.987 ms |
| Standard deviation | 0.176 ms | 0.115 ms |

ONNX Runtime achieved approximately 2.11× lower median latency than PyTorch.

The median latency decreased by approximately 52.7%.

The absolute median difference was 0.809 ms, while the combined standard deviation was approximately 0.210 ms. The observed difference therefore exceeded this descriptive variability estimate.

Numerical validation also showed strong agreement:

- Maximum absolute output difference: `1.9073486e-06`.
- Required tolerance: `1e-4`.
- Output validation: passed.

The results indicate that ONNX Runtime provided faster inference for this model on the tested CPU while preserving numerical agreement within the required tolerance.

The variability comparison is descriptive and should not be interpreted as a formal statistical significance test.

## 8. Conclusion

This laboratory evaluated inference latency, throughput scaling, CPU thread scaling, compute and memory performance, energy and carbon estimates, and runtime differences between PyTorch and ONNX Runtime.

The main findings were:

1. The model achieved a median single-sample latency of approximately 1.795 ms after warm-up.
2. Throughput increased with batch size and reached approximately 2390 images per second at batch size 128.
3. Increasing CPU thread count did not provide linear speedup. Four threads produced the best measured latency.
4. Matrix multiplication reached approximately 73.86 GFLOP/s, while element-wise addition achieved an estimated memory bandwidth of 13.61 GB/s.
5. CodeCarbon estimated approximately 0.294 g CO₂eq for one training epoch and 0.00126 g CO₂eq for 1000 inference samples.
6. ONNX Runtime achieved approximately 2.11× lower median inference latency than PyTorch, with output differences remaining within the required tolerance.

The experiments demonstrate that benchmark results depend on workload characteristics, memory traffic, parallelization overhead, runtime implementation, and hardware constraints.

All measurements were collected on the same laptop to maintain consistent experimental conditions.
