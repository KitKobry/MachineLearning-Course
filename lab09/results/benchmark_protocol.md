# Benchmark protocol\n\n```json\n{
  "workload": "single-sample Fashion-MNIST CNN inference",
  "seed": 42,
  "warmup_runs": 10,
  "repetitions": 100,
  "batch_sizes": [
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128
  ],
  "thread_counts": [
    1,
    2,
    4,
    8,
    "max"
  ],
  "hardware": {
    "platform": "Windows-10-10.0.26300-SP0",
    "processor": "AMD64 Family 23 Model 24 Stepping 1, AuthenticAMD",
    "logical_cpu_count": 8,
    "torch_version": "2.3.1+cpu",
    "torch_threads_default": 4
  },
  "controlled_conditions": "Connect laptop to power, close unnecessary apps, keep power mode fixed."
}\n```\n