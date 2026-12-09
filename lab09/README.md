# Lab 9 — Benchmarking and acceleration concepts

Extract `lab09/` into the existing repository root `D:\ML_Labs`.

**Do not replace or create another root `requirements.txt`.** The existing root requirements already include PyTorch, torchvision, ONNX Runtime, PyYAML, matplotlib, pandas, and CodeCarbon. Keep the existing `.venv`, `data/`, `lab07/`, and `lab08/`.

Run from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip show codecarbon
.\.venv\Scripts\python.exe .\lab09\src\main.py
```

If a dependency is missing, install using the existing root file:
` .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt `

The script reuses `lab07/results/baseline.pt` and `lab08/results/baseline.onnx`. Fashion-MNIST is read from the existing root `data/` folder (downloaded only if needed).

Outputs: protocol, latency percentiles, throughput, thread scaling, roofline, CodeCarbon estimates, ONNX comparison, summary JSON, and plots under `lab09/results/` and `lab09/figures/`.

Benchmark values are machine-dependent estimates. Connect the laptop to power, close unnecessary apps, and avoid changing power mode during measurements.
