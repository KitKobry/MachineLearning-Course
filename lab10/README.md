# Lab 10 — Deployment and MLOps

This folder is self-contained as a lab deliverable. It reuses the existing project artifacts without copying them:
- ONNX model: `../lab08/results/baseline.onnx`
- Fashion-MNIST data: `../data/FashionMNIST`

Run all commands from the repository root (`D:\ML_Labs`) using the existing `.venv`.

## 1. Install only if needed

The project root already has the required dependencies. This lab uses `fastapi`, `uvicorn`, `onnxruntime`, `numpy`, `scipy`, `torch`, `torchvision`, `pytest`, `httpx`, and `locust`.

## 2. Run the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn lab10.src.app:app --host 127.0.0.1 --port 8000
```

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Prediction (PowerShell example creates a normalized 28x28 zero image):

```powershell
$body = @{ image = (0..27 | ForEach-Object { ,([double[]](0..27 | ForEach-Object { 0.0 })) }) } | ConvertTo-Json -Depth 6
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body
```

The API accepts a `28 x 28` nested array of grayscale values in `[0, 1]`. It returns 10 softmax class probabilities.

## 3. Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest .\lab10\tests -v
```

The regression test evaluates the first fixed 1,000 Fashion-MNIST test images. The threshold is based on Lab 8 baseline accuracy:
`0.9113 - 0.02 = 0.8913`.

The test downloads Fashion-MNIST if it is not already present.

## 4. Locust load test

Start the API in one terminal. In a second terminal, from repository root:

```powershell
.\.venv\Scripts\python.exe -m locust -f .\lab10\load_test\locustfile.py --host http://127.0.0.1
```

Open `http://localhost:8089` and run separate tests with users/spawn rates:
- 1 user
- 10 users
- 50 users
- 100 users

Save the Locust CSV output into `lab10/results/` and record p50, p95, p99 in `report.md`. Compare online p50/p95/p99 with Lab 9 offline latency (single-sample p50 1.795 ms, p95 2.921 ms, p99 3.279 ms). These are different measurement contexts; discuss server/network/serialization overhead.

## 5. Monitoring and drift

Each successful or rejected prediction request is appended to `lab10/logs/requests.jsonl` with timestamp, SHA-256 input hash, prediction, confidence, latency, and status.

Create a reference distribution from the training split:

```powershell
.\.venv\Scripts\python.exe -m lab10.src.prepare_reference
```

Run the drift check:

```powershell
.\.venv\Scripts\python.exe -m lab10.src.drift_monitor
```

Simulate drift by shifting input pixels:

```powershell
.\.venv\Scripts\python.exe -m lab10.src.simulate_drift
```

The KS alert threshold is `p < 0.01`. The reference file is generated from up to 10,000 training images and stored under `lab10/monitoring/`.

## 6. CI

GitHub only discovers workflows in the repository-root `.github/workflows/` directory. This package includes a template at `lab10/.github/workflows/ci.yml`; copy it to `.github/workflows/ci.yml` in the repository root (the root folder was created earlier). GitHub Actions then runs tests on each push and pull request. A manual workflow dispatch supports an optional deliberate failure demonstration:
- Run workflow manually with `demonstrate_failure = false` for a passing run.
- Run again with `demonstrate_failure = true` to intentionally fail the final demonstration step.
- Run with `false` again to produce a passing run.

The deliberately failing run is for evidence only; do not leave the default workflow failing.

## 7. Retraining policy and technical debt

See `monitoring/retraining_policy.md` and `report.md`. The policy follows the assignment:
- Trigger retraining if drift alerts occur for 3 consecutive days, or
- measured accuracy drops by more than 5% relative to the validated baseline.

## Project layout

```text
lab10/
├── .github/workflows/ci.yml  # copy this to repository-root .github/workflows/
├── load_test/locustfile.py
├── logs/.gitkeep
├── monitoring/
│   ├── drift_monitor.py
│   ├── reference_stats.npz   # generated locally
│   └── retraining_policy.md
├── report.md
├── results/.gitkeep
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── config.py
│   ├── inference.py
│   ├── prepare_reference.py
│   └── simulate_drift.py
└── tests/
    ├── conftest.py
    ├── test_api.py
    ├── test_preprocessing.py
    └── test_regression.py
```
