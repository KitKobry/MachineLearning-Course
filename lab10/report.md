# Lab 10 вЂ” Deployment and MLOps

**Student:** Bohdan Nikolenko
**Course:** Machine Learning

## 1. Final model artifact and schemas

Selected artifact: `lab08/results/baseline.onnx` (Fashion-MNIST baseline).

Lab 8 recorded baseline accuracy of 0.9113 on the full 10,000-image test set. ONNX export validation reported a maximum absolute output difference of `3.8147e-06`, below the `0.0001` tolerance.

The Lab 10 regression threshold is:

`0.9113 - 0.02 = 0.8913` (89.13%).

**Input schema:**
- One grayscale image with shape `28 Г— 28`.
- Input values are `float32` in the range `[0, 1]`.
- The inference service applies the same normalization as Lab 8: mean `0.2860`, standard deviation `0.3530`.
- The model receives a tensor with shape `(1, 1, 28, 28)`.

**Output schema:**
- Predicted class (0вЂ“9).
- Confidence score.
- Probability vector containing 10 class probabilities.

## 2. FastAPI inference service

Implemented:
- `GET /health` reports whether the ONNX session is loaded.
- `POST /predict` validates dimensions, finite values, and input range.
- The ONNX Runtime session is created once during application startup.
- Invalid image shape or range returns HTTP 400 with a clear error message.
- The API returns predicted class, confidence, class probabilities, and server-side latency.

Run command:

`python -m uvicorn lab10.src.app:app --host 127.0.0.1 --port 8000`

## 3. Automated tests

The pytest suite includes:
- Preprocessing tests for shape, dtype, range, normalization, and non-finite values.
- API tests for health, valid prediction, and invalid inputs.
- Regression test on the first fixed 1,000 Fashion-MNIST test images.

**Results:**
- Full test suite: 9 passed, 0 failed.
- Regression accuracy: **0.9210 (92.10%)**.
- Required regression threshold: 0.8913 (89.13%).
- Regression margin above threshold: 2.97 percentage points.

The regression test passed successfully.

## 4. Online load testing

Locust was used to test the `/predict` endpoint at four concurrency levels. Each test ran for 30 seconds.

| Concurrent users | Requests | Failures | p50 (ms) | p95 (ms) | p99 (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 188 | 0 | 12 | 17 | 46 |
| 10 | 1,796 | 0 | 13 | 40 | 74 |
| 50 | 5,739 | 0 | 68 | 190 | 240 |
| 100 | 6,404 | 0 | 260 | 380 | 430 |

All four load tests completed with zero failed requests.

### Comparison with Lab 9 offline benchmarks

Lab 9 measured model inference separately from HTTP request handling:

| Benchmark | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|
| Lab 9 offline latency | 1.795 | 2.921 | 3.279 |
| Lab 9 ONNX comparison | 0.727 | 0.987 | Not recorded |
| Lab 10 API, 1 user | 12 | 17 | 46 |

The online API latency is higher because it includes HTTP handling, JSON serialization, request validation, and client/server scheduling. Therefore, online and offline measurements are not directly equivalent.

Latency increased under higher concurrency, reaching a p95 of 380 ms at 100 concurrent users. This indicates that the service handles the tested workload without failures, but response times degrade under heavy load.

## 5. CI pipeline

A GitHub Actions workflow is configured at `.github/workflows/ci.yml`.

It:
- Runs on pushes and pull requests targeting `main`.
- Sets up Python 3.11.
- Installs the required dependencies.
- Executes the Lab 10 pytest suite.
- Supports a manual `workflow_dispatch` input named `demonstrate_failure` for an intentional failing-run demonstration.

**CI evidence:** Add the GitHub Actions run links or screenshots after verifying:
- One normal successful workflow run.
- One manually triggered intentional failure.

The intentional failure is a demonstration of CI failure reporting, not a failure of the actual test suite.

## 6. Monitoring and drift detection

Each prediction request is logged to `lab10/logs/requests.jsonl` with:
- Timestamp.
- SHA-256 input hash.
- Per-image mean and standard deviation.
- Prediction and confidence.
- Request latency.
- Request status.

Raw images are not stored in the request log.

A reference distribution of per-image mean pixel intensity was created from 10,000 Fashion-MNIST training images. A synthetic recent batch was generated to simulate a brightness/contrast distribution shift.

The two-sample KolmogorovвЂ“Smirnov test produced:

| Metric | Result |
|---|---:|
| Reference samples | 10,000 |
| Simulated recent samples | 10,000 |
| KS statistic | 0.7504 |
| p-value | 0.0 (reported by the numerical output) |
| Alert threshold | p < 0.01 |
| Drift alert | TRUE |

The reported p-value is below the numerical reporting precision of the output. The drift alert was successfully triggered.

Evidence is saved in `lab10/monitoring/drift_result.json`.

This experiment demonstrates detection of a simulated input-distribution shift. It does not by itself prove a decrease in model accuracy.

## 7. Retraining policy and technical debt

### Retraining policy

A retraining review is triggered by:
- Drift alerts on three consecutive days, or
- An accuracy drop greater than 5 percentage points.

Retraining is not automatic. A new model must pass the fixed regression test and be versioned before deployment.

### Sources of hidden technical debt

1. **Preprocessing and artifact coupling:** The API depends on the exact preprocessing parameters used during training and a specific relative path to the ONNX artifact. If the training pipeline changes normalization or the folder structure changes, inference can silently become incorrect or deployment can fail. Preprocessing configuration and model artifacts should be versioned together.

2. **Monitoring feature limitations:** The current drift detector monitors per-image mean pixel intensity. This can detect brightness shifts but may miss other important changes in image structure or class distribution. Additional features and eventual labelled-data evaluation are needed for more reliable monitoring.

## 8. Execution evidence

The following local evidence has been collected:
- Full pytest suite: 9 passed.
- Regression accuracy: 92.10% on the fixed 1,000-image subset.
- Four Locust runs with 1, 10, 50, and 100 concurrent users; zero failures.
- Drift simulation with a successful KS alert.
- Drift result saved in `lab10/monitoring/drift_result.json`.
- Locust CSV results saved in `lab10/results/`.

## GitHub Actions CI Evidence

**Successful CI run:**
- Run #1: https://github.com/KitKobry/MachineLearning-Course/actions/runs/49814004600
- Trigger: push to `main`
- Result: Success. All tests passed.

**Intentional CI failure demonstration:**
- Run #2: https://github.com/KitKobry/MachineLearning-Course/actions/runs/49814576195
- Trigger: manual `workflow_dispatch` with `demonstrate_failure=true`
- Result: Expected failure. The complete test suite passed; only the final `Deliberate failure demonstration` step failed with exit code 1.
- Purpose: demonstrate that CI correctly reports a deliberately failing pipeline.
