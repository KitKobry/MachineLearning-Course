# Lab 8 — Quantization and Export

## Repository layout

```text
lab08/
├── config.yaml
├── README.md
├── report.md
├── src/
│   ├── main.py
│   ├── quantization.py
│   ├── manual_quantization.py
│   └── project_milestone.py
├── results/
│   └── .gitkeep
└── figures/
    └── .gitkeep
```

The scripts are designed to be launched from the repository root (`D:\ML_Labs`),
so paths in `config.yaml` resolve against the root directory.

## Environment

Use the repository's existing virtual environment. From PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r lab08\requirements-lab08.txt
```

If the ONNX packages are not available for your Python/PyTorch combination,
install them separately before running the ONNX export section.

## Run

```powershell
python lab08\src\main.py
```

The main script:
1. evaluates the Lab 7 Fashion-MNIST baseline, pruned and distilled checkpoints;
2. measures manual 8/4/2-bit quantization error (per-tensor and per-channel);
3. evaluates dynamic quantization and attempts FX static quantization using 500 calibration images;
4. exports the FP32 baseline to ONNX and checks ONNX Runtime agreement when available;
5. writes comparison metrics and plots to `lab08/results/` and `lab08/figures/`;
6. runs the Lab 4 Adult Income baseline milestone and writes `metrics.json`.

## Checkpoints

The baseline checkpoint is expected at `lab07/results/baseline.pt`. Pruned and
distilled checkpoint paths are searched in the order listed in `config.yaml`.
The loader accepts either a raw state dictionary or a checkpoint containing
`model_state_dict` / `state_dict`.

If your Lab 7 checkpoint filenames differ, update the candidate paths in
`config.yaml`; do not rename or overwrite the original Lab 7 artifacts.

## Outputs

Expected generated outputs include:
- `results/manual_quantization.csv`
- `results/model_comparison.csv`
- `results/onnx_validation.json`
- `results/metrics.json` (Adult Income project milestone)
- `results/project_baseline.joblib`
- `figures/accuracy_latency.png`
- `figures/accuracy_size.png`

Some results depend on the local checkpoints, installed backend and ONNX Runtime.
The script records unavailable variants as skipped rather than fabricating metrics.

## Notes

- Static quantization uses a representative calibration subset of 500 training
  images. Calibration data must reflect the input distribution expected at
  inference time; otherwise activation ranges can be poorly estimated.
- CPU quantization is backend-specific. `x86`/`fbgemm` are intended for Intel/AMD
  CPUs; `qnnpack` is intended for ARM/Apple Silicon.
- The Adult Income milestone is kept separate from Fashion-MNIST compression:
  it reuses the Lab 4 task, train/test split discipline and engineered features.
