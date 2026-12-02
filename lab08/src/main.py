from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab08" / "src"))
sys.path.insert(0, str(ROOT / "lab07" / "src"))

from manual_quantization import analyze_weight, save_rows
from quantization import (
    evaluate, load_fashion_model, model_file_size_bytes,
    dynamic_quantize, static_quantize_fx, measure_onnx,
)


def load_config():
    with (ROOT / "lab08" / "config.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_loaders(cfg):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    data_root = ROOT / cfg["data"]["root"] / "FashionMNIST"
    train = datasets.FashionMNIST(str(data_root), train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(str(data_root), train=False, download=True, transform=tf)
    generator = torch.Generator().manual_seed(int(cfg["seed"]))
    indices = torch.randperm(len(train), generator=generator)[
        :int(cfg["data"]["calibration_samples"])
    ].tolist()
    calibration = Subset(train, indices)
    kwargs = {"batch_size": int(cfg["data"]["batch_size"]), "num_workers": int(cfg["data"]["num_workers"])}
    return DataLoader(train, shuffle=False, **kwargs), DataLoader(test, shuffle=False, **kwargs), DataLoader(calibration, shuffle=False, **kwargs)


def find_checkpoint(root: Path, candidates: list[str]):
    for item in candidates:
        path = root / item
        if path.exists():
            return path
    return None


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = list(dict.fromkeys(
            key for row in rows for key in row.keys()
        ))
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
                extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(rows)


def main():
    cfg = load_config()
    results_dir = ROOT / "lab08" / "results"
    figures_dir = ROOT / "lab08" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(cfg["seed"]))
    device = cfg.get("device", "cpu")

    train_loader, test_loader, calibration_loader = make_loaders(cfg)
    baseline_path = ROOT / cfg["model"]["baseline_checkpoint"]
    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Lab 7 baseline checkpoint not found: {baseline_path}. "
            "Check config.yaml; no model checkpoint is generated or fabricated by Lab 8."
        )

    baseline = load_fashion_model(baseline_path, cfg).to(device).eval()
    variants = []
    base_eval = evaluate(baseline, test_loader, device)
    variants.append({
        "variant": "baseline",
        **base_eval,
        "size_bytes": baseline_path.stat().st_size,
        "status": "ok",
    })

    # Optional Lab 7 compressed checkpoints.
    candidate_sets = [
        ("pruned", cfg["model"].get("pruned_checkpoint_candidates", [])),
        ("distilled", cfg["model"].get("distilled_checkpoint_candidates", [])),
    ]
    loaded = {"baseline": baseline}
    for name, candidates in candidate_sets:
        path = find_checkpoint(ROOT, candidates)
        if path is None:
            variants.append({"variant": name, "status": "skipped: checkpoint not found"})
            continue
        try:
            model = load_fashion_model(path, cfg).to(device).eval()
            loaded[name] = model
            variants.append({
                "variant": name,
                **evaluate(model, test_loader, device),
                "size_bytes": path.stat().st_size,
                "status": "ok",
            })
        except Exception as exc:
            variants.append({"variant": name, "status": f"skipped: {exc}"})

    # Manual quantization: first convolution weight tensor.
    conv_weight = baseline.state_dict()["conv1.weight"]
    manual_rows = analyze_weight(conv_weight, "conv1.weight")
    save_rows(manual_rows, results_dir / "manual_quantization.csv")

    # Dynamic quantization on baseline, and on pruned/distilled variants if available.
    for source_name in ("baseline", "pruned", "distilled"):
        if source_name not in loaded:
            continue
        try:
            quantized = dynamic_quantize(loaded[source_name])
            ev = evaluate(quantized, test_loader, "cpu")
            variants.append({
                "variant": f"{source_name}_dynamic_quant",
                **ev,
                "size_bytes": model_file_size_bytes(quantized),
                "status": "ok",
            })
            if source_name == "baseline":
                torch.save(quantized, results_dir / "baseline_dynamic_quantized.pt")
        except Exception as exc:
            variants.append({"variant": f"{source_name}_dynamic_quant", "status": f"skipped: {exc}"})

    # Static PTQ: representative calibration subset (500 training examples by default).
    try:
        static_model, calibrated = static_quantize_fx(
            baseline.cpu(), calibration_loader,
            cfg["quantization"]["backend"],
            int(cfg["data"]["calibration_samples"]),
        )
        ev = evaluate(static_model, test_loader, "cpu")
        variants.append({
            "variant": "baseline_static_quant",
            **ev,
            "size_bytes": model_file_size_bytes(static_model),
            "calibration_samples": calibrated,
            "status": "ok",
        })
        torch.save(static_model, results_dir / "baseline_static_quantized.pt")
    except Exception as exc:
        variants.append({"variant": "baseline_static_quant", "status": f"skipped: {exc}"})

    # ONNX export and numerical agreement check for the original FP32 baseline.
    onnx_result = measure_onnx(
        baseline.cpu().eval(), test_loader,
        results_dir / "baseline.onnx",
        int(cfg["quantization"]["onnx_opset"]),
        float(cfg["quantization"]["onnx_tolerance"]),
    )
    (results_dir / "onnx_validation.json").write_text(
        json.dumps(onnx_result, indent=2), encoding="utf-8"
    )

    write_csv(variants, results_dir / "model_comparison.csv")

    # Accuracy-latency and accuracy-size plots (only measured variants).
    measured = [r for r in variants if r.get("status") == "ok" and "accuracy" in r]
    if measured:
        plt.figure(figsize=(8, 5))
        for row in measured:
            plt.scatter(row["latency_ms_per_image"], row["accuracy"])
            plt.annotate(row["variant"], (row["latency_ms_per_image"], row["accuracy"]), fontsize=8)
        plt.xlabel("Latency (ms/image)")
        plt.ylabel("Test accuracy")
        plt.title("Accuracy vs. latency")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(figures_dir / "accuracy_latency.png", dpi=160)
        plt.close()

        sized = [r for r in measured if r.get("size_bytes")]
        if sized:
            plt.figure(figsize=(8, 5))
            for row in sized:
                plt.scatter(row["size_bytes"] / (1024 ** 2), row["accuracy"])
                plt.annotate(row["variant"], (row["size_bytes"] / (1024 ** 2), row["accuracy"]), fontsize=8)
            plt.xlabel("Serialized state size (MiB)")
            plt.ylabel("Test accuracy")
            plt.title("Accuracy vs. model size")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(figures_dir / "accuracy_size.png", dpi=160)
            plt.close()

    # Individual-project milestone: Lab 4 Adult Income data pipeline + baseline + metrics.json.
    project_metrics = None
    if cfg.get("project_milestone", {}).get("enabled", True):
        try:
            from project_milestone import run_project_milestone
            project_metrics = run_project_milestone(cfg, ROOT)
        except Exception as exc:
            project_metrics = {"status": "not_run", "reason": str(exc)}
            (results_dir / "project_milestone_status.json").write_text(
                json.dumps(project_metrics, indent=2), encoding="utf-8"
            )

    summary = {
        "fashion_mnist_variants": variants,
        "onnx_validation": onnx_result,
        "adult_income_project_milestone": project_metrics,
        "notes": [
            "Missing optional Lab 7 checkpoints are marked as skipped.",
            "Static quantization is calibrated on a representative training subset.",
            "Use the measured results and target platform constraints to select a deployment variant.",
        ],
    }
    (results_dir / "lab08_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
