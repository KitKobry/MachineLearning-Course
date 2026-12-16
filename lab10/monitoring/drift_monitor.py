from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from lab10.src.config import LOG_PATH, REFERENCE_PATH


def load_recent_means(log_path: Path, limit: int = 5000) -> np.ndarray:
    if not log_path.exists():
        raise FileNotFoundError(f"No request log found: {log_path}")
    values = []
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                if record.get("status") == "ok" and "input_mean" in record:
                    values.append(float(record["input_mean"]))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
    if not values:
        raise RuntimeError("No valid prediction request summaries found in the log.")
    return np.asarray(values[-limit:], dtype=np.float32)


def main():
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(
            f"Reference distribution missing: {REFERENCE_PATH}. "
            "Run `python -m lab10.src.prepare_reference` first."
        )
    reference_data = np.load(REFERENCE_PATH)
    reference = reference_data["image_means"].astype(np.float32)
    simulated_path = REFERENCE_PATH.parent / "simulated_recent_means.npy"
    if simulated_path.exists():
        recent = np.load(simulated_path).astype(np.float32)
        sample_source = "simulated drift batch"
    else:
        recent = load_recent_means(LOG_PATH)
        sample_source = "recent API request summaries"
    statistic, p_value = ks_2samp(reference, recent)
    result = {
        "test": "two-sample Kolmogorov-Smirnov",
        "feature": "per-image mean pixel intensity",
        "sample_source": sample_source,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "threshold": 0.01,
        "drift_alert": bool(p_value < 0.01),
        "reference_samples": int(reference.size),
        "recent_samples": int(recent.size),
    }
    output_path = REFERENCE_PATH.parent / "drift_result.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
