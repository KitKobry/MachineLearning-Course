import numpy as np

from .config import REFERENCE_PATH


def main():
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError("Run `python -m lab10.src.prepare_reference` first.")
    reference = np.load(REFERENCE_PATH)["image_means"].astype(np.float32)
    rng = np.random.default_rng(2026)
    shifted = np.clip(reference * 0.55 + 0.35, 0.0, 1.0)
    rng.shuffle(shifted)
    output = REFERENCE_PATH.parent / "simulated_recent_means.npy"
    np.save(output, shifted)
    print(
        f"Saved simulated drift batch to {output}. "
        "To evaluate this batch, temporarily append test records to requests.jsonl "
        "or use it as a standalone KS comparison in the report."
    )


if __name__ == "__main__":
    main()
