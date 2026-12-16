from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "lab08" / "results" / "baseline.onnx"
DATA_ROOT = REPO_ROOT / "data" / "FashionMNIST"
LOG_PATH = REPO_ROOT / "lab10" / "logs" / "requests.jsonl"
REFERENCE_PATH = REPO_ROOT / "lab10" / "monitoring" / "reference_stats.npz"

REGRESSION_THRESHOLD = 0.8913
NUM_CLASSES = 10
IMAGE_HEIGHT = 28
IMAGE_WIDTH = 28

NORMALIZE_MEAN = 0.2860
NORMALIZE_STD = 0.3530