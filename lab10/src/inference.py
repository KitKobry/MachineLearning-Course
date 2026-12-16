from __future__ import annotations

import hashlib
import numpy as np
import onnxruntime as ort

from .config import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
)


def validate_image(image) -> np.ndarray:
    """Validate raw grayscale pixels and normalize them exactly as in Lab 8."""
    array = np.asarray(image, dtype=np.float32)

    expected = (IMAGE_HEIGHT, IMAGE_WIDTH)

    if array.shape != expected:
        raise ValueError(
            f"image must have shape {expected}, received {array.shape}"
        )

    if not np.isfinite(array).all():
        raise ValueError("image values must all be finite")

    if float(array.min()) < 0.0 or float(array.max()) > 1.0:
        raise ValueError("image values must be in the range [0, 1]")

    # Match Lab 8 preprocessing.
    array = (array - NORMALIZE_MEAN) / NORMALIZE_STD

    return np.ascontiguousarray(
        array.reshape(1, 1, IMAGE_HEIGHT, IMAGE_WIDTH),
        dtype=np.float32,
    )


def to_probabilities(raw_output: np.ndarray) -> np.ndarray:
    """Convert model logits to a stable probability vector."""
    scores = np.asarray(raw_output, dtype=np.float64).reshape(-1)

    if scores.size != NUM_CLASSES:
        raise RuntimeError(
            f"model must return {NUM_CLASSES} class scores"
        )

    shifted = scores - np.max(scores)
    exp_scores = np.exp(shifted)
    probs = exp_scores / exp_scores.sum()

    return probs.astype(np.float32)


class OnnxPredictor:
    """Owns one ONNX Runtime session, created once during application startup."""

    def __init__(self, model_path):
        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image) -> tuple[np.ndarray, int, float]:
        tensor = validate_image(image)

        outputs = self.session.run(
            None,
            {self.input_name: tensor},
        )

        probabilities = to_probabilities(outputs[0])
        prediction = int(np.argmax(probabilities))
        confidence = float(probabilities[prediction])

        return probabilities, prediction, confidence


def image_sha256(image) -> str:
    array = np.asarray(image, dtype=np.float32)
    return hashlib.sha256(array.tobytes()).hexdigest()