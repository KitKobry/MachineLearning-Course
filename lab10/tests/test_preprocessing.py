import numpy as np
import pytest

from lab10.src.inference import validate_image
from lab10.src.config import NORMALIZE_MEAN, NORMALIZE_STD


def test_valid_image_becomes_normalized_float32_nchw():
    image = np.zeros((28, 28), dtype=np.float64)
    tensor = validate_image(image)

    assert tensor.shape == (1, 1, 28, 28)
    assert tensor.dtype == np.float32

    expected = (0.0 - NORMALIZE_MEAN) / NORMALIZE_STD
    assert np.isclose(tensor[0, 0, 0, 0], expected)


def test_normalization_matches_lab8():
    image = np.full((28, 28), NORMALIZE_MEAN, dtype=np.float32)
    tensor = validate_image(image)

    assert np.allclose(tensor, 0.0, atol=1e-6)


def test_wrong_shape_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        validate_image(np.zeros((28, 27)))


def test_out_of_range_is_rejected():
    image = np.zeros((28, 28), dtype=np.float32)
    image[0, 0] = 1.1

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_image(image)


def test_nan_is_rejected():
    image = np.zeros((28, 28), dtype=np.float32)
    image[0, 0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        validate_image(image)