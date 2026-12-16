import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from lab10.src.config import DATA_ROOT, REGRESSION_THRESHOLD
from lab10.src.inference import OnnxPredictor
from lab10.src.config import MODEL_PATH


def test_accuracy_on_fixed_first_1000_fashion_mnist_test_images():
    dataset = datasets.FashionMNIST(
        root=str(DATA_ROOT), train=False, download=True, transform=transforms.ToTensor()
    )
    fixed_subset = Subset(dataset, range(1000))
    loader = DataLoader(fixed_subset, batch_size=1, shuffle=False)
    predictor = OnnxPredictor(MODEL_PATH)

    correct = 0
    for image, label in loader:
        # The dataset tensor is already normalized to [0, 1].
        probabilities, prediction, _ = predictor.predict(image.squeeze(0).squeeze(0).numpy())
        correct += int(prediction == int(label.item()))

    accuracy = correct / 1000
    print(f"\nRegression accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    assert accuracy >= REGRESSION_THRESHOLD, (
        f"Regression accuracy {accuracy:.4f} is below threshold "
        f"{REGRESSION_THRESHOLD:.4f}"
    )
