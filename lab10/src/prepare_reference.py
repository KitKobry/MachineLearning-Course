import numpy as np
from torchvision import datasets, transforms

from .config import DATA_ROOT, REFERENCE_PATH


def main():
    dataset = datasets.FashionMNIST(
        root=str(DATA_ROOT), train=True, download=True, transform=transforms.ToTensor()
    )
    # Use a fixed, reproducible subset of the training distribution.
    images = np.stack([dataset[i][0].numpy() for i in range(min(10000, len(dataset)))])
    pixels = images.reshape(-1).astype(np.float32)
    image_means = images.mean(axis=(1, 2, 3)).astype(np.float32)
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(REFERENCE_PATH, pixels=pixels, image_means=image_means)
    print(f"Saved {pixels.size:,} reference pixels and {image_means.size:,} image means to {REFERENCE_PATH}")


if __name__ == "__main__":
    main()
