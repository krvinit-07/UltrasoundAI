from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
import torch
from torch.utils.data import Dataset

from ultrasound_ai.dicom_pipeline import preprocess_ultrasound_array


class UltrasoundClassificationDataset(Dataset):
    """In-memory ultrasound classification dataset with contrast-based subgroup tags."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, image_size: int = 64, augment: bool = False) -> None:
        self.images = images
        self.labels = labels.astype(np.int64).reshape(-1)
        self.image_size = image_size
        self.augment = augment
        # Tag each image by contrast quartile for clinical subgroup evaluation
        stds = np.array([img.astype(np.float32).std() for img in images])
        median_std = float(np.median(stds)) if len(stds) else 0.0
        self.subgroups = ["high_contrast" if s >= median_std else "low_contrast" for s in stds]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        tensor = preprocess_ultrasound_array(self.images[idx], image_size=self.image_size)
        if self.augment and torch.rand(1).item() > 0.5:
            tensor = torch.flip(tensor, dims=[2])
        return tensor, int(self.labels[idx]), self.subgroups[idx]


def load_breastmnist_datasets(
    *,
    root: str | Path = "./data",
    image_size: int = 64,
    download: bool = True,
) -> tuple[UltrasoundClassificationDataset, UltrasoundClassificationDataset, UltrasoundClassificationDataset]:
    """Load official MedMNIST BreastMNIST (ultrasound) train/val/test splits."""
    from medmnist import BreastMNIST

    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    tr = BreastMNIST(split="train", download=download, root=str(root_path))
    va = BreastMNIST(split="val", download=download, root=str(root_path))
    te = BreastMNIST(split="test", download=download, root=str(root_path))

    return (
        UltrasoundClassificationDataset(tr.imgs, tr.labels, image_size=image_size, augment=True),
        UltrasoundClassificationDataset(va.imgs, va.labels, image_size=image_size, augment=False),
        UltrasoundClassificationDataset(te.imgs, te.labels, image_size=image_size, augment=False),
    )


def patient_grouped_split(
    patient_ids: list[str],
    *,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices by patient_id so scans from one patient never leak across splits."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx = np.arange(len(patient_ids))
    train_idx, val_idx = next(splitter.split(idx, groups=patient_ids))
    return train_idx, val_idx


class SyntheticLocalizationDataset(Dataset):
    """Synthetic ultrasound lesion localization dataset for pipeline verification & demos."""

    def __init__(self, count: int = 32, size: int = 128, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.samples: list[tuple[torch.Tensor, dict[str, torch.Tensor]]] = []
        yy, xx = np.mgrid[0:size, 0:size]
        for _ in range(count):
            cx = float(rng.integers(int(size * 0.25), int(size * 0.75)))
            cy = float(rng.integers(int(size * 0.25), int(size * 0.75)))
            r = float(rng.integers(12, 22))
            speckle = rng.gamma(shape=3.0, scale=18.0, size=(size, size)).astype(np.float32)
            lesion = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r * 0.65) ** 2)))
            arr = np.clip(speckle * (1.0 - 0.7 * lesion), 0, 255)
            tensor = preprocess_ultrasound_array(arr, image_size=size)
            box = torch.tensor([[max(0.0, cx - r), max(0.0, cy - r), min(float(size), cx + r), min(float(size), cy + r)]], dtype=torch.float32)
            labels = torch.tensor([1], dtype=torch.int64)
            self.samples.append((tensor, {"boxes": box, "labels": labels}))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.samples[idx]
