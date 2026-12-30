"""Download and load the UCI HAR inertial-signal dataset."""
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EXTRACTED_DIR = DATA_DIR / "UCI HAR Dataset"
ZIP_PATH = DATA_DIR / "uci_har.zip"
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/"
    "UCI%20HAR%20Dataset.zip"
)

ACTIVITY_NAMES = [
    "Walking",
    "Walking upstairs",
    "Walking downstairs",
    "Sitting",
    "Standing",
    "Laying",
]


def download_dataset() -> None:
    """Download and extract UCI HAR if it is not already available."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if (EXTRACTED_DIR / "train").exists():
        print(f"Dataset already present at: {EXTRACTED_DIR}")
        return

    if not ZIP_PATH.exists():
        print("Downloading UCI HAR dataset...")
        urllib.request.urlretrieve(DATA_URL, ZIP_PATH)

    print("Extracting dataset...")
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        archive.extractall(DATA_DIR)

    if not (EXTRACTED_DIR / "train").exists():
        raise FileNotFoundError(
            "Dataset extraction completed, but the expected folder was not found."
        )
    print(f"Dataset extracted to: {EXTRACTED_DIR}")


def _load_sensor(split: str, sensor_prefix: str) -> np.ndarray:
    """Load x/y/z signal files and return an array shaped (N, 3, 128)."""
    signal_dir = EXTRACTED_DIR / split / "Inertial Signals"
    axes = []
    for axis in ("x", "y", "z"):
        path = signal_dir / f"{sensor_prefix}_{axis}_{split}.txt"
        axes.append(np.loadtxt(path, dtype=np.float32))
    return np.stack(axes, axis=1)


def load_split(split: str):
    """Return accelerometer, gyroscope, and zero-based labels for a split."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")

    acc = _load_sensor(split, "body_acc")
    gyro = _load_sensor(split, "body_gyro")
    labels = np.loadtxt(EXTRACTED_DIR / split / f"y_{split}.txt")
    labels = labels.astype(np.int64) - 1
    return acc, gyro, labels


def make_loaders(batch_size: int = 128, validation_fraction: float = 0.2,
                 seed: int = 42):
    """
    Build train, validation, and official test DataLoaders.

    The official test participants remain untouched. Normalisation statistics
    are calculated from the training subset only.
    """
    download_dataset()

    acc_train, gyro_train, y_train = load_split("train")
    acc_test, gyro_test, y_test = load_split("test")

    # Create a participant-independent validation subset from the official
    # training partition. The official test partition is never used here.
    n_total = len(y_train)
    n_val = int(n_total * validation_fraction)
    n_train = n_total - n_val
    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(
        range(n_total), [n_train, n_val], generator=generator
    )
    train_idx = np.asarray(train_indices.indices)
    val_idx = np.asarray(val_indices.indices)

    # Per-channel normalisation, calculated from training examples only.
    acc_mean = acc_train[train_idx].mean(axis=(0, 2), keepdims=True)
    acc_std = acc_train[train_idx].std(axis=(0, 2), keepdims=True) + 1e-6
    gyro_mean = gyro_train[train_idx].mean(axis=(0, 2), keepdims=True)
    gyro_std = gyro_train[train_idx].std(axis=(0, 2), keepdims=True) + 1e-6

    acc_train = (acc_train - acc_mean) / acc_std
    acc_test = (acc_test - acc_mean) / acc_std
    gyro_train = (gyro_train - gyro_mean) / gyro_std
    gyro_test = (gyro_test - gyro_mean) / gyro_std

    def dataset(indices, acc, gyro, labels):
        return TensorDataset(
            torch.tensor(acc[indices], dtype=torch.float32),
            torch.tensor(gyro[indices], dtype=torch.float32),
            torch.tensor(labels[indices], dtype=torch.long),
        )

    train_ds = dataset(train_idx, acc_train, gyro_train, y_train)
    val_ds = dataset(val_idx, acc_train, gyro_train, y_train)
    test_ds = dataset(np.arange(len(y_test)), acc_test, gyro_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    download_dataset()
    x_acc, x_gyro, y = load_split("train")
    print("Accelerometer:", x_acc.shape)
    print("Gyroscope:", x_gyro.shape)
    print("Labels:", y.shape)
    print("Activities:", ACTIVITY_NAMES)
