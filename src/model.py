"""Small 1D-CNN models for individual sensors and sensor fusion."""
import torch
from torch import nn


class SensorBranch(nn.Module):
    """Feature extractor for one three-axis inertial sensor."""
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

    def forward(self, x):
        return self.layers(x)


class SensorFusionCNN(nn.Module):
    """
    Two-branch 1D CNN.

    Set modality to 'acc', 'gyro', or 'fusion' to run the ablation experiments.
    """
    def __init__(self, modality: str = "fusion", num_classes: int = 6):
        super().__init__()
        if modality not in {"acc", "gyro", "fusion"}:
            raise ValueError("modality must be 'acc', 'gyro', or 'fusion'")

        self.modality = modality
        self.acc_branch = SensorBranch()
        self.gyro_branch = SensorBranch()

        feature_size = 128 if modality == "fusion" else 64
        self.classifier = nn.Sequential(
            nn.Linear(feature_size, 64),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, acc, gyro):
        if self.modality == "acc":
            features = self.acc_branch(acc)
        elif self.modality == "gyro":
            features = self.gyro_branch(gyro)
        else:
            acc_features = self.acc_branch(acc)
            gyro_features = self.gyro_branch(gyro)
            features = torch.cat((acc_features, gyro_features), dim=1)

        return self.classifier(features)
