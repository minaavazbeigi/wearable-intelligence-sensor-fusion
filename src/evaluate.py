"""Evaluate trained models on the official UCI HAR test split."""
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.data import ACTIVITY_NAMES, make_loaders
from src.model import SensorFusionCNN

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


def evaluate_model(model, loader, device):
    model.eval()
    all_predictions, all_labels = [], []

    with torch.no_grad():
        for acc, gyro, labels in loader:
            logits = model(acc.to(device), gyro.to(device))
            predictions = logits.argmax(dim=1).cpu()
            all_predictions.extend(predictions.numpy())
            all_labels.extend(labels.numpy())

    accuracy = accuracy_score(all_labels, all_predictions)
    macro_f1 = f1_score(
        all_labels, all_predictions, average="macro"
    )
    return accuracy, macro_f1, all_labels, all_predictions


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = make_loaders()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = []

    for modality in ("acc", "gyro", "fusion"):
        checkpoint_path = OUTPUT_DIR / f"{modality}_model.pt"
        if not checkpoint_path.exists():
            print(f"Missing {checkpoint_path}. Run `python -m src.train` first.")
            continue

        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        model = SensorFusionCNN(modality=modality).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])

        accuracy, macro_f1, y_true, y_pred = evaluate_model(
            model, test_loader, device
        )
        summary.append((modality, accuracy, macro_f1))

        print(f"\n===== {modality.upper()} =====")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro-F1: {macro_f1:.4f}")
        print(classification_report(
            y_true, y_pred, target_names=ACTIVITY_NAMES, zero_division=0
        ))

        matrix = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=ACTIVITY_NAMES,
            yticklabels=ACTIVITY_NAMES,
        )
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.title(f"Confusion Matrix — {modality.upper()}")
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR / f"{modality}_confusion_matrix.png",
            dpi=160
        )
        plt.close()

    if summary:
        print("\n===== TEST SET COMPARISON =====")
        print(f"{'Modality':<12} {'Accuracy':>10} {'Macro-F1':>10}")
        for modality, accuracy, macro_f1 in summary:
            print(f"{modality:<12} {accuracy:>10.4f} {macro_f1:>10.4f}")


if __name__ == "__main__":
    main()
