"""Train the three sensor-modality experiments."""
from pathlib import Path
import copy
import random

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from tqdm import tqdm

from src.data import make_loaders
from src.model import SensorFusionCNN

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_correct, total_count = 0.0, 0, 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for acc, gyro, labels in loader:
            acc, gyro = acc.to(device), gyro.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad()

            logits = model(acc, gyro)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_count += batch_size

    return total_loss / total_count, total_correct / total_count


def train_one_model(modality, train_loader, val_loader, device,
                    epochs=25, learning_rate=1e-3):
    model = SensorFusionCNN(modality=modality).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=learning_rate)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience, patience_limit = 0, 6
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, device
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        })

        print(
            f"{modality:>5} | Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f}, acc {val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= patience_limit:
                print("Early stopping.")
                break

    model.load_state_dict(best_state)
    return model, history


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader, _ = make_loaders()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for modality in ("acc", "gyro", "fusion"):
        print(f"\n===== Training: {modality} =====")
        model, history = train_one_model(
            modality, train_loader, val_loader, device
        )
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "modality": modality,
                "history": history,
            },
            OUTPUT_DIR / f"{modality}_model.pt",
        )


if __name__ == "__main__":
    main()
