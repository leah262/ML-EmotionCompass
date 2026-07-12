"""Train the social-state classifier on processed_social_dataset.csv.

Run (from backend/):
    python generate_synthetic_data.py   # if you have no real CSV yet
    python train.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset

from config import FEATURE_NAMES, MODEL_PATH, NUM_CLASSES, PROCESSED_CSV, STATE_NAMES
from model import SocialUnderstandingModel

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_training_data(csv_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run: python generate_synthetic_data.py "
            f"(or extract_features.py / the DAiSEE pipeline first)."
        )

    df = pd.read_csv(csv_path)
    if "status" in df.columns:
        df = df[df["status"].eq("ok")]
    df = df.dropna(subset=list(FEATURE_NAMES) + ["social_state"])
    df = df[df["social_state"].isin(STATE_NAMES)]

    if df.empty:
        raise ValueError(f"No valid rows in {csv_path}.")

    X = torch.tensor(df[list(FEATURE_NAMES)].values, dtype=torch.float32)
    label_to_idx = {name: i for i, name in enumerate(STATE_NAMES)}
    y = torch.tensor([label_to_idx[s] for s in df["social_state"]], dtype=torch.long)

    counts = Counter(df["social_state"].tolist())
    print("Class counts:", {s: counts.get(s, 0) for s in STATE_NAMES})
    return X, y


def stratified_split(
    y: torch.Tensor,
    train_frac: float = 0.8,
    seed: int = SEED,
) -> tuple[list[int], list[int]]:
    """Per-class shuffle so every social state appears in train and val."""
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    y_np = y.numpy()

    for class_id in range(NUM_CLASSES):
        idx = np.where(y_np == class_id)[0]
        rng.shuffle(idx)
        n_train = max(1, int(len(idx) * train_frac)) if len(idx) > 1 else len(idx)
        train_idx.extend(idx[:n_train].tolist())
        val_idx.extend(idx[n_train:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def build_loaders(
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 32,
) -> tuple[DataLoader, DataLoader]:
    dataset = TensorDataset(X, y)
    train_idx, val_idx = stratified_split(y)
    if not val_idx:
        # Tiny dataset edge case: reuse one train sample for val.
        val_idx = train_idx[:1]

    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=batch_size,
        shuffle=False,
    )
    print(f"Split: {len(train_idx)} train / {len(val_idx)} val")
    return train_loader, val_loader


def class_weights(y: torch.Tensor) -> torch.Tensor:
    counts = torch.bincount(y, minlength=NUM_CLASSES).float()
    counts = torch.clamp(counts, min=1.0)
    weights = counts.sum() / (NUM_CLASSES * counts)
    return weights.to(DEVICE)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        total += xb.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def per_class_accuracy(model: nn.Module, loader: DataLoader) -> dict[str, float]:
    model.eval()
    correct = torch.zeros(NUM_CLASSES)
    totals = torch.zeros(NUM_CLASSES)
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        pred = model(xb).argmax(1)
        for c in range(NUM_CLASSES):
            mask = yb == c
            totals[c] += mask.sum().item()
            correct[c] += (pred[mask] == c).sum().item()
    return {
        STATE_NAMES[i]: float(correct[i] / totals[i]) if totals[i] > 0 else 0.0
        for i in range(NUM_CLASSES)
    }


def train(
    csv_path: Path = PROCESSED_CSV,
    epochs: int = 60,
    lr: float = 1e-3,
    batch_size: int = 32,
    patience: int = 10,
    weight_decay: float = 1e-4,
) -> None:
    set_seed()
    X, y = load_training_data(csv_path)
    train_loader, val_loader = build_loaders(X, y, batch_size=batch_size)

    model = SocialUnderstandingModel().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights(y))
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_val_acc = -1.0
    best_state = None
    epochs_without_improve = 0

    print(f"\nTraining on {DEVICE} | samples={len(X)} | classes={STATE_NAMES}\n")

    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)
            seen += xb.size(0)

        train_loss = running / max(seen, 1)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc * 100:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                print(f"\nEarly stopping at epoch {epoch} (patience={patience})")
                break

    if best_state is None:
        best_state = model.state_dict()

    model.load_state_dict(best_state)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, MODEL_PATH)

    _, final_acc = evaluate(model, val_loader, criterion)
    print(f"\nBest val_acc: {best_val_acc * 100:.2f}%")
    print("Per-class val accuracy:")
    for name, acc in per_class_accuracy(model, val_loader).items():
        print(f"  {name:14s} {acc * 100:5.2f}%")
    print(f"\nSaved best weights to {MODEL_PATH} (val_acc={final_acc * 100:.2f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train social-state MLP")
    parser.add_argument("--csv", type=Path, default=PROCESSED_CSV)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()
    train(
        csv_path=args.csv,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        patience=args.patience,
        weight_decay=args.weight_decay,
    )


if __name__ == "__main__":
    main()
