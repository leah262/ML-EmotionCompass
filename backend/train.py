"""Train the social-state classifier on processed_social_dataset.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

from config import FEATURE_NAMES, MODEL_PATH, PROCESSED_CSV, STATE_NAMES
from model import SocialUnderstandingModel

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_training_data(csv_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    df = pd.read_csv(csv_path)
    df = df[df["status"].eq("ok")] if "status" in df.columns else df
    df = df.dropna(subset=list(FEATURE_NAMES) + ["social_state"])
    df = df[df["social_state"].isin(STATE_NAMES)]

    if df.empty:
        raise ValueError(f"No valid rows in {csv_path}. Run extract_features.py first.")

    X = torch.tensor(df[list(FEATURE_NAMES)].values, dtype=torch.float32)
    label_to_idx = {name: i for i, name in enumerate(STATE_NAMES)}
    y = torch.tensor([label_to_idx[s] for s in df["social_state"]], dtype=torch.long)
    return X, y


def build_loaders(X: torch.Tensor, y: torch.Tensor, batch_size: int = 32):
    dataset = TensorDataset(X, y)
    train_size = int(len(dataset) * 0.8)
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(SEED)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size),
    )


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
    return total_loss / total, correct / total


def train(csv_path: Path = PROCESSED_CSV, epochs: int = 30, lr: float = 1e-3) -> None:
    set_seed()
    X, y = load_training_data(csv_path)
    train_loader, val_loader = build_loaders(X, y)

    model = SocialUnderstandingModel().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"Training on {DEVICE} | samples={len(X)} | classes={STATE_NAMES}\n")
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

        val_loss, val_acc = evaluate(model, val_loader, criterion)
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={running/seen:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc*100:.2f}%"
        )

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nSaved weights to {MODEL_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=PROCESSED_CSV)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(args.csv, epochs=args.epochs, lr=args.lr)


if __name__ == "__main__":
    main()
