"""
Phase 2 - Social Understanding Neural Network (PyTorch)
======================================================

Builds directly on the Phase 1 data contract (the fixed ``(6,)`` feature vector
defined in ``feature_builder.py``) and trains a small MLP classifier that maps a
multimodal feature vector to one of 7 social states.

Pipeline
--------
1. generate_social_dataset()  -> balanced synthetic (X, y) -> train/val DataLoaders
2. SocialUnderstandingModel   -> 6 -> 32 -> 16 -> 7 MLP with ReLU + Dropout
3. train_model()              -> CrossEntropyLoss + Adam, 30 epochs, metrics/epoch
4. saves weights to social_model.pth
5. predict_social_state()     -> single-vector inference with Softmax confidence

The synthetic data follows the SAME logic/contract as Phase 1: each state has a
per-feature profile (mean of happy/sad/eye_contact/audio_stress/neg_sentiment),
and the 6th feature (context_trigger) is computed with the exact Phase 1 rule so
the model never sees an impossible combination.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

# Reuse the Phase 1 feature contract so the input layout can never drift.
from feature_builder import (
    FEATURE_DIM,
    FEATURE_NAMES,
    _context_trigger,
    _clamp01,
)


# ---------------------------------------------------------------------------
# Global configuration
# ---------------------------------------------------------------------------
SEED = 42
NUM_CLASSES = 7
MODEL_PATH = "social_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Human-readable label names, index == class id (the label contract).
STATE_NAMES: Tuple[str, ...] = (
    "Engaged",       # 0
    "Bored",         # 1
    "Uncomfortable", # 2
    "Interested",    # 3
    "Excited",       # 4
    "Anxious",       # 5
    "Defensive",     # 6
)

# Per-state mean of the 5 *independent* features (the 6th is derived).
# Order matches FEATURE_NAMES[:5]: happy, sad, eye_contact, audio_stress, neg_sentiment
_STATE_FEATURE_MEANS: Dict[int, Tuple[float, float, float, float, float]] = {
    0: (0.75, 0.08, 0.88, 0.18, 0.12),  # Engaged       -> happy, strong eye-contact, calm
    1: (0.15, 0.38, 0.28, 0.20, 0.50),  # Bored         -> flat affect, gaze away
    2: (0.10, 0.55, 0.25, 0.62, 0.66),  # Uncomfortable -> sad, stressed, gaze away
    3: (0.62, 0.10, 0.82, 0.26, 0.20),  # Interested    -> positive, attentive
    4: (0.88, 0.05, 0.80, 0.48, 0.10),  # Excited       -> very happy, high arousal
    5: (0.10, 0.42, 0.38, 0.82, 0.62),  # Anxious       -> very high vocal stress
    6: (0.12, 0.30, 0.27, 0.66, 0.72),  # Defensive     -> negative, guarded, gaze away
}

# Spread of the Gaussian noise added around each mean (per state, shared across feats).
_STATE_NOISE_STD = 0.07


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    """Seed python/NumPy/torch RNGs for reproducible runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Synthetic dataset generation
# ---------------------------------------------------------------------------
def _sample_feature_vector(state_id: int, rng: np.random.RandomState) -> np.ndarray:
    """
    Draw a single (6,) feature vector for the given social state.

    The first 5 features are sampled from the state's Gaussian profile and
    clamped to [0, 1]; the 6th (context_trigger) is computed with the Phase 1
    rule so the vector stays consistent with the real Feature Builder output.
    """
    means = _STATE_FEATURE_MEANS[state_id]
    sampled = rng.normal(loc=means, scale=_STATE_NOISE_STD).astype(np.float32)
    sampled = np.clip(sampled, 0.0, 1.0)

    happy, sad, eye_contact, audio_stress, neg_sentiment = (float(v) for v in sampled)
    context_trigger = _context_trigger(audio_stress, eye_contact)

    return np.array(
        [happy, sad, eye_contact, audio_stress, neg_sentiment, context_trigger],
        dtype=np.float32,
    )


def generate_social_dataset(num_samples: int = 3000) -> TensorDataset:
    """
    Generate a class-balanced synthetic dataset of social-state feature vectors.

    Parameters
    ----------
    num_samples : int
        Total number of samples (split as evenly as possible across 7 classes).

    Returns
    -------
    TensorDataset
        X: float32 tensor of shape (num_samples, 6)
        y: int64   tensor of shape (num_samples,)
    """
    rng = np.random.RandomState(SEED)
    per_class = num_samples // NUM_CLASSES
    remainder = num_samples - per_class * NUM_CLASSES

    features, labels = [], []
    for state_id in range(NUM_CLASSES):
        count = per_class + (1 if state_id < remainder else 0)  # spread remainder
        for _ in range(count):
            features.append(_sample_feature_vector(state_id, rng))
            labels.append(state_id)

    X = torch.from_numpy(np.stack(features)).float()           # (N, 6)
    y = torch.tensor(labels, dtype=torch.long)                 # (N,)

    # Shuffle so classes are not contiguous (helps the random_split below).
    perm = torch.randperm(X.size(0))
    return TensorDataset(X[perm], y[perm])


def build_dataloaders(
    dataset: TensorDataset,
    batch_size: int = 32,
    train_frac: float = 0.8,
) -> Tuple[DataLoader, DataLoader]:
    """Split a dataset 80/20 and wrap both halves in DataLoaders."""
    train_size = int(len(dataset) * train_frac)
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(SEED)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# 2. The neural network
# ---------------------------------------------------------------------------
class SocialUnderstandingModel(nn.Module):
    """
    MLP classifier: 6 -> 32 -> 16 -> 7.

    ReLU activations between layers and Dropout for light regularization.
    Outputs raw logits (no softmax) so it pairs directly with CrossEntropyLoss.
    """

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden1: int = 32,
        hidden2: int = 16,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# 3. Training / evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> Tuple[float, float]:
    """Return (mean_loss, accuracy) of the model over a DataLoader."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(dim=1) == yb).sum().item()
        total += xb.size(0)
    return total_loss / total, correct / total


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 30,
    lr: float = 1e-3,
) -> nn.Module:
    """Train the model and print train/val loss + val accuracy each epoch."""
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"Training on {DEVICE} for {epochs} epochs ...\n")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
            seen += xb.size(0)

        train_loss = running_loss / seen
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss: {train_loss:.4f} | "
            f"val_loss: {val_loss:.4f} | "
            f"val_acc: {val_acc * 100:5.2f}%"
        )
    return model


# ---------------------------------------------------------------------------
# 5. Real-time inference tester
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_social_state(feature_vector: np.ndarray, model: nn.Module) -> Tuple[str, float]:
    """
    Run inference on a single (6,) feature vector from the Feature Builder.

    Converts to a batched tensor, forward-passes, applies Softmax, and prints
    + returns the predicted state name and its confidence percentage.
    """
    if feature_vector.shape != (FEATURE_DIM,):
        raise ValueError(f"expected shape ({FEATURE_DIM},), got {feature_vector.shape}")

    model.eval()
    x = torch.from_numpy(feature_vector.astype(np.float32)).unsqueeze(0).to(DEVICE)  # (1, 6)
    probs = torch.softmax(model(x), dim=1).squeeze(0)                                # (7,)
    conf, idx = torch.max(probs, dim=0)

    state = STATE_NAMES[int(idx)]
    confidence = float(conf) * 100.0
    print(f"Predicted state: {state}  ({confidence:.2f}% confidence)")
    return state, confidence


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    set_seed()

    print("Feature contract:", FEATURE_NAMES)
    print("Social states   :", STATE_NAMES, "\n")

    # 1) Data
    dataset = generate_social_dataset(num_samples=3000)
    train_loader, val_loader = build_dataloaders(dataset, batch_size=32)
    print(f"Dataset: {len(dataset)} samples "
          f"({len(train_loader.dataset)} train / {len(val_loader.dataset)} val)\n")

    # 2) Model + 3) Train
    model = SocialUnderstandingModel()
    model = train_model(model, train_loader, val_loader, epochs=30)

    # 4) Save weights
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nSaved trained weights to {MODEL_PATH}")

    # 5) Inference smoke test on a fresh "Excited"-like vector built via Phase 1.
    print("\n--- Inference test ---")
    excited_means = _STATE_FEATURE_MEANS[4]
    h, s, ec, st, ns = excited_means
    sample = np.array([h, s, ec, st, ns, _context_trigger(st, ec)], dtype=np.float32)
    print("input feature vector:", sample)
    predict_social_state(sample, model)


if __name__ == "__main__":
    main()
