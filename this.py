"""
Root shortcut — trains the backend social-state model.

Run yourself when ready (does not train on import):

    python this.py
    python this.py --epochs 40 --patience 8

Or from backend/:

    python generate_synthetic_data.py
    python train.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent / "backend"


def main() -> None:
    sys.path.insert(0, str(BACKEND))

    from config import PROCESSED_CSV
    from generate_synthetic_data import generate
    from train import train

    parser = argparse.ArgumentParser(description="Train social-state MLP")
    parser.add_argument("--csv", type=Path, default=PROCESSED_CSV)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--per-class", type=int, default=400, help="Synthetic samples per class if CSV missing")
    parser.add_argument("--no-generate", action="store_true", help="Fail if CSV is missing instead of generating")
    args = parser.parse_args()

    if not args.csv.exists():
        if args.no_generate:
            raise FileNotFoundError(f"Missing {args.csv}")
        print("No training CSV found — generating synthetic data first...\n")
        generate(args.csv, samples_per_class=args.per_class)
        print()

    print("Starting training...\n")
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
