"""Actor-disjoint cross-validation and final held-out training for RAVDESS."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset

from config import (
    FEATURE_NAMES,
    MIN_CLASS_RECALL,
    MIN_CV_FOLD_MACRO_F1,
    MIN_CV_MACRO_F1,
    MIN_TEST_MACRO_F1,
    MIN_TEST_MACRO_RECALL,
    MODEL_DIGEST_PATH,
    MODEL_PATH,
    NUM_CLASSES,
    PROCESSED_CSV,
    STATE_NAMES,
)
from model import AffectClassifier

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FORBIDDEN_PROVENANCE_TERMS = ("synthetic", "mock", "generated", "fake")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _source_exists(row: pd.Series) -> bool:
    return any(
        value and Path(value).is_file()
        for value in (
            str(row.get("video_path", "") or "").strip(),
            str(row.get("audio_path", "") or "").strip(),
        )
    )


def validate_authentic_dataset(df: pd.DataFrame, csv_path: Path) -> None:
    required = {
        "observation_id",
        "clip_id",
        "actor",
        "split",
        "affect_state",
        *FEATURE_NAMES,
    }
    if missing := required - set(df.columns):
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if not df["observation_id"].is_unique:
        raise ValueError("observation_id must be unique")

    provenance = (
        df[["observation_id", "clip_id", "video_path", "audio_path"]]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .str.lower()
    )
    if provenance.str.contains("|".join(FORBIDDEN_PROVENANCE_TERMS)).any():
        raise ValueError("Synthetic or generated rows are forbidden")
    if set(df["split"].astype(str)) != {"development", "test"}:
        raise ValueError("Dataset must contain development and test splits")

    development_actors = set(df.loc[df["split"].eq("development"), "actor"])
    test_actors = set(df.loc[df["split"].eq("test"), "actor"])
    if overlap := development_actors & test_actors:
        raise ValueError(f"Actor leakage into test split: {sorted(overlap)}")
    if len(development_actors) < 5 or len(test_actors) < 2:
        raise ValueError("Need at least five development actors and two test actors")

    numeric = df[list(FEATURE_NAMES)].apply(pd.to_numeric, errors="coerce").to_numpy()
    if not np.isfinite(numeric).all():
        raise ValueError("Features contain NaN or infinite values")
    if ((numeric < 0.0) | (numeric > 1.0)).any():
        raise ValueError("Features must be normalized to [0, 1]")
    if (df["affect_state"].isin(STATE_NAMES) == 0).any():
        raise ValueError("Dataset contains an unsupported affect_state")
    if (~df.apply(_source_exists, axis=1)).any():
        raise ValueError(f"Rows in {csv_path} have no verifiable source media")

    # A feature constant across development actors cannot help generalization.
    std = df.loc[df["split"].eq("development"), list(FEATURE_NAMES)].std()
    if degenerate := std[std < 1e-5].index.tolist():
        raise ValueError(f"Degenerate features must be redesigned: {degenerate}")


def load_training_frame(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing extracted dataset: {csv_path}")
    frame = pd.read_csv(csv_path)
    if "status" in frame:
        frame = frame[frame["status"].eq("ok")]
    frame = frame.reset_index(drop=True)
    if frame.empty:
        raise ValueError("No successful observations")
    validate_authentic_dataset(frame, csv_path)
    return frame


def _arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    label_to_index = {name: index for index, name in enumerate(STATE_NAMES)}
    x = frame[list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    y = frame["affect_state"].map(label_to_index).to_numpy(dtype=np.int64)
    groups = frame["actor"].to_numpy()
    return x, y, groups


def actor_disjoint_folds(
    y: np.ndarray,
    groups: np.ndarray,
    folds: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build stratified folds and assert actor separation as a hard invariant."""
    splitter = StratifiedGroupKFold(
        n_splits=folds,
        shuffle=True,
        random_state=SEED,
    )
    dummy = np.zeros((len(y), 1), dtype=np.float32)
    splits = list(splitter.split(dummy, y, groups=groups))
    for train_indices, validation_indices in splits:
        if set(groups[train_indices]) & set(groups[validation_indices]):
            raise RuntimeError("StratifiedGroupKFold leaked an actor")
    return splits


def _standardize(
    train_x: np.ndarray,
    other_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = train_x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    return (train_x - mean) / scale, (other_x - mean) / scale, mean, scale


def _loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(SEED)
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
    )


def _class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float32)
    weights = counts.sum() / np.maximum(counts * NUM_CLASSES, 1.0)
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


@torch.no_grad()
def _predict_logits(model: nn.Module, x: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    logits: list[np.ndarray] = []
    for (batch,) in DataLoader(
        TensorDataset(torch.from_numpy(x)),
        batch_size=batch_size,
        shuffle=False,
    ):
        logits.append(model(batch.to(DEVICE)).cpu().numpy())
    return np.concatenate(logits)


def _predict(
    model: nn.Module,
    x: np.ndarray,
    batch_size: int,
    *,
    temperature: float = 1.0,
) -> np.ndarray:
    logits = _predict_logits(model, x, batch_size)
    if temperature != 1.0:
        logits = logits / temperature
    return logits.argmax(axis=1)


def _calibrate_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Select temperature on out-of-fold logits without touching test actors."""
    logits_tensor = torch.tensor(logits, dtype=torch.float32)
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    candidates = np.linspace(0.5, 5.0, 91)
    losses = [
        float(nn.functional.cross_entropy(logits_tensor / value, labels_tensor))
        for value in candidates
    ]
    return float(candidates[int(np.argmin(losses))])


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        target_names=STATE_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "per_class_recall": {
            name: float(report[name]["recall"]) for name in STATE_NAMES
        },
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=np.arange(NUM_CLASSES),
        ).tolist(),
    }


def _fit(
    train_x: np.ndarray,
    train_y: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    validation: tuple[np.ndarray, np.ndarray] | None,
    patience: int,
) -> tuple[AffectClassifier, int]:
    set_seed()
    model = AffectClassifier().to(DEVICE)
    criterion = nn.CrossEntropyLoss(
        weight=_class_weights(train_y),
        label_smoothing=0.02,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    train_loader = _loader(train_x, train_y, batch_size, shuffle=True)
    best_state: dict[str, torch.Tensor] | None = None
    best_score = -1.0
    best_epoch = epochs
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x.to(DEVICE)), batch_y.to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        if validation is None:
            continue
        validation_x, validation_y = validation
        fold_metrics = _metrics(
            validation_y,
            _predict(model, validation_x, batch_size),
        )
        score = 0.6 * fold_metrics["macro_f1"] + 0.4 * fold_metrics["macro_recall"]
        if score > best_score + 1e-4:
            best_score = score
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def train(
    csv_path: Path = PROCESSED_CSV,
    *,
    folds: int = 5,
    epochs: int = 80,
    batch_size: int = 64,
    learning_rate: float = 8e-4,
    weight_decay: float = 2e-4,
    patience: int = 12,
    min_cv_macro_f1: float = MIN_CV_MACRO_F1,
    min_cv_fold_macro_f1: float = MIN_CV_FOLD_MACRO_F1,
    min_test_macro_f1: float = MIN_TEST_MACRO_F1,
    min_test_macro_recall: float = MIN_TEST_MACRO_RECALL,
    min_class_recall: float = MIN_CLASS_RECALL,
) -> dict[str, Any]:
    """Cross-validate by actor, test once, and save only a passing checkpoint."""
    # Validation performs provenance, schema, range, source-file, and leakage
    # checks before any model sees the data.
    frame = load_training_frame(csv_path)
    # The explicit test split is never used for fold selection, early stopping,
    # temperature calibration, or epoch selection.
    development = frame[frame["split"].eq("development")].reset_index(drop=True)
    test = frame[frame["split"].eq("test")].reset_index(drop=True)
    dev_x, dev_y, dev_groups = _arrays(development)
    test_x, test_y, _ = _arrays(test)

    fold_results: list[dict[str, Any]] = []
    best_epochs: list[int] = []
    # Each development row receives logits from a model that did not train on
    # that row's actor. These logits are safe inputs for calibration.
    out_of_fold_logits = np.zeros((len(dev_y), NUM_CLASSES), dtype=np.float32)
    for fold, (train_indices, validation_indices) in enumerate(
        actor_disjoint_folds(dev_y, dev_groups, folds),
        1,
    ):
        train_groups = set(dev_groups[train_indices])
        validation_groups = set(dev_groups[validation_indices])
        # Fit normalization on the fold's training actors only. Computing it on
        # the whole development set would leak validation distribution details.
        train_x, validation_x, _, _ = _standardize(
            dev_x[train_indices],
            dev_x[validation_indices],
        )
        model, best_epoch = _fit(
            train_x,
            dev_y[train_indices],
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            validation=(validation_x, dev_y[validation_indices]),
            patience=patience,
        )
        validation_logits = _predict_logits(model, validation_x, batch_size)
        # Preserve original row positions so calibration labels remain aligned.
        out_of_fold_logits[validation_indices] = validation_logits
        result = _metrics(dev_y[validation_indices], validation_logits.argmax(axis=1))
        result["fold"] = fold
        result["train_actors"] = sorted(map(int, train_groups))
        result["validation_actors"] = sorted(map(int, validation_groups))
        result["best_epoch"] = best_epoch
        fold_results.append(result)
        best_epochs.append(best_epoch)
        print(
            f"Fold {fold}: macro_f1={result['macro_f1']:.3f} "
            f"macro_recall={result['macro_recall']:.3f} "
            f"actors={result['validation_actors']}"
        )

    cv_macro_f1 = float(np.mean([result["macro_f1"] for result in fold_results]))
    worst_fold_macro_f1 = float(
        min(result["macro_f1"] for result in fold_results)
    )
    softmax_temperature = _calibrate_temperature(out_of_fold_logits, dev_y)
    # Median fold stopping time provides a robust epoch count for final fitting
    # without peeking at held-out test actors.
    final_epochs = max(1, int(np.median(best_epochs)))
    standardized_dev, standardized_test, mean, scale = _standardize(dev_x, test_x)
    final_model, _ = _fit(
        standardized_dev,
        dev_y,
        epochs=final_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        validation=None,
        patience=patience,
    )
    test_logits = _predict_logits(final_model, standardized_test, batch_size)
    # Apply the same calibrated temperature that runtime inference will use.
    test_metrics = _metrics(
        test_y,
        (test_logits / softmax_temperature).argmax(axis=1),
    )
    print(
        json.dumps(
            {
                "cv_macro_f1": cv_macro_f1,
                "worst_fold_macro_f1": worst_fold_macro_f1,
                "softmax_temperature": softmax_temperature,
                "test": test_metrics,
            },
            indent=2,
        )
    )

    low_recall = {
        name: recall
        for name, recall in test_metrics["per_class_recall"].items()
        if recall < min_class_recall
    }
    # A model must pass aggregate, worst-fold, and per-class criteria. This keeps
    # a high-accuracy majority classifier from becoming a deployable artifact.
    passed = (
        cv_macro_f1 >= min_cv_macro_f1
        and worst_fold_macro_f1 >= min_cv_fold_macro_f1
        and test_metrics["macro_f1"] >= min_test_macro_f1
        and test_metrics["macro_recall"] >= min_test_macro_recall
        and not low_recall
    )
    if not passed:
        # Fail closed: remove both files so runtime cannot accidentally load a
        # previous checkpoint after a newly attempted training run fails.
        MODEL_PATH.unlink(missing_ok=True)
        MODEL_DIGEST_PATH.unlink(missing_ok=True)
        raise RuntimeError(
            "Quality gate failed; no checkpoint was retained: "
            f"cv_macro_f1={cv_macro_f1:.3f}, "
            f"worst_fold_macro_f1={worst_fold_macro_f1:.3f}, "
            f"test_macro_f1={test_metrics['macro_f1']:.3f}, "
            f"test_macro_recall={test_metrics['macro_recall']:.3f}, "
            f"low_recall={low_recall}"
        )

    checkpoint = {
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in final_model.state_dict().items()
        },
        "metadata": {
            "schema_version": 2,
            "data_kind": "authentic_ravdess_proxy",
            "dataset_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "sample_count": len(frame),
            "feature_names": list(FEATURE_NAMES),
            "feature_mean": mean.tolist(),
            "feature_scale": scale.tolist(),
            "state_names": list(STATE_NAMES),
            "development_actors": sorted(map(int, set(dev_groups))),
            "test_actors": sorted(map(int, set(test["actor"]))),
            "fold_results": fold_results,
            "cv_macro_f1": cv_macro_f1,
            "worst_fold_macro_f1": worst_fold_macro_f1,
            "softmax_temperature": softmax_temperature,
            "class_priors": (
                np.bincount(dev_y, minlength=NUM_CLASSES).astype(np.float64) / len(dev_y)
            ).tolist(),
            "prior_correction_tau": 0.35,
            "test_metrics": test_metrics,
            "final_epochs": final_epochs,
            "seed": SEED,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = MODEL_PATH.with_suffix(".pth.tmp")
    # Write atomically, then hash the final bytes. Runtime verifies this digest
    # before deserializing any model state.
    torch.save(checkpoint, temporary)
    os.replace(temporary, MODEL_PATH)
    digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    MODEL_DIGEST_PATH.write_text(f"{digest}\n", encoding="ascii")
    return checkpoint["metadata"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=PROCESSED_CSV)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--patience", type=int, default=12)
    args = parser.parse_args()
    if args.folds < 3:
        parser.error("--folds must be at least 3")
    train(
        args.csv,
        folds=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
