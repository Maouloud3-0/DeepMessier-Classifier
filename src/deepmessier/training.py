"""Training callbacks and artifact generation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def create_callbacks(
    best_model_path: str | Path,
    csv_log_path: str | Path,
    patience: int,
    min_delta: float,
):
    """Create reproducible, non-interactive Keras callbacks."""

    from tensorflow import keras

    model_path = Path(best_model_path)
    log_path = Path(csv_log_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    return [
        keras.callbacks.ModelCheckpoint(
            model_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            min_delta=min_delta,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(log_path),
    ]


def serializable_history(history) -> dict[str, list[float]]:
    """Convert a Keras History object to plain JSON-compatible values."""

    return {key: [float(value) for value in values] for key, values in history.history.items()}


def save_history(history, destination: str | Path) -> dict[str, list[float]]:
    """Save a Keras training history as UTF-8 JSON."""

    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    values = serializable_history(history)
    output.write_text(json.dumps(values, indent=2), encoding="utf-8")
    return values


def plot_history(history: dict[str, list[float]], destination: str | Path) -> None:
    """Save accuracy and loss curves in a single portfolio-ready figure."""

    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.get("loss", [])) + 1)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history.get("accuracy", []), label="Entraînement")
    axes[0].plot(epochs, history.get("val_accuracy", []), label="Validation")
    axes[0].set(title="Précision", xlabel="Époque", ylabel="Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history.get("loss", []), label="Entraînement")
    axes[1].plot(epochs, history.get("val_loss", []), label="Validation")
    axes[1].set(title="Fonction de perte", xlabel="Époque", ylabel="Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    figure.tight_layout()
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
