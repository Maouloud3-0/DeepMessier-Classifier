"""Model evaluation and confusion-matrix reporting."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_dataset(model, dataset, class_names: tuple[str, ...], output_dir: str | Path):
    """Evaluate a model and save machine-readable and visual reports."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    probabilities = model.predict(dataset, verbose=1)
    predicted = np.argmax(probabilities, axis=1)
    expected = np.concatenate([np.argmax(labels.numpy(), axis=1) for _, labels in dataset])

    matrix = confusion_matrix(expected, predicted, labels=range(len(class_names)))
    report = classification_report(
        expected,
        predicted,
        labels=range(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    (destination / "classification_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savetxt(destination / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    _plot_confusion_matrix(matrix, class_names, destination / "confusion_matrix.png")
    return report, matrix


def _plot_confusion_matrix(
    matrix: np.ndarray, class_names: tuple[str, ...], destination: Path
) -> None:
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        title="Matrice de confusion",
        xlabel="Classe prédite",
        ylabel="Classe réelle",
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )

    figure.tight_layout()
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
