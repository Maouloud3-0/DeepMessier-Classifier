"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    """Dataset locations and loading parameters."""

    train_dir: Path
    validation_dir: Path
    image_size: tuple[int, int]
    batch_size: int
    seed: int


@dataclass(frozen=True)
class ModelConfig:
    """CNN architecture and optimizer parameters."""

    convolution_filters: tuple[int, ...]
    dense_units: int
    dropout: float
    learning_rate: float


@dataclass(frozen=True)
class TrainingConfig:
    """Training loop parameters."""

    epochs: int
    patience: int
    min_delta: float


@dataclass(frozen=True)
class OutputConfig:
    """Paths for generated models and reports."""

    best_model: Path
    last_model: Path
    reports_dir: Path


@dataclass(frozen=True)
class ProjectConfig:
    """Complete project configuration."""

    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    output: OutputConfig


def _require_mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"La section '{key}' est absente ou invalide.")
    return value


def _resolve(base_dir: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def _find_split(data_root: Path, candidates: tuple[str, ...]) -> Path:
    for candidate in candidates:
        path = data_root / candidate
        if path.is_dir():
            return path.resolve()
    return (data_root / candidates[0]).resolve()


def load_config(path: str | Path, data_root: str | Path | None = None) -> ProjectConfig:
    """Load a YAML configuration file and resolve all relative paths.

    When ``data_root`` is provided, it must contain ``Train``/``Test`` or
    ``train``/``validation`` directories. This makes the project usable with
    the original local dataset without embedding it in the Git repository.
    """

    config_path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Le fichier de configuration doit contenir un objet YAML.")

    project_root = config_path.parent.parent
    data_raw = _require_mapping(raw, "data")
    model_raw = _require_mapping(raw, "model")
    training_raw = _require_mapping(raw, "training")
    output_raw = _require_mapping(raw, "output")

    if data_root is None:
        train_dir = _resolve(project_root, data_raw["train_dir"])
        validation_dir = _resolve(project_root, data_raw["validation_dir"])
    else:
        root = Path(data_root).expanduser().resolve()
        train_dir = _find_split(root, ("Train", "train"))
        validation_dir = _find_split(root, ("Test", "validation", "Validation", "test"))

    image_size_raw = data_raw.get("image_size", [224, 224])
    if not isinstance(image_size_raw, list) or len(image_size_raw) != 2:
        raise ValueError("data.image_size doit contenir deux dimensions.")

    image_size = (int(image_size_raw[0]), int(image_size_raw[1]))
    batch_size = int(data_raw.get("batch_size", 32))
    filters = tuple(int(value) for value in model_raw.get("convolution_filters", [32, 64, 128]))
    dropout = float(model_raw.get("dropout", 0.35))

    if min(*image_size, batch_size) <= 0:
        raise ValueError("La taille des images et celle des batchs doivent être positives.")
    if not filters or min(filters) <= 0:
        raise ValueError("Au moins un filtre convolutif positif est requis.")
    if not 0 <= dropout < 1:
        raise ValueError("Le dropout doit être compris entre 0 inclus et 1 exclu.")

    return ProjectConfig(
        data=DataConfig(
            train_dir=train_dir,
            validation_dir=validation_dir,
            image_size=image_size,
            batch_size=batch_size,
            seed=int(data_raw.get("seed", 42)),
        ),
        model=ModelConfig(
            convolution_filters=filters,
            dense_units=int(model_raw.get("dense_units", 128)),
            dropout=dropout,
            learning_rate=float(model_raw.get("learning_rate", 0.001)),
        ),
        training=TrainingConfig(
            epochs=int(training_raw.get("epochs", 30)),
            patience=int(training_raw.get("patience", 6)),
            min_delta=float(training_raw.get("min_delta", 0.001)),
        ),
        output=OutputConfig(
            best_model=_resolve(project_root, output_raw.get("best_model", "models/best.keras")),
            last_model=_resolve(project_root, output_raw.get("last_model", "models/last.keras")),
            reports_dir=_resolve(project_root, output_raw.get("reports_dir", "reports/generated")),
        ),
    )
