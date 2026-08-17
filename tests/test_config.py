from pathlib import Path

import pytest

from deepmessier.config import load_config


def test_default_config_is_portable() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "default.yaml")

    assert config.data.image_size == (224, 224)
    assert config.data.batch_size == 32
    assert config.model.convolution_filters == (32, 64, 128)
    assert config.output.best_model == root / "models" / "best_model.keras"


def test_data_root_recognizes_historical_split_names(tmp_path: Path) -> None:
    (tmp_path / "Train").mkdir()
    (tmp_path / "Test").mkdir()
    root = Path(__file__).resolve().parents[1]

    config = load_config(root / "configs" / "default.yaml", data_root=tmp_path)

    assert config.data.train_dir == (tmp_path / "Train").resolve()
    assert config.data.validation_dir == (tmp_path / "Test").resolve()


def test_invalid_dropout_is_rejected(tmp_path: Path) -> None:
    config_file = tmp_path / "configs" / "invalid.yaml"
    config_file.parent.mkdir()
    config_file.write_text(
        """
data:
  train_dir: train
  validation_dir: validation
  image_size: [64, 64]
  batch_size: 8
model:
  convolution_filters: [8]
  dense_units: 16
  dropout: 1.2
  learning_rate: 0.001
training:
  epochs: 1
  patience: 1
  min_delta: 0.0
output:
  best_model: models/best.keras
  last_model: models/last.keras
  reports_dir: reports
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dropout"):
        load_config(config_file)
