"""Train DeepMessier from a YAML configuration file."""

from __future__ import annotations

import argparse
import json

import tensorflow as tf

from deepmessier.config import load_config
from deepmessier.data import load_datasets
from deepmessier.model import build_classifier
from deepmessier.training import create_callbacks, plot_history, save_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml", help="Configuration YAML")
    parser.add_argument(
        "--data-root",
        help="Dossier contenant Train/Test ou train/validation (prioritaire sur le YAML)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, data_root=args.data_root)
    tf.keras.utils.set_random_seed(config.data.seed)

    train_dataset, validation_dataset, class_names = load_datasets(
        train_dir=config.data.train_dir,
        validation_dir=config.data.validation_dir,
        image_size=config.data.image_size,
        batch_size=config.data.batch_size,
        seed=config.data.seed,
    )
    model = build_classifier(
        image_size=config.data.image_size,
        num_classes=len(class_names),
        convolution_filters=config.model.convolution_filters,
        dense_units=config.model.dense_units,
        dropout=config.model.dropout,
        learning_rate=config.model.learning_rate,
    )
    model.summary()

    reports_dir = config.output.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    callbacks = create_callbacks(
        best_model_path=config.output.best_model,
        csv_log_path=reports_dir / "training_log.csv",
        patience=config.training.patience,
        min_delta=config.training.min_delta,
    )
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=config.training.epochs,
        callbacks=callbacks,
    )

    config.output.last_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(config.output.last_model)
    values = save_history(history, reports_dir / "history.json")
    plot_history(values, reports_dir / "training_curves.png")
    (reports_dir / "class_names.json").write_text(
        json.dumps(list(class_names), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Meilleur modèle : {config.output.best_model}")
    print(f"Dernier modèle : {config.output.last_model}")
    print(f"Rapports : {reports_dir}")


if __name__ == "__main__":
    main()
