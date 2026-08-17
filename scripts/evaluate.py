"""Evaluate a trained DeepMessier model on a labelled directory."""

from __future__ import annotations

import argparse
from pathlib import Path

from tensorflow import keras

from deepmessier.config import load_config
from deepmessier.data import load_image_directory
from deepmessier.evaluation import evaluate_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", help="Modèle .keras à évaluer")
    parser.add_argument("--validation-dir", help="Dossier de validation à utiliser")
    parser.add_argument("--output-dir", help="Dossier des rapports générés")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    model_path = Path(args.model).resolve() if args.model else config.output.best_model
    validation_dir = (
        Path(args.validation_dir).resolve()
        if args.validation_dir
        else config.data.validation_dir
    )
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else config.output.reports_dir / "evaluation"
    )

    dataset, class_names = load_image_directory(
        validation_dir,
        config.data.image_size,
        config.data.batch_size,
        config.data.seed,
        shuffle=False,
    )
    model = keras.models.load_model(model_path)
    report, _ = evaluate_dataset(model, dataset, class_names, output_dir)
    print(f"Accuracy : {report['accuracy']:.2%}")
    print(f"Rapports : {output_dir}")


if __name__ == "__main__":
    main()
