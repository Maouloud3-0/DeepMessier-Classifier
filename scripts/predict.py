"""Predict the Messier class of one astronomical image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tensorflow import keras

from deepmessier.config import load_config
from deepmessier.visualization import load_image_batch, predict_top_k, save_feature_maps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Image astronomique à classifier")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", help="Modèle .keras à utiliser")
    parser.add_argument("--labels", help="Fichier JSON contenant les classes")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--feature-maps",
        action="store_true",
        help="Générer les feature maps des couches convolutives",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    model_path = Path(args.model).resolve() if args.model else config.output.best_model
    labels_path = (
        Path(args.labels).resolve()
        if args.labels
        else config.output.reports_dir / "class_names.json"
    )

    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    model = keras.models.load_model(model_path)
    image_batch = load_image_batch(args.image, config.data.image_size)
    predictions = predict_top_k(model, image_batch, labels, top_k=args.top_k)

    for label, probability in predictions:
        print(f"{label}: {probability:.2%}")

    if args.feature_maps:
        outputs = save_feature_maps(
            model,
            image_batch,
            config.output.reports_dir / "feature_maps",
        )
        print(f"{len(outputs)} visualisation(s) enregistrée(s).")


if __name__ == "__main__":
    main()
