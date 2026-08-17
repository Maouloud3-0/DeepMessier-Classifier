"""Prediction and convolution feature-map visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_image_batch(path: str | Path, image_size: tuple[int, int]) -> np.ndarray:
    """Load one RGB image as an unscaled batch; scaling lives in the model."""

    from tensorflow import keras

    image = keras.utils.load_img(path, target_size=image_size)
    values = keras.utils.img_to_array(image)
    return np.expand_dims(values, axis=0)


def predict_top_k(model, image_batch: np.ndarray, labels: list[str], top_k: int = 3):
    """Return the most probable labels with their confidence scores."""

    probabilities = model.predict(image_batch, verbose=0)[0]
    indices = np.argsort(probabilities)[::-1][:top_k]
    return [(labels[index], float(probabilities[index])) for index in indices]


def save_feature_maps(model, image_batch: np.ndarray, output_dir: str | Path) -> list[Path]:
    """Save feature maps for every convolutional layer in a loaded model."""

    from tensorflow import keras

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    convolution_layers = [
        layer for layer in model.layers if isinstance(layer, keras.layers.Conv2D)
    ]
    if not convolution_layers:
        return []

    activation_model = keras.Model(
        inputs=model.inputs, outputs=[layer.output for layer in convolution_layers]
    )
    activations = activation_model.predict(image_batch, verbose=0)
    outputs: list[Path] = []

    for layer, activation in zip(convolution_layers, activations, strict=True):
        channels = min(activation.shape[-1], 32)
        columns = 8
        rows = int(np.ceil(channels / columns))
        figure, axes = plt.subplots(rows, columns, figsize=(12, 1.6 * rows))
        axes_array = np.atleast_1d(axes).ravel()
        for index, axis in enumerate(axes_array):
            axis.axis("off")
            if index < channels:
                axis.imshow(activation[0, :, :, index], cmap="viridis")
        figure.suptitle(f"Feature maps - {layer.name}")
        figure.tight_layout()
        output = destination / f"feature_maps_{layer.name}.png"
        figure.savefig(output, dpi=160, bbox_inches="tight")
        plt.close(figure)
        outputs.append(output)

    return outputs
