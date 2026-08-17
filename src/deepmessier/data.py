"""TensorFlow dataset loading utilities."""

from __future__ import annotations

from pathlib import Path


def load_image_directory(
    directory: str | Path,
    image_size: tuple[int, int],
    batch_size: int,
    seed: int,
    shuffle: bool,
):
    """Load a labelled image directory with one subdirectory per class."""

    import tensorflow as tf

    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"Dossier de données introuvable : {path}")

    dataset = tf.keras.utils.image_dataset_from_directory(
        path,
        labels="inferred",
        label_mode="categorical",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed if shuffle else None,
    )
    class_names = tuple(dataset.class_names)
    return dataset.prefetch(tf.data.AUTOTUNE), class_names


def load_datasets(
    train_dir: str | Path,
    validation_dir: str | Path,
    image_size: tuple[int, int],
    batch_size: int,
    seed: int,
):
    """Load train and validation datasets and check their classes."""

    train, train_classes = load_image_directory(
        train_dir, image_size, batch_size, seed, shuffle=True
    )
    validation, validation_classes = load_image_directory(
        validation_dir, image_size, batch_size, seed, shuffle=False
    )

    if train_classes != validation_classes:
        raise ValueError(
            "Les classes d'entraînement et de validation diffèrent : "
            f"{train_classes} != {validation_classes}"
        )

    return train, validation, train_classes
