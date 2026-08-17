"""Convolutional neural network definition."""

from __future__ import annotations


def build_classifier(
    image_size: tuple[int, int],
    num_classes: int,
    convolution_filters: tuple[int, ...] = (32, 64, 128),
    dense_units: int = 128,
    dropout: float = 0.35,
    learning_rate: float = 0.001,
):
    """Build and compile a compact CNN for Messier object classification."""

    from tensorflow import keras

    if num_classes < 2:
        raise ValueError("Le classificateur nécessite au moins deux classes.")

    layers: list[keras.layers.Layer] = [
        keras.layers.Input(shape=(*image_size, 3), name="image"),
        keras.layers.RandomFlip("horizontal_and_vertical", name="random_flip"),
        keras.layers.RandomRotation(0.125, name="random_rotation"),
        keras.layers.RandomZoom(0.15, name="random_zoom"),
        keras.layers.Rescaling(1.0 / 255.0, name="rescale"),
    ]

    for index, filters in enumerate(convolution_filters, start=1):
        layers.extend(
            [
                keras.layers.Conv2D(
                    filters,
                    3,
                    padding="same",
                    use_bias=False,
                    name=f"conv_{index}",
                ),
                keras.layers.BatchNormalization(name=f"batch_norm_{index}"),
                keras.layers.Activation("relu", name=f"relu_{index}"),
                keras.layers.MaxPooling2D(name=f"pool_{index}"),
            ]
        )

    layers.extend(
        [
            keras.layers.GlobalAveragePooling2D(name="global_average_pooling"),
            keras.layers.Dense(dense_units, activation="relu", name="dense"),
            keras.layers.Dropout(dropout, name="dropout"),
            keras.layers.Dense(num_classes, activation="softmax", name="predictions"),
        ]
    )

    model = keras.Sequential(layers, name="deepmessier_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
