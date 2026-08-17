"""Image preparation helpers that do not depend on TensorFlow."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def iter_images(directory: str | Path) -> Iterable[Path]:
    """Yield supported image files from a directory in stable order."""

    root = Path(directory)
    return (
        path
        for path in sorted(root.iterdir(), key=lambda item: item.name.lower())
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def normalize_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Convert an image to RGB and fit it on a square canvas without distortion."""

    return ImageOps.pad(
        image.convert("RGB"),
        size,
        method=Image.Resampling.LANCZOS,
        color=(0, 0, 0),
        centering=(0.5, 0.5),
    )


def prepare_class_directory(
    source: str | Path,
    destination: str | Path,
    size: tuple[int, int],
    rotations: tuple[int, ...] = (0,),
    overwrite: bool = False,
) -> int:
    """Normalize a class directory and optionally create deterministic rotations."""

    source_path = Path(source)
    destination_path = Path(destination)
    destination_path.mkdir(parents=True, exist_ok=True)
    written = 0

    for index, image_path in enumerate(iter_images(source_path)):
        with Image.open(image_path) as image:
            normalized = normalize_image(image, size)
            for angle in rotations:
                output = destination_path / f"{image_path.stem}_{index:04d}_r{angle}.png"
                if output.exists() and not overwrite:
                    continue
                normalized.rotate(angle, expand=False).save(output, format="PNG", optimize=True)
                written += 1

    return written
