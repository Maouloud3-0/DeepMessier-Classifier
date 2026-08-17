"""Normalize image folders while preserving aspect ratio."""

from __future__ import annotations

import argparse
from pathlib import Path

from deepmessier.preprocessing import prepare_class_directory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Dossier contenant un sous-dossier par classe")
    parser.add_argument("destination", help="Dossier de sortie")
    parser.add_argument("--size", type=int, default=224, help="Dimension carrée de sortie")
    parser.add_argument(
        "--rotations",
        type=int,
        nargs="+",
        default=[0, 90, 180, 270],
        help="Angles déterministes à générer",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = Path(args.source).resolve()
    destination = Path(args.destination).resolve()
    class_directories = sorted(path for path in source.iterdir() if path.is_dir())
    if not class_directories:
        raise SystemExit(f"Aucune classe trouvée dans {source}")

    total = 0
    for class_directory in class_directories:
        written = prepare_class_directory(
            source=class_directory,
            destination=destination / class_directory.name,
            size=(args.size, args.size),
            rotations=tuple(args.rotations),
            overwrite=args.overwrite,
        )
        total += written
        print(f"{class_directory.name}: {written} image(s)")

    print(f"Total : {total} image(s) écrite(s) dans {destination}")


if __name__ == "__main__":
    main()
