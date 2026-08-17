from pathlib import Path

from PIL import Image

from deepmessier.preprocessing import normalize_image, prepare_class_directory


def test_normalize_image_preserves_content_on_square_canvas() -> None:
    source = Image.new("RGB", (80, 40), color=(255, 0, 0))

    output = normalize_image(source, (64, 64))

    assert output.mode == "RGB"
    assert output.size == (64, 64)
    assert output.getpixel((32, 32)) == (255, 0, 0)
    assert output.getpixel((32, 0)) == (0, 0, 0)


def test_prepare_class_directory_generates_rotations(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    Image.new("RGB", (20, 10), color=(10, 20, 30)).save(source / "sample.jpg")

    written = prepare_class_directory(
        source,
        destination,
        size=(32, 32),
        rotations=(0, 90, 180, 270),
    )

    assert written == 4
    assert len(list(destination.glob("*.png"))) == 4
