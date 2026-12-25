"""Draw the sample pages that `check` sends to a plugin.

Run with: uv run --with pillow tools/make_samples.py FONT.ttf
"""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SAMPLES = Path(__file__).parents[1] / "src" / "scantailor_plugin" / "samples"
SIZE = (1240, 620)
DPI = 300
TEXT = ("The quick brown fox", "jumps over 13 lazy dogs", "while nobody is looking")


def main(font_file: str) -> None:
    """Write both pages, their size and the position of each word."""
    font = ImageFont.truetype(font_file, 64)
    page = Image.new("L", SIZE, 255)
    draw = ImageDraw.Draw(page)
    lines = []
    for number, text in enumerate(TEXT):
        words = []
        for start, word in _words(text):
            left = 120 + draw.textlength(text[:start], font=font)
            top = 120 + number * 130
            draw.text((left, top), word, font=font, fill=0)
            edges = draw.textbbox((left, top), word, font=font)
            box = dict(zip(("left", "top", "right", "bottom"), edges, strict=True))
            words.append({"text": word, "box": box})
        lines.append({"words": words})
    SAMPLES.mkdir(exist_ok=True)
    _save(page, "words.tif")
    _save(Image.new("L", SIZE, 255), "blank.tif")
    _write(lines, "words.json")
    size = {"width": SIZE[0], "height": SIZE[1], "dpi_x": DPI, "dpi_y": DPI}
    _write(size, "size.json")


def _words(text: str) -> list[tuple[int, str]]:
    starts = [0, *(i + 1 for i, letter in enumerate(text) if letter == " ")]
    return list(zip(starts, text.split(), strict=True))


def _save(page: Image.Image, name: str) -> None:
    page.convert("1", dither=Image.Dither.NONE).save(
        SAMPLES / name, compression="group4", dpi=(DPI, DPI)
    )


def _write(data: object, name: str) -> None:
    text = json.dumps(data, indent=2) + "\n"
    (SAMPLES / name).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1])
