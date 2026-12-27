"""What a plugin receives and returns."""

import re
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from typing_extensions import Self

from .errors import PluginError

Pixels = Annotated[float, Field(allow_inf_nan=False)]
ColorName = Literal["warning", "error"]
_HEX_COLOR = r"^#[0-9a-fA-F]{6}$"
_SPACE_OR_CONTROL = re.compile(r"[\s\x00-\x1f\x7f-\x9f]")
LABELS_NAME = "labels.txt"
FROM_ANY_VERSION = {"skip_unknown_keys": True}


class PluginModel(BaseModel):
    """Base of every value that crosses between ScanTailor and a plugin.

    Validating with the context `FROM_ANY_VERSION` skips keys and colour names that
    only the other side knows. Without it, a misspelt name is an error.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _skip_unknown_keys(cls, data: Any, info: ValidationInfo) -> Any:
        if info.context != FROM_ANY_VERSION or not isinstance(data, dict):
            return data
        return {key: data[key] for key in data if key in cls.model_fields}


class Page(PluginModel):
    """A finished page.

    Attributes:
        image: The image file. Do not change it.
        width: Width in pixels.
        height: Height in pixels.
        dpi_x: Horizontal resolution.
        dpi_y: Vertical resolution.
        number: The page's place in the project, from 1. Pages the step does not use
            count too. ScanTailor does not call `on_page` again when only this changes.
        debug_folder: Where `debug_image` puts files, or None outside debug mode.
    """

    image: Path
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    dpi_x: float = Field(gt=0, allow_inf_nan=False)
    dpi_y: float = Field(gt=0, allow_inf_nan=False)
    number: int = Field(default=1, ge=1)
    debug_folder: Path | None = None

    def debug_image(self, label: str) -> Path | None:
        """Name a PNG file for an image that shows how the plugin works.

        ScanTailor shows each file in a tab. Outside debug mode there is nothing to
        write, so make the image only when this returns a file.

        Args:
            label (str): Title of the tab, such as "threshold".

        Returns:
            The file to write, or None outside debug mode.
        """
        if self.debug_folder is None:
            return None
        labels = self.debug_folder / LABELS_NAME
        earlier = labels.read_text(encoding="utf-8") if labels.exists() else ""
        title = " ".join(label.split())
        labels.write_text(f"{earlier}{title}\n", encoding="utf-8")
        return self.debug_folder / _debug_file_name(earlier.count("\n"))


def read_debug_images(folder: Path) -> list[tuple[str, Path]]:
    """List what a plugin wrote to the files of `Page.debug_image`.

    Args:
        folder (Path): The page's debug folder.

    Returns:
        Label and file of each image, in the order the plugin asked for them.
    """
    labels = folder / LABELS_NAME
    if not labels.exists():
        return []
    titles = labels.read_text(encoding="utf-8", errors="replace").split("\n")[:-1]
    images = [(t, folder / _debug_file_name(n)) for n, t in enumerate(titles)]
    return [(title, file) for title, file in images if file.is_file()]


def _debug_file_name(number: int) -> str:
    return f"{number:03d}.png"


class Box(PluginModel):
    """A rectangle in page pixels, measured from the top left corner."""

    left: Pixels
    top: Pixels
    right: Pixels
    bottom: Pixels

    @model_validator(mode="after")
    def _has_area(self) -> Self:
        if self.right <= self.left or self.bottom <= self.top:
            raise ValueError("a box needs right > left and bottom > top")
        return self


class Color(PluginModel):
    """A colour of the plugin's own, as `#rrggbb`, for each look of ScanTailor.

    Attributes:
        light: The colour in the light look.
        dark: The colour in the dark look.
    """

    light: str = Field(pattern=_HEX_COLOR)
    dark: str = Field(pattern=_HEX_COLOR)


class Word(PluginModel):
    """One word.

    Attributes:
        text: The word without spaces or control characters, in the order it is read
            and typed. This holds for right-to-left scripts too.
        box: Where the word is on the page.
        confidence: How sure the plugin is, 0 to 1, or None when it cannot tell.
        color: What marks the word on the page and in its text. "warning" and "error"
            are ScanTailor's own colours, amber and red. None is the colour every
            other word has.
    """

    text: str
    box: Box
    confidence: float | None = None
    color: ColorName | Color | None = None

    @field_validator("text")
    @classmethod
    def _is_one_word(cls, text: str) -> str:
        if not text:
            raise ValueError("the text of a word cannot be empty")
        if _SPACE_OR_CONTROL.search(text):
            raise ValueError("a word cannot have spaces or control characters")
        return text

    @field_validator("confidence")
    @classmethod
    def _is_a_share_of_one(cls, confidence: float | None) -> float | None:
        if confidence is not None and not 0 <= confidence <= 1:
            raise ValueError("the confidence of a word goes from 0 to 1")
        return confidence

    @field_validator("color", mode="before")
    @classmethod
    def _skip_unknown_names(cls, color: Any, info: ValidationInfo) -> Any:
        unknown = isinstance(color, str) and color not in get_args(ColorName)
        return None if unknown and info.context == FROM_ANY_VERSION else color


class Line(PluginModel):
    """A line of text, with its words in reading order."""

    words: list[Word] = Field(min_length=1)


def check_boxes(lines: list[Line], page: Page) -> None:
    """Refuse words that are not on the page.

    Args:
        lines (list[Line]): What a plugin found.
        page (Page): The page it read.

    Raises:
        PluginError: When the middle of a box is outside the page.
    """
    for line in lines:
        for word in line.words:
            across = (word.box.left + word.box.right) / 2
            down = (word.box.top + word.box.bottom) / 2
            if not (0 <= across <= page.width and 0 <= down <= page.height):
                raise PluginError(
                    f"the box of {word.text!r} is outside the page, which is "
                    f"{page.width} by {page.height} pixels: "
                    f"left {word.box.left:.0f}, top {word.box.top:.0f}, "
                    f"right {word.box.right:.0f}, bottom {word.box.bottom:.0f}"
                )
