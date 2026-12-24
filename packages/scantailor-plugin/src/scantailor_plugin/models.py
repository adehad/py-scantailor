"""What a plugin receives and returns."""

from pathlib import Path
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    model_validator,
)
from typing_extensions import Self

Pixels = Annotated[float, Field(allow_inf_nan=False)]
FROM_ANY_VERSION = {"skip_unknown_keys": True}


class PluginModel(BaseModel):
    """Base of every value that crosses between ScanTailor and a plugin.

    Each side has its own copy of this package, so either can be the newer one.
    Validating with the context `FROM_ANY_VERSION` skips keys that only the other
    side knows. Without it, a misspelt name is an error.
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
    """

    image: Path
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    dpi_x: float = Field(gt=0, allow_inf_nan=False)
    dpi_y: float = Field(gt=0, allow_inf_nan=False)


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


class Word(PluginModel):
    """One word.

    Attributes:
        text: The word without spaces, in the order it is read and typed. This
            holds for right-to-left scripts too.
        box: Where the word is on the page.
        confidence: How sure the plugin is, 0 to 1, or None when it cannot tell.
    """

    text: str = Field(pattern=r"^\S+$")
    box: Box
    confidence: float | None = Field(default=None, ge=0, le=1)


class Line(PluginModel):
    """A line of text, with its words in reading order."""

    words: list[Word] = Field(min_length=1)
