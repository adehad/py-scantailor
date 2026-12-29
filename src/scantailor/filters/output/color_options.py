"""Options shared by the grayscale and colour output paths."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from .binarization import MAX_WINDOW_SIZE, MIN_WINDOW_SIZE


class FillingColor(Enum):
    """Colour used for the margins outside the content area."""

    BACKGROUND = "background"
    """The dominant background colour of the page."""
    WHITE = "white"
    """White (black when the output is white on black)."""
    BLACK = "black"
    """Black (white when the output is white on black)."""


class PosterizationOptions(BaseModel):
    """Options for reducing the number of colours in the output."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = False
    """Posterize the output."""
    level: int = Field(default=4, ge=2, le=255)
    """Cells per colour channel, 2 to 255; fewer cells give fewer colours."""
    normalization_enabled: bool = False
    """Stretch the colour range before posterizing and write the stretched colours."""
    force_black_and_white: bool = True
    """Turn grayish dark colours black and light ones white."""


class ColorCommonOptions(BaseModel):
    """Options for grayscale and colour output."""

    model_config = ConfigDict(frozen=True)

    fill_offcut: bool = True
    """Paint everything outside the page outline (the cut-off part of a neighbouring
    page, for instance) with the filling colour.
    """
    fill_outside_page_box: bool = False
    """Ignore the page outline.

    The margin colour, illumination and the kept area then come from the whole output
    rectangle. Takes the place of :attr:`fill_offcut` when both are set.
    """
    fill_margins: bool = True
    """Paint everything outside the content area with the filling colour."""
    normalize_illumination: bool = False
    """Flatten uneven lighting before output."""
    filling_color: FillingColor = FillingColor.BACKGROUND
    """Colour used when filling margins."""
    wiener_coef: float = Field(default=0.0, ge=0.0, le=1.0)
    """Strength of the Wiener colour filter, 0 (off) to 1."""
    wiener_window_size: int = Field(default=5, ge=MIN_WINDOW_SIZE, le=MAX_WINDOW_SIZE)
    """Side of the Wiener filter window in pixels."""
    posterization: PosterizationOptions = Field(default_factory=PosterizationOptions)
    """Colour reduction options."""
