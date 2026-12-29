"""Binarization options for the output filter.

This module defines binarization methods and their parameters.
"""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

MIN_WINDOW_SIZE = 3
"""Least window size, from upstream's controls for binarization and Wiener."""

MAX_WINDOW_SIZE = 9999
"""Greatest window size, from upstream's controls.

A window is clipped at the image border, so even this one stays valid on a small page.
"""

MIN_COEFFICIENT = 0.0
"""Least coefficient of the binarization methods.

Upstream's coefficient controls start at 0.01. This is 0 so that a page stored with a
coefficient of 0 shows that value and can return to it.
"""

MAX_COEFFICIENT = 9.99


class BinarizationMethod(Enum):
    """Binarization algorithm to use.

    - :attr:`OTSU`: Otsu's method, an automatic global threshold.
    - :attr:`SAUVOLA`: Sauvola's local adaptive threshold.
    - :attr:`WOLF`: Wolf's local adaptive threshold, an improved Sauvola.
    - :attr:`FOX`: Wolf with Singh's local contrast.
    - :attr:`WINDOW`: Dynamic window method of Bataineh et al.
    - :attr:`BRADLEY`: Bradley's simple local adaptive threshold.
    - :attr:`GRAD`: Gradient snip, a local mean blended with a page level taken where
      the contrast is.
    - :attr:`EDGEPLUS`: Edge division with the edge enhancement term only.
    - :attr:`BLURDIV`: Edge division with the blur division term only.
    - :attr:`EDGEDIV`: Edge division with edge enhancement and illumination
      normalization.
    """

    OTSU = "otsu"
    SAUVOLA = "sauvola"
    WOLF = "wolf"
    FOX = "fox"
    WINDOW = "window"
    BRADLEY = "bradley"
    GRAD = "grad"
    EDGEPLUS = "edgeplus"
    BLURDIV = "blurdiv"
    EDGEDIV = "edgediv"

    @classmethod
    def from_string(cls, value: str) -> BinarizationMethod:
        """Parse a BinarizationMethod from its string value."""
        for method in cls:
            if method.value == value:
                return method
        return cls.OTSU

    def __str__(self) -> str:
        """Return the string value."""
        return self.value


class ColorSegmenterOptions(BaseModel):
    """Options for colouring the binarised foreground from the original page."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = False
    """Segment the foreground into a few colours instead of black."""
    noise_reduction: int = Field(default=7, ge=0)
    """Strength of noise removal, higher removes more."""
    red_threshold_adjustment: int = 0
    """Shift of the red channel threshold."""
    green_threshold_adjustment: int = 0
    """Shift of the green channel threshold."""
    blue_threshold_adjustment: int = 0
    """Shift of the blue channel threshold."""


class BinarizationOptions(BaseModel):
    """Options for image binarization (black and white conversion).

    These settings control how color/grayscale images are converted
    to pure black and white.

    C++ reads the one Sauvola coefficient for Bradley, EdgePlus, BlurDiv and
    EdgeDiv. The fields of these methods stay separate so that each method keeps
    its own control in the options widget, and the C++ project import copies
    the Sauvola coefficient into the fields a method reads, so an imported
    project binarises as it did in C++.
    """

    model_config = ConfigDict(frozen=True)

    method: BinarizationMethod = BinarizationMethod.OTSU
    """The binarization algorithm to use."""
    threshold_adjustment: int = Field(default=0, ge=-100, le=100)
    """Global threshold adjustment (-100 to 100).

    Positive values make image darker (more black).
    """
    window_size: int = Field(default=200, ge=MIN_WINDOW_SIZE, le=MAX_WINDOW_SIZE)
    """Window size for local methods (every method but Otsu), 3-9999."""
    sauvola_coef: float = Field(default=0.34, ge=MIN_COEFFICIENT, le=MAX_COEFFICIENT)
    """Sauvola's k coefficient (0.0-9.99)."""
    wolf_coef: float = Field(default=0.3, ge=MIN_COEFFICIENT, le=MAX_COEFFICIENT)
    """Wolf's k coefficient (0.0-9.99); Fox, Window and Grad read it too."""
    wolf_lower_bound: int = Field(default=1, ge=0, le=255)
    """Wolf's lower bound (0-255); Fox, Window and Grad read it too."""
    wolf_upper_bound: int = Field(default=254, ge=0, le=255)
    """Wolf's upper bound (0-255); Fox, Window and Grad read it too."""
    bradley_coef: float = Field(default=0.34, ge=MIN_COEFFICIENT, le=MAX_COEFFICIENT)
    """Bradley's k coefficient (0.0-9.99).

    Higher values make it easier for pixels to be classified as foreground (black).
    """
    edge_div_kep: float = Field(default=0.5, ge=MIN_COEFFICIENT, le=MAX_COEFFICIENT)
    """Edge enhancement weight (0.0-9.99), read by EdgePlus and EdgeDiv.

    Higher = more edge enhancement.
    """
    edge_div_kbd: float = Field(default=0.5, ge=MIN_COEFFICIENT, le=MAX_COEFFICIENT)
    """Blur division weight (0.0-9.99), read by BlurDiv and EdgeDiv.

    Higher = more illumination normalization.
    """
    normalize_illumination: bool = True
    """Normalize illumination before binarization."""
    savitzky_golay_smoothing: bool = True
    """Smooth the gray image before binarization."""
    morphological_smoothing: bool = True
    """Apply morphological smoothing after binarization."""
    color_segmenter: ColorSegmenterOptions = Field(
        default_factory=ColorSegmenterOptions
    )
    """Options for colouring the foreground."""

    def with_method(self, method: BinarizationMethod) -> BinarizationOptions:
        """Create a copy with a different binarization method."""
        return self.model_copy(update={"method": method})

    def with_threshold_adjustment(self, adjustment: int) -> BinarizationOptions:
        """Create a copy with a different threshold adjustment."""
        return self.model_copy(update={"threshold_adjustment": adjustment})

    def with_window_size(self, size: int) -> BinarizationOptions:
        """Create a copy with a different window size."""
        return self.model_copy(update={"window_size": size})
