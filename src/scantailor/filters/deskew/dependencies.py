"""What a stored deskew angle was detected from."""

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

# Outline coordinates are pixels; anything below this is float noise.
_OUTLINE_TOLERANCE_PX = 1e-3

# Fields that say how an angle was found and so never change a picture made with it.
DETECTION_SETTINGS = frozenset({"dpi", "measures_polarity", "content_based"})


class Dependencies(BaseModel):
    """Upstream geometry and settings a detected skew angle depends on.

    Attributes:
        page_outline: Polygon of the page, in oriented source pixels, as left
            by Page Split; empty when unknown.
        rotation_degrees: Orthogonal rotation applied by Fix Orientation.
        dpi: Resolution the page was taken to have; None when unknown.
        measures_polarity: Whether a page of light content on dark was looked
            for and inverted; None when unknown.
        content_based: Whether the page content, not the top page edge, gave the
            rotation; None when unknown. ``Filter`` records and compares it.
    """

    model_config = ConfigDict(frozen=True)

    page_outline: tuple[tuple[float, float], ...] = ()
    rotation_degrees: int = 0
    dpi: int | None = None
    measures_polarity: bool | None = None
    content_based: bool | None = None

    @classmethod
    def of(
        cls,
        page_outline: NDArray[np.float64],
        rotation_degrees: int,
        dpi: int | None = None,
        measures_polarity: bool | None = None,
    ) -> Dependencies:
        """Build from a polygon given as an (N, 2) array of (x, y)."""
        return cls(
            page_outline=tuple((float(x), float(y)) for x, y in page_outline),
            rotation_degrees=rotation_degrees,
            dpi=dpi,
            measures_polarity=measures_polarity,
        )

    def is_null(self) -> bool:
        """Return True when nothing is known about the original detection."""
        return not self.page_outline

    def filled_from(self, current: Dependencies) -> Dependencies:
        """Return a copy with an unknown resolution or polarity setting filled in."""
        return self.model_copy(
            update={
                name: getattr(current, name)
                for name in ("dpi", "measures_polarity")
                if getattr(self, name) is None
            }
        )

    def matches(self, other: Dependencies) -> bool:
        """Tell whether both describe the same input to detection.

        A resolution or polarity setting that either side does not know counts
        as the same. The method is left out, since a manual rotation has none.
        """
        if self.rotation_degrees != other.rotation_degrees:
            return False
        if _differ(self.dpi, other.dpi):
            return False
        if _differ(self.measures_polarity, other.measures_polarity):
            return False
        if len(self.page_outline) != len(other.page_outline):
            return False
        return bool(
            np.allclose(
                np.asarray(self.page_outline, dtype=np.float64),
                np.asarray(other.page_outline, dtype=np.float64),
                rtol=0.0,
                atol=_OUTLINE_TOLERANCE_PX,
            )
        )


def _differ(first: int | None, second: int | None) -> bool:
    return first is not None and second is not None and first != second
