"""A box as the user drew it, and how it looks once the page has moved."""

from typing import Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from .content_box import ContentBox

# Corners that move by less than this many pixels moved by float noise alone.
_SAME_PLACE_PX = 1e-3


class DrawnBox(BaseModel):
    """What the user drew, kept in the view it was drawn in.

    Attributes:
        box (ContentBox): The content box or page box as drawn, never clipped.
        view_transform (list[list[float]]): 3x3 matrix from the source image's
            pixels to the view ``box`` is in; empty when unknown.
    """

    box: ContentBox
    view_transform: list[list[float]] = []

    def placed_in(self, view: list[list[float]]) -> Self:
        """Return the drawing with ``view`` recorded, unless it has a view already.

        Args:
            view (list[list[float]]): 3x3 source-to-view matrix; empty when unknown.
        """
        if self.view_transform or not view:
            return self
        return self.model_copy(update={"view_transform": view})

    def seen_in(self, view: NDArray[np.float64] | None) -> ContentBox:
        """Return the smallest upright box around the drawing in another view.

        Args:
            view (numpy.ndarray of numpy.float64 | None): 3x3 source-to-view matrix,
                or None when unknown.

        Returns:
            ContentBox: ``box`` itself when it is empty, when either view is
            unknown or unusable, or when the two views put it in the same place.
        """
        if self.box.is_empty() or not self.view_transform or view is None:
            return self.box
        try:
            to_view = view @ np.linalg.inv(
                np.asarray(self.view_transform, dtype=np.float64)
            )
        except ValueError, np.linalg.LinAlgError:
            return self.box
        left, top, right, bottom = (
            self.box.left,
            self.box.top,
            self.box.right,
            self.box.bottom,
        )
        corners = np.array(
            [
                [left, top, 1.0],
                [right, top, 1.0],
                [right, bottom, 1.0],
                [left, bottom, 1.0],
            ]
        )
        mapped = corners @ to_view.T
        if np.allclose(mapped, corners, rtol=0.0, atol=_SAME_PLACE_PX):
            return self.box
        xs, ys = mapped[:, 0], mapped[:, 1]
        return ContentBox.from_ltrb(
            float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        )
