"""A page mask at eight pixels to a byte, for keeping one between steps."""

from dataclasses import dataclass
from typing import Self

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, eq=False)
class PackedMask:
    """A mask of a page, packed.

    Attributes:
        bits: Rows of ``np.packbits``, whose last byte is padded; read-only.
        width: Pixels in a row, which ``bits`` alone does not tell.
    """

    bits: NDArray[np.uint8]
    width: int

    @classmethod
    def of(cls, mask: NDArray[np.bool_] | NDArray[np.uint8]) -> Self:
        """Pack a mask, or a bilevel page as the mask of its white pixels.

        Args:
            mask (numpy.ndarray of numpy.bool or numpy.uint8): (H, W) mask, set where
                it is not 0. Not modified or kept.

        Returns:
            PackedMask: The packed mask.
        """
        bits = np.packbits(mask, axis=1)
        bits.flags.writeable = False
        return cls(bits, mask.shape[1])

    def __invert__(self) -> Self:
        """Return the mask that is set where this one is not."""
        bits = np.invert(self.bits)
        # The padding stays 0, as np.packbits leaves it.
        bits[:, -1:] &= np.uint8(0xFF << -self.width % 8 & 0xFF)
        bits.flags.writeable = False
        return type(self)(bits, self.width)

    @property
    def shape(self) -> tuple[int, int]:
        """(height, width) of the mask."""
        return len(self.bits), self.width

    def unpacked(self) -> NDArray[np.bool_]:
        """Return the mask as a new (H, W) array."""
        return np.unpackbits(self.bits, axis=1, count=self.width).view(np.bool_)

    def bilevel(self) -> NDArray[np.uint8]:
        """Return a new (H, W) page, 255 where the mask is set and 0 elsewhere."""
        page = self.unpacked().view(np.uint8)
        cv2.threshold(page, 0, 255, cv2.THRESH_BINARY, dst=page)
        return page
