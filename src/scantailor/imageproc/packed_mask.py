"""A page mask at eight pixels to a byte, for keeping one between steps."""

from dataclasses import dataclass
from typing import Self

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
    def of(cls, mask: NDArray[np.bool_]) -> Self:
        """Pack a mask.

        Args:
            mask (NDArray[np.bool_]): (H, W) mask. Not modified or kept.

        Returns:
            PackedMask: The packed mask.
        """
        bits = np.packbits(mask, axis=1)
        bits.flags.writeable = False
        return cls(bits, mask.shape[1])

    def unpacked(self) -> NDArray[np.bool_]:
        """Return the mask as a new (H, W) array."""
        return np.unpackbits(self.bits, axis=1, count=self.width).view(np.bool_)
