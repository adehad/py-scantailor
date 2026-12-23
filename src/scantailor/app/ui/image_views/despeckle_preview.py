"""The despeckling tab: the page with the specks a level removes marked.

Specks are drawn red and the area around them is tinted red, fading out with
distance, so that they can be found on a page of mostly white. Pictures of a
mixed page are shown as they are. Despeckling a full page takes a noticeable
fraction of a second, so the preview is computed on the global thread pool and
only the newest request is shown.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from scantailor.filters.output.despeckle import DespeckleLevel, DespeckleStrength
from scantailor.imageproc.despeckle import despeckle
from scantailor.imageproc.packed_mask import PackedMask

SPECKLE_RGB = (255, 0, 0)
_INK = 0
_BACKGROUND = 255
# The tint reaches this far from a speck at 600 dpi, which scales with the
# resolution, and is this opaque next to it.
_HALO_RADIUS_AT_600_DPI = 45.0
_REFERENCE_DPI = 600
_HALO_PEAK_ALPHA = 0.7
# Without a single speck the whole page gets this tint.
_NO_SPECKS_ALPHA = 0.3


def despeckle_preview(
    binary: NDArray[np.uint8],
    dpi: int,
    level: DespeckleLevel | DespeckleStrength,
    page: NDArray[np.uint8] | None = None,
) -> NDArray[np.uint8]:
    """Draw a page with the ink that despeckling would remove in red.

    Args:
        binary (NDArray[np.uint8]): Bilevel page before despeckling, 0 is ink.
            Not modified.
        dpi (int): Resolution of ``binary``; the smaller of both axes.
        level (DespeckleLevel | DespeckleStrength): The level or in-between strength
            to preview.
        page (NDArray[np.uint8] | None): The output page, gray or RGB, of the
            same height and width. Its pictures show through and the ink of
            ``binary`` is drawn black over it. A white page when None. Not
            modified.

    Returns:
        NDArray[np.uint8]: RGB image of the same height and width: ink that stays
            black, ink that goes red with a red tint that fades with distance,
            and the rest as on the page.
    """
    shown = _rgb_with_ink(page, binary)
    if not level.is_enabled():
        return shown
    kept = despeckle(binary, dpi, level.to_factor())
    specks = (binary == _INK) & (kept != _INK)
    del kept
    if specks.any():
        _tint_around(shown, specks, dpi)
        shown[specks] = SPECKLE_RGB
    else:
        _tint_evenly(shown)
    return shown


def _rgb_with_ink(
    page: NDArray[np.uint8] | None, binary: NDArray[np.uint8]
) -> NDArray[np.uint8]:
    """Return the page, white when None, in RGB with the ink of ``binary`` black."""
    if page is None:
        page = np.full(binary.shape, _BACKGROUND, dtype=np.uint8)
    elif page.ndim == 3:
        page = np.ascontiguousarray(page[:, :, :3])
    # A cv2 mask selects what is nonzero, here the background; the rest is 0.
    shown = cv2.bitwise_and(page, page, mask=binary)
    if shown.ndim == 2:
        shown = cv2.cvtColor(shown, cv2.COLOR_GRAY2RGB)
    return np.asarray(shown, dtype=np.uint8)


def _blended_with_red(
    pixels: NDArray[np.uint8], alpha: NDArray[np.float32]
) -> NDArray[np.uint8]:
    """Blend ``(N, 3)`` RGB pixels with red, each at its own opacity."""
    weight = alpha[:, None]
    red = np.array(SPECKLE_RGB, dtype=np.float32)
    # npd: ok callers pass a table or only the tinted pixels
    return (pixels * (1.0 - weight) + red * weight).astype(np.uint8)


def _black_mask(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Return 255 where an RGB image is black and 0 elsewhere."""
    return np.asarray(cv2.inRange(image, (0, 0, 0), (0, 0, 0)), dtype=np.uint8)


def _tint_evenly(image: NDArray[np.uint8]) -> None:
    """Blend red into every pixel of an RGB image that is not black."""
    levels = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    alpha = np.full(256, _NO_SPECKS_ALPHA, dtype=np.float32)
    table = _blended_with_red(levels, alpha)[None]
    tinted = cv2.LUT(image, table)
    cv2.copyTo(tinted, cv2.bitwise_not(_black_mask(image)), image)


def _tint_around(image: NDArray[np.uint8], specks: NDArray[np.bool_], dpi: int) -> None:
    """Blend red into the pixels near specks, leaving black pixels alone."""
    radius = _HALO_RADIUS_AT_600_DPI * dpi / _REFERENCE_DPI
    away_from_specks = np.where(specks, np.uint8(0), np.uint8(1))
    distance = cv2.distanceTransform(
        away_from_specks, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    del away_from_specks
    tinted = (distance < radius) & (_black_mask(image) == 0)
    alpha = _HALO_PEAK_ALPHA * (1.0 - np.square(distance[tinted]) / (radius * radius))
    del distance
    image[tinted] = _blended_with_red(image[tinted], alpha)


@dataclass(frozen=True, eq=False)
class DespeckleSource:
    """What a despeckling preview is drawn from.

    Attributes:
        binary: The page before despeckling, not set where there is ink.
        dpi: Resolution of ``binary``; the smaller of both axes.
        level: The level or in-between strength to preview.
        page: The output page, gray or RGB, of the same height and width; None
            for a white page.
    """

    binary: PackedMask
    dpi: int
    level: DespeckleLevel | DespeckleStrength
    page: NDArray[np.uint8] | None = None

    def gives_same_preview(self, other: DespeckleSource) -> bool:
        """Tell whether both sources give the same preview.

        The preview paints over the ink of ``binary``, so the pages may differ
        there, as renders at two despeckling levels do.

        Args:
            other (DespeckleSource): The source to compare with.

        Returns:
            bool: True when neither the ink, the level nor anything visible of
                the page differs.
        """
        return (
            self.dpi == other.dpi
            and self.level.to_factor() == other.level.to_factor()
            and self.binary.shape == other.binary.shape
            and np.array_equal(self.binary.bits, other.binary.bits)
            and _same_outside_ink(self.page, other.page, self.binary)
        )


def _same_outside_ink(
    page: NDArray[np.uint8] | None,
    other: NDArray[np.uint8] | None,
    binary: PackedMask,
) -> bool:
    if page is None or other is None:
        return page is other
    if page.shape != other.shape:
        return False
    background = binary.unpacked().view(np.uint8)
    return cv2.norm(page, other, cv2.NORM_INF, mask=background) == 0


class _Signals(QObject):
    done = Signal(int, object)


class _Job(QRunnable):
    def __init__(self, token: int, source: DespeckleSource, signals: _Signals) -> None:
        super().__init__()
        self._token = token
        self._source = source
        self._signals = signals

    def run(self) -> None:
        source = self._source
        preview = despeckle_preview(
            source.binary.bilevel(), source.dpi, source.level, source.page
        )
        try:
            self._signals.done.emit(self._token, preview)
        except RuntimeError:
            pass  # The previewer was deleted while the job ran.


class DespecklePreviewer(QObject):
    """Computes despeckle previews in the background.

    Signals:
        preview_ready: The newest requested preview is done (RGB ndarray).
    """

    preview_ready = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        """Create the previewer.

        Args:
            parent (QObject | None): Parent object.
        """
        super().__init__(parent)
        self._latest = 0
        self._signals = _Signals(self)
        self._signals.done.connect(self._on_done)

    def request(self, source: DespeckleSource) -> None:
        """Preview a source; a preview still running is dropped.

        Args:
            source (DespeckleSource): What to preview; its pixels are not changed
                afterwards by the caller.
        """
        self._latest += 1
        QThreadPool.globalInstance().start(_Job(self._latest, source, self._signals))

    def cancel(self) -> None:
        """Drop the preview that is still running, if any."""
        self._latest += 1

    def _on_done(self, token: int, preview: NDArray[np.uint8]) -> None:
        if token == self._latest:
            self.preview_ready.emit(preview)
