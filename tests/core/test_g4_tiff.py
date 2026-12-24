"""Tests for scantailor.core.g4_tiff and the page writers on top of it."""

import tracemalloc

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from scantailor.core.image_io import write_image, write_packed_page
from scantailor.core.models import Dpi


def _speckled(height: int, width: int) -> NDArray[np.bool_]:
    """Make a page of random black specks.

    Args:
        height (int): Rows.
        width (int): Columns.

    Returns:
        NDArray[np.bool_]: The page, True being black.
    """
    return np.random.default_rng(1).random((height, width)) < 0.1


@pytest.mark.parametrize(
    ("height", "width", "dpi"),
    [
        pytest.param(1, 1, None, id="one-pixel"),
        pytest.param(40, 64, Dpi(horizontal=600, vertical=300), id="whole-bytes"),
        pytest.param(700, 1501, Dpi.uniform(600), id="part-byte-and-many-strips"),
        pytest.param(2, 530_001, None, id="row-longer-than-a-strip"),
    ],
)
def test_a_packed_page_gives_the_file_pillow_saves(tmp_path, height, width, dpi):
    """Pins the arguments of Pillow's libtiff encoder, which its docs leave out."""
    black = _speckled(height, width)
    packed = np.packbits(black, axis=1)
    packed.flags.writeable = False
    expected, written = tmp_path / "pillow.tif", tmp_path / "packed.tif"
    options = {} if dpi is None else {"dpi": (dpi.horizontal, dpi.vertical)}
    Image.fromarray(~black).save(expected, compression="group4", **options)

    write_packed_page(written, packed, width, dpi)

    assert written.read_bytes() == expected.read_bytes()


@pytest.mark.parametrize(
    "packed",
    [
        pytest.param(np.zeros((4, 2), np.uint8), id="too-narrow"),
        pytest.param(np.zeros((4, 4), np.uint8), id="too-wide"),
        pytest.param(np.zeros((4, 3), np.bool_), id="not-bytes"),
        pytest.param(np.zeros((0, 3), np.uint8), id="empty"),
    ],
)
def test_rows_that_do_not_fit_the_width_are_refused_and_the_old_file_kept(
    tmp_path, packed
):
    path = tmp_path / "page.tif"
    path.write_bytes(b"earlier page")

    with pytest.raises(ValueError, match="Not packed rows of 20 pixels"):
        write_packed_page(path, packed, 20)

    assert path.read_bytes() == b"earlier page"
    assert list(tmp_path.iterdir()) == [path]


def test_saving_a_mask_as_g4_makes_no_other_page_of_bytes(tmp_path):
    black = _speckled(2000, 1600)
    write_image(tmp_path / "warm.tif", black[:8, :8])

    tracemalloc.start()
    try:
        write_image(tmp_path / "page.tif", black)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < black.size / 2
