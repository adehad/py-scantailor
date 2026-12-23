"""Pixel kernels stay within a fixed number of bytes per pixel.

Each budget is ``K * pixels`` plus a constant: K counts the page-sized arrays
the kernel's contract needs (its output and the masks or labels it must keep),
and the constant covers one row band. A full-page float or int64 temporary
would add 4 to 8 bytes a pixel and break the budget.
"""

import tracemalloc
from collections.abc import Callable
from functools import partial

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from scantailor.core.zones import FillZoneProperties, Zone, ZoneSpline
from scantailor.dewarping.page_dewarper import dewarper_from_polylines
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.output.dewarping_options import (
    DewarpingMode,
    DewarpingOptions,
)
from scantailor.filters.output.generator import generate_output
from scantailor.filters.output.mixed import compose_mixed, compose_mixed_colored
from scantailor.filters.output.params import Params
from scantailor.imageproc import filters, row_bands
from scantailor.imageproc.area_scale import scale_to_gray
from scantailor.imageproc.binary_threshold import to_gray
from scantailor.imageproc.despeckle import despeckle
from scantailor.imageproc.filters import (
    bgr_to_gray,
    replace_brightness,
    savgol_filter_2d,
    wiener_color_filter,
    wiener_filter,
)
from scantailor.imageproc.pictures import detect_pictures
from scantailor.imageproc.polynomial_surface import PolynomialSurface
from scantailor.imageproc.posterizer import posterize

_SLACK = 64 << 10
_BAND_BYTES = 1 << 20
# One band of temporaries; the bytes-per-row estimates the kernels give the
# band helper are within a factor of four of what they allocate.
_BAND_ALLOWANCE = 8 * _BAND_BYTES
_HEIGHT, _WIDTH = 2400, 1800


def _peak_bytes(kernel: Callable[[], object]) -> int:
    """Traced peak of one call, above what was allocated before it."""
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        kernel()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak - before


@pytest.fixture
def small_bands(monkeypatch: pytest.MonkeyPatch, one_opencv_thread: None) -> None:
    """Bands of about a megabyte, so a band is small against the page."""
    monkeypatch.setattr(row_bands, "_BAND_BYTES", _BAND_BYTES)
    monkeypatch.setattr(filters, "_WIENER_BAND_BYTES", _BAND_BYTES)
    monkeypatch.setattr(row_bands, "_MIN_HALOS_PER_BAND", 1)


def _colour_page() -> NDArray[np.uint8]:
    return np.random.default_rng(0).integers(0, 256, (_HEIGHT, _WIDTH, 3), np.uint8)


def _gray_page() -> NDArray[np.uint8]:
    return cv2.GaussianBlur(bgr_to_gray(_colour_page()), (7, 7), 0)


def _text_page(height: int, width: int) -> NDArray[np.uint8]:
    rng = np.random.default_rng(1)
    page = np.full((height, width), 255, dtype=np.uint8)
    for top in range(30, height - 10, 40):
        cv2.putText(
            page, "jiggly words.", (5, top), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2
        )
    specks = height * width // 2000
    page[rng.integers(0, height, specks), rng.integers(0, width, specks)] = 0
    return page


def _bgr_to_gray() -> Callable[[], object]:
    page = _colour_page()
    return lambda: bgr_to_gray(page)


def _to_gray() -> Callable[[], object]:
    page = _colour_page()
    return lambda: to_gray(page)


def _brightness() -> Callable[[], object]:
    page = _colour_page()
    brightness = bgr_to_gray(page)
    return lambda: replace_brightness(page, brightness)


def _compose_mixed() -> Callable[[], object]:
    page = _colour_page()
    gray = _gray_page()
    text_region = gray > 30
    ink = gray < 60
    return lambda: compose_mixed(page, text_region, ink)


def _compose_mixed_colored() -> Callable[[], object]:
    page = _colour_page()
    colored_text = 255 - page
    text_region = _gray_page() > 30
    return lambda: compose_mixed_colored(page, text_region, colored_text)


def _white_on_black_colour_output() -> Callable[[], object]:
    page = _colour_page()
    params = Params(color_mode=ColorMode.COLOR_GRAYSCALE, black_on_white=False)
    margin = 100
    content = [
        (margin, margin),
        (_WIDTH - margin, margin),
        (_WIDTH - margin, _HEIGHT - margin),
        (margin, _HEIGHT - margin),
    ]
    return lambda: generate_output(page, params, content_polygon=content)


def _mixed_output() -> Callable[[], object]:
    page = cv2.cvtColor(_text_page(_HEIGHT, _WIDTH), cv2.COLOR_GRAY2BGR)
    params = Params(color_mode=ColorMode.MIXED)
    return lambda: generate_output(page, params)


def _ten_fill_zones(*, dewarped: bool) -> Callable[[], object]:
    page = _text_page(_HEIGHT, _WIDTH)
    corners = np.array(
        [(9, 9), (_WIDTH - 9, 9), (_WIDTH - 9, _HEIGHT - 9), (9, _HEIGHT - 9)]
    )
    zone = Zone(spline=ZoneSpline(corners), properties=FillZoneProperties())
    params = Params(color_mode=ColorMode.BLACK_AND_WHITE)
    dewarper = None
    if dewarped:
        params = params.with_dewarping(DewarpingOptions(mode=DewarpingMode.MANUAL))
        dewarper = dewarper_from_polylines(corners[:2], corners[:1:-1], 2.0)
        assert dewarper is not None
    return lambda: generate_output(page, params, dewarper, fill_zones=[zone] * 10)


def _detect_pictures() -> Callable[[], object]:
    gray = _gray_page()
    return lambda: detect_pictures(gray)


def _enlarge() -> Callable[[], object]:
    gray = _gray_page()
    return lambda: scale_to_gray(gray, (_WIDTH * 3 // 2, _HEIGHT * 3 // 2))


def _posterize() -> Callable[[], object]:
    photograph = cv2.GaussianBlur(_colour_page(), (7, 7), 0)
    return lambda: posterize(photograph, 4, normalize=True)


def _savgol() -> Callable[[], object]:
    gray = _gray_page()
    return lambda: savgol_filter_2d(gray, 11, 4, 4)


def _wiener_colour() -> Callable[[], object]:
    page = _colour_page()
    return lambda: wiener_color_filter(page, 5, 0.3)


def _wiener() -> Callable[[], object]:
    gray = _gray_page()
    return lambda: wiener_filter(gray, 5, 30.0)


# Bytes per pixel each kernel's contract needs: the uint8 output, plus for
# compose_mixed and compose_mixed_colored the BGR copy and its masks, and for
# detect_pictures the gray maps that one step and its reconstruction hold at
# once. generate_output inverts a white-on-black colour page into the copy
# it returns, beside the three masks its margin colour is read through.
# fill_zones takes what despeckling does, and dewarped_fill_zones the warp's
# maps with the gray pages and one zone's masks.
# mixed_output holds the binary page and the text region beside despeckling's six.
# posterize returns BGR, and a fourth byte covers the table of a
# photograph's colours, which grows with their number.
# scale_to_gray enlarges the page by half: its output is 2.25 bytes per pixel of
# the page, and the rest, with the band allowance, holds its one 16 MiB band.
KERNELS: dict[str, tuple[int, Callable[[], Callable[[], object]]]] = {
    "bgr_to_gray": (1, _bgr_to_gray),
    "to_gray": (1, _to_gray),
    "replace_brightness": (3, _brightness),
    "compose_mixed": (9, _compose_mixed),
    "compose_mixed_colored": (8, _compose_mixed_colored),
    "detect_pictures": (9, _detect_pictures),
    "dewarped_fill_zones": (15, partial(_ten_fill_zones, dewarped=True)),
    "fill_zones": (6, partial(_ten_fill_zones, dewarped=False)),
    "generate_output": (5, _white_on_black_colour_output),
    "mixed_output": (8, _mixed_output),
    "posterize": (4, _posterize),
    "savgol_filter_2d": (1, _savgol),
    "scale_to_gray": (5, _enlarge),
    "wiener_color_filter": (3, _wiener_colour),
    "wiener_filter": (1, _wiener),
}


@pytest.mark.parametrize("name", list(KERNELS))
def test_kernel_peak_is_within_its_bytes_per_pixel(
    small_bands: None, name: str
) -> None:
    bytes_per_pixel, setup = KERNELS[name]
    kernel = setup()

    peak = _peak_bytes(kernel)

    assert peak <= bytes_per_pixel * _HEIGHT * _WIDTH + _BAND_ALLOWANCE + _SLACK


@pytest.mark.parametrize(("dpi", "level"), [(150, 1.0), (300, 3.0)])
def test_despeckle_keeps_six_bytes_a_pixel_plus_one_band(
    small_bands: None, dpi: int, level: float
) -> None:
    # The int32 labels, the output and the mask of removed ink.
    height, width = 4800, 900
    page = _text_page(height, width)

    peak = _peak_bytes(lambda: despeckle(page, dpi, level))

    assert peak <= 6 * height * width + _BAND_ALLOWANCE + _SLACK


def test_surface_fit_keeps_eight_bytes_a_pixel_beside_its_axis_products() -> None:
    # The float64 weights are the only image-sized array. The products of basis
    # pairs per row and per column, and their contraction with the weights,
    # grow with height and width; twice their size covers matmul's copies.
    height, width, hor_degree, vert_degree = 225, 300, 8, 5
    page = _text_page(height, width)
    mask = page > 128
    axis_products = 8 * (
        height * (vert_degree + 1) ** 2 + width * (hor_degree + 1) ** 2
    )

    peak = _peak_bytes(
        lambda: PolynomialSurface.fit(page, hor_degree, vert_degree, mask)
    )

    assert peak <= 8 * height * width + 2 * axis_products + _SLACK
