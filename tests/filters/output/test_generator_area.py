"""Black and white output that works on the content and a margin, not the sheet."""

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from scantailor.core.estimate_background import working_size
from scantailor.core.models import Dpi
from scantailor.core.sheet_area import SheetCut
from scantailor.core.zones import FillZoneProperties, Zone, ZoneSpline
from scantailor.filters.output.binarization import (
    BinarizationMethod,
    BinarizationOptions,
    ColorSegmenterOptions,
)
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.output.color_options import ColorCommonOptions, FillingColor
from scantailor.filters.output.dewarping_options import DewarpingMode, DewarpingOptions
from scantailor.filters.output.generator import black_and_white_area, generate_output
from scantailor.filters.output.params import Params

SHEET = (700, 640)
# Half a pixel and odd offsets, which rounding on the wrong grid would move.
CONTENT = [(190.5, 200.5), (450.5, 200.5), (450.5, 480.5), (190.5, 480.5)]
_LOCAL = BinarizationOptions(
    method=BinarizationMethod.SAUVOLA, window_size=140, normalize_illumination=False
)


def _sheet() -> NDArray[np.uint8]:
    """Text that runs over the content's edges, noise, specks and a dark border."""
    sheet = np.full(SHEET, 225, dtype=np.uint8)
    for top in range(60, SHEET[0], 34):
        cv2.putText(
            sheet, "Handgloves " * 4, (30, top), cv2.FONT_HERSHEY_SIMPLEX, 1, 60, 3
        )
    noise = np.random.default_rng(2).integers(-25, 26, SHEET)
    sheet = np.clip(sheet + noise, 0, 255).astype(np.uint8)
    sheet[210:480:30, 200:440:40] = 0
    sheet[:, :50] = 20
    return sheet


def _cut(
    sheet: NDArray[np.uint8], params: Params
) -> tuple[NDArray[np.uint8], SheetCut]:
    """Return the pixels of the sheet's area for ``params``, and where they lie."""
    area = black_and_white_area(params, CONTENT, SHEET)
    assert area is not None
    small = cv2.resize(sheet, working_size(SHEET), interpolation=cv2.INTER_AREA)
    pixels = sheet[area.rows, area.columns]
    return pixels, SheetCut(area, np.asarray(small, dtype=np.uint8))


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(Params(binarization=_LOCAL), id="local-threshold"),
        pytest.param(
            Params(
                binarization=_LOCAL,
                color_common=ColorCommonOptions(
                    wiener_coef=0.2, wiener_window_size=161
                ),
            ),
            id="wiener-filter-before-it",
        ),
        pytest.param(
            Params(
                binarization=_LOCAL,
                color_common=ColorCommonOptions(filling_color=FillingColor.BLACK),
            ),
            id="black-margins",
        ),
    ],
)
def test_a_threshold_free_of_page_wide_levels_gives_the_ink_of_the_whole_sheet(params):
    sheet = _sheet()
    zone = Zone(
        spline=ZoneSpline(points=np.array([(5, 5), (90, 5), (90, 230), (5, 230)])),
        properties=FillZoneProperties(color=(0, 0, 0)),
    )
    places = {
        "content_polygon": CONTENT,
        "page_outline": [(120, 0), (640, 0), (400, 700), (120, 700)],
        "source_outline": [(0, 0), (640, 0), (640, 700), (210, 700)],
        "fill_zones": [zone],
    }

    pixels, cut = _cut(sheet, params)
    from_area = generate_output(pixels, params, cut=cut, **places)

    from_sheet = generate_output(sheet, params, **places)
    assert np.ptp(from_sheet.image[210:470, 220:400]) == 255
    np.testing.assert_array_equal(from_area.image, from_sheet.image)


@pytest.mark.parametrize(
    "method", [BinarizationMethod.OTSU, BinarizationMethod.EDGEDIV]
)
@pytest.mark.parametrize("bed", [10, 255], ids=["dark-bed", "white-bed"])
def test_a_bed_beside_the_content_counts_as_paper_on_the_area_and_the_sheet(
    method, bed
):
    """The bed starts 20 pixels from the content, inside the area's margin."""
    params = Params(
        binarization=BinarizationOptions(
            method=method,
            # Too small to reach the bed from the content.
            window_size=21,
            normalize_illumination=False,
            savitzky_golay_smoothing=False,
        ),
    )
    sheet = np.full(SHEET, 232, dtype=np.uint8)
    # A step wedge, so that every level gives another edge to the ink.
    sheet[250:430, 210:430] = np.linspace(20, 231, 220).astype(np.uint8)
    beside_bed = sheet.copy()
    beside_bed[:180] = bed
    beside_bed[:, 470:] = bed

    clean = generate_output(sheet, params, content_polygon=CONTENT).image
    pixels, cut = _cut(beside_bed, params)
    from_area = generate_output(pixels, params, content_polygon=CONTENT, cut=cut)
    from_sheet = generate_output(beside_bed, params, content_polygon=CONTENT)

    np.testing.assert_array_equal(from_sheet.image, clean)
    np.testing.assert_array_equal(from_area.image, clean)


def test_light_text_on_dark_gives_the_ink_of_its_negative():
    dark_on_light, light_on_dark = Params(), Params(black_on_white=False)
    sheet = _sheet()

    pixels, cut = _cut(sheet, dark_on_light)
    positive = generate_output(pixels, dark_on_light, content_polygon=CONTENT, cut=cut)
    pixels, cut = _cut(255 - sheet, light_on_dark)
    negative = generate_output(pixels, light_on_dark, content_polygon=CONTENT, cut=cut)

    np.testing.assert_array_equal(negative.image, 255 - positive.image)


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(Params(color_mode=ColorMode.COLOR_GRAYSCALE), id="colour"),
        pytest.param(Params(color_mode=ColorMode.MIXED), id="mixed"),
        pytest.param(
            Params(
                binarization=BinarizationOptions(
                    color_segmenter=ColorSegmenterOptions(enabled=True)
                )
            ),
            id="coloured-ink",
        ),
        pytest.param(
            Params(dewarping=DewarpingOptions(mode=DewarpingMode.MANUAL)), id="dewarped"
        ),
        pytest.param(
            Params(color_common=ColorCommonOptions(fill_margins=False)),
            id="margins-kept",
        ),
    ],
)
def test_output_that_reads_past_the_content_works_on_the_whole_sheet(params):
    params = params.model_copy(update={"output_dpi": Dpi.uniform(300)})

    assert black_and_white_area(params, CONTENT, SHEET) is None


def test_content_that_lies_off_the_sheet_leaves_the_whole_sheet():
    off_the_sheet = np.add(CONTENT, (2 * SHEET[1], 0))

    assert black_and_white_area(Params(), off_the_sheet, SHEET) is None
