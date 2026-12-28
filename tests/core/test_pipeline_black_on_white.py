"""Detection and Output on pages of light content on a dark background."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scantailor.core import pipeline
from scantailor.core.content_mask import compute_content_mask
from scantailor.core.models import Dpi, ImageId, OrthogonalRotation, PageId, SubPage
from scantailor.core.pipeline import (
    PipelineOptions,
    PipelineResult,
    detect_geometry,
    process_page,
)
from scantailor.core.settings import BlackOnWhiteDetection
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.core.transformation import ImageTransformation
from tests.core.dark_pages import dark_page, dark_sheet_on_light_bed, printed_page

_ANGLE = 3.0
_OFF = BlackOnWhiteDetection(enabled=False)
_ON = BlackOnWhiteDetection()


def _page_id(name: str = "page.png") -> PageId:
    return PageId(image_id=ImageId(file_path=Path(name)), sub_page=SubPage.SINGLE_PAGE)


def _detect(
    image: np.ndarray, detection: BlackOnWhiteDetection, page_auto: bool = False
) -> PipelineResult:
    """Detect Deskew and Select Content on a page that Page Split leaves whole."""
    page = _page_id()
    sequence = StageSequence()
    if page_auto:
        sequence.select_content_filter.reset_page_to_auto(page)
    options = PipelineOptions(
        start_stage=FilterStage.DESKEW,
        end_stage=FilterStage.SELECT_CONTENT,
        dpi=300,
        black_on_white_detection=detection,
    )
    return process_page(image, page, sequence, options)


def _box(result: PipelineResult, name: str) -> tuple[int, int, int, int]:
    box = result.metadata["SELECT_CONTENT"][name]
    return tuple(round(box[key]) for key in ("x", "y", "width", "height"))


@pytest.fixture(scope="module")
def printed() -> PipelineResult:
    """The same page printed black on white, the result to match."""
    return _detect(printed_page(angle=_ANGLE), _ON)


class TestDetectionOnDarkSheetOnLightBed:
    """A dark sheet whose light bed defeats Select Content unless it is inverted."""

    @pytest.mark.parametrize("detection", [_OFF, _ON])
    def test_deskew_finds_the_text_angle_inverted_or_not(self, printed, detection):
        found = _detect(dark_sheet_on_light_bed(angle=_ANGLE), detection)

        assert found.metadata["DESKEW"]["confident"]
        assert found.metadata["DESKEW"]["skew_angle"] == pytest.approx(
            printed.metadata["DESKEW"]["skew_angle"], abs=0.05
        )

    def test_content_box_lands_on_the_text_once_the_page_is_inverted(self, printed):
        before = _detect(dark_sheet_on_light_bed(angle=_ANGLE), _OFF)
        after = _detect(dark_sheet_on_light_bed(angle=_ANGLE), _ON)

        width, height = _box(printed, "content_box")[2:]
        assert _box(before, "content_box")[2:] != pytest.approx((width, height), abs=6)
        assert _box(after, "content_box")[2:] == pytest.approx((width, height), abs=6)

    def test_page_box_finds_the_sheet_once_the_page_is_inverted(self):
        after = _detect(dark_sheet_on_light_bed(), _ON, page_auto=True)

        assert _box(after, "page_box") == pytest.approx((150, 150, 1100, 1500), abs=10)


def test_content_box_of_a_dark_page_matches_the_printed_one(printed):
    after = _detect(dark_page(angle=_ANGLE), _ON)

    assert _box(after, "content_box") == _box(printed, "content_box")
    assert after.metadata["DESKEW"]["skew_angle"] == pytest.approx(
        printed.metadata["DESKEW"]["skew_angle"]
    )


def test_page_finder_takes_a_dark_page_for_its_surround_without_inversion(printed):
    before = _detect(dark_page(angle=_ANGLE), _OFF, page_auto=True)

    assert _box(before, "page_box") != (0, 0, 1100, 1500)


def test_detection_switched_off_leaves_a_printed_page_as_it_was(printed):
    unchanged = _detect(printed_page(angle=_ANGLE), _OFF)

    assert unchanged.metadata == printed.metadata


def test_content_mask_of_an_inverted_dark_page_matches_the_printed_one():
    page = dark_page()
    xform = ImageTransformation.from_size(1100, 1500, Dpi.uniform(300))

    dark = compute_content_mask(page, xform, black_on_white=False)
    light = compute_content_mask(255 - page, xform)

    assert np.array_equal(dark.image, light.image)


def test_the_polarity_is_measured_again_only_when_the_page_area_changes(monkeypatch):
    measured: list[bool] = []
    measure = pipeline.is_black_on_white

    def counting(*args):
        measured.append(measure(*args))
        return measured[-1]

    monkeypatch.setattr(pipeline, "is_black_on_white", counting)
    dark, light = dark_page(400, 500), printed_page(400, 500)
    state = pipeline._PageState(np.hstack([dark, light]), 300.0)
    left = np.array([(0, 0), (400, 0), (400, 500), (0, 500)], float)
    right = left + np.array([400, 0])
    for area in (left, right):
        state.store(replace(state.stored, page_area=area))
        state.is_black_on_white()
        state.store(replace(state.stored, page_area=area.copy(), rotation_deg=1.0))
        state.is_black_on_white()

    assert measured == [False, True]


class TestOutputPolarity:
    """Output takes the measured polarity unless the user chose one."""

    @staticmethod
    def _render(
        sequence: StageSequence,
        detection: BlackOnWhiteDetection = _ON,
        detect_only: bool = False,
    ) -> PipelineResult:
        options = PipelineOptions(
            dpi=300, black_on_white_detection=detection, detect_only=detect_only
        )
        return process_page(dark_page(400, 500), _page_id(), sequence, options)

    def test_a_dark_page_is_stored_and_rendered_white_on_black(self):
        sequence = StageSequence()

        result = self._render(sequence)

        params = sequence.output_filter.get_params(_page_id())
        assert params.black_on_white is False
        assert not params.black_on_white_set_manually
        assert result.metadata["OUTPUT"]["black_on_white"] is False
        assert np.mean(result.image) < 128

    def test_a_polarity_chosen_by_hand_is_kept(self):
        sequence = StageSequence()
        output = sequence.output_filter
        output.set_params(
            _page_id(), output.get_params(_page_id()).with_manual_black_on_white(True)
        )

        self._render(sequence)

        assert output.get_params(_page_id()).black_on_white is True

    @pytest.mark.parametrize(
        "detection",
        [_OFF, BlackOnWhiteDetection(at_output=False)],
        ids=["detection off", "not at output"],
    )
    def test_output_keeps_the_stored_polarity_when_it_does_not_measure(self, detection):
        sequence = StageSequence()

        self._render(sequence, detection)

        assert sequence.output_filter.get_params(_page_id()).black_on_white is True
        assert not sequence.output_filter.is_params_set(_page_id())

    def test_detect_only_run_stores_no_polarity(self):
        sequence = StageSequence()

        self._render(sequence, detect_only=True)

        assert not sequence.output_filter.is_params_set(_page_id())


@pytest.mark.parametrize(
    "changed",
    [None, "pixels", "detection size", "outline", "orientation", "resolution"],
)
def test_output_measures_again_when_anything_the_measurement_reads_changed(
    monkeypatch, changed
):
    page, stages = _page_id(), StageSequence()
    image = dark_page(400, 500)
    options = PipelineOptions(dpi=300, source_key="scan")
    seen = image[::2, ::2] if changed == "detection size" else image
    polarity = detect_geometry(seen, page, stages, options, full_size=(400, 500))
    options = replace(options, polarity=polarity)
    if changed == "pixels":
        options.source_key = "another scan"
    elif changed == "outline":
        stages.page_split_filter.set_manual_cutters(page, 20, 380, 400, 500)
    elif changed == "orientation":
        stages.fix_orientation_filter.set_rotation(
            page.image_id, OrthogonalRotation(degrees=180)
        )
    elif changed == "resolution":
        options.dpi = 200
    calls = []
    monkeypatch.setattr(
        pipeline, "is_black_on_white", lambda *args: bool(calls.append(args))
    )
    # Stages before Output that detect would measure for themselves.
    options.start_stage = FilterStage.OUTPUT

    process_page(image, page, stages, options)

    assert len(calls) == (changed is not None)
