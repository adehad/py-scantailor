"""The pipeline runs the stages ``PipelineOptions.stages`` lists, in that order."""

import pickle
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from scantailor.core import pipeline, stages
from scantailor.core.models import ImageId, OrthogonalRotation, PageId
from scantailor.core.page_geometry import build_transformation
from scantailor.core.pipeline import (
    PipelineOptions,
    PipelineResult,
    detect_geometry,
    process_batch,
    process_page,
    render_from_reduced_source,
)
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.core.transformation import ImageTransformation
from scantailor.filters.page_split.layout_type import LayoutType
from scantailor.filters.select_content.content_box import ContentBox, PageBox
from tests.core.dark_pages import printed_page

PAGE = PageId(image_id=ImageId(file_path=Path("stage_list.png")))
SCAN = printed_page(angle=2.0)
SCAN.flags.writeable = False
CONTENT_FIRST = (
    pipeline.fix_orientation,
    pipeline.split_pages,
    pipeline.select_content,
    pipeline.deskew,
    pipeline.margins,
    pipeline.output,
)
MARGINS_FIRST = (
    pipeline.fix_orientation,
    pipeline.split_pages,
    pipeline.select_content,
    pipeline.margins,
    pipeline.deskew,
    pipeline.output,
)


def _without(*dropped: stages.Stage) -> tuple[stages.Stage, ...]:
    return tuple(stage for stage in pipeline.DEFAULT_STAGES if stage not in dropped)


def _run(
    order: tuple[stages.Stage, ...],
    sequence: StageSequence | None = None,
    scan: NDArray[np.uint8] = SCAN,
    **options: object,
) -> PipelineResult:
    """Run one page through a stage list at 300 dpi.

    Args:
        order (tuple[stages.Stage, ...]): The stage list.
        sequence (StageSequence | None): Stored parameters; None for none.
        scan (NDArray[np.uint8]): The page's pixels.
        **options (object): Other fields of ``PipelineOptions``.
    """
    settings = PipelineOptions(dpi=300.0, stages=order, **options)  # type: ignore[arg-type]
    return process_page(scan, PAGE, sequence or StageSequence(), settings)


def _ink(result: PipelineResult) -> int:
    return int((result.image < 128).sum())


def test_a_list_the_check_refuses_does_not_run():
    out_of_order = (
        pipeline.fix_orientation,
        pipeline.deskew,
        pipeline.split_pages,
        pipeline.output,
    )

    with pytest.raises(ValueError, match="Move Deskew below Split Pages"):
        _run(out_of_order)


def test_a_turned_page_does_not_run_without_fix_orientation():
    sequence = StageSequence()
    sequence.fix_orientation_filter.set_rotation(
        PAGE.image_id, OrthogonalRotation(degrees=90)
    )

    with pytest.raises(ValueError, match="1 scan is turned or trimmed"):
        _run(_without(pipeline.fix_orientation), sequence)


@pytest.mark.parametrize(
    "order",
    [CONTENT_FIRST, MARGINS_FIRST, _without(pipeline.margins)],
    ids=["content first", "margins first", "no margins"],
)
def test_a_page_is_resampled_once_whatever_the_order(monkeypatch, order):
    whole_page_renders = []
    render = pipeline.render_transformed

    def counted(
        image: NDArray[np.uint8],
        xform: ImageTransformation,
        size: tuple[int, int] | None = None,
        **kwargs: object,
    ) -> NDArray[np.uint8]:
        if size is None:
            whole_page_renders.append(image.shape)
        return render(image, xform, size, **kwargs)

    monkeypatch.setattr(pipeline, "render_transformed", counted)

    _run(order)

    assert len(whole_page_renders) == 1


def test_content_found_before_deskew_keeps_the_text_on_a_larger_page():
    usual, content_first = _run(pipeline.DEFAULT_STAGES), _run(CONTENT_FIRST)

    assert content_first.transformation.post_rotation == pytest.approx(
        usual.transformation.post_rotation, abs=0.1
    )
    assert content_first.image.size > usual.image.size
    assert _ink(content_first) == pytest.approx(_ink(usual), rel=0.02)


def test_margins_above_deskew_gives_the_page_it_gives_below():
    np.testing.assert_array_equal(_run(MARGINS_FIRST).image, _run(CONTENT_FIRST).image)


def test_a_batch_detects_the_skew_of_a_page_whose_deskew_is_below_margins():
    options = PipelineOptions(dpi=300.0, stages=MARGINS_FIRST)

    (batched,) = process_batch([(SCAN, PAGE)], StageSequence(), options)

    np.testing.assert_array_equal(batched.image, _run(MARGINS_FIRST).image)


def test_an_unturned_page_comes_out_the_same_without_fix_orientation():
    result = _run(_without(pipeline.fix_orientation))

    assert FilterStage.FIX_ORIENTATION not in result.stages_completed
    np.testing.assert_array_equal(result.image, _run(pipeline.DEFAULT_STAGES).image)


def test_a_dropped_deskew_leaves_its_stored_angle_unapplied():
    sequence = StageSequence()
    sequence.deskew_filter.set_manual_angle(PAGE, 2.0)

    result = _run(
        _without(pipeline.deskew), sequence, end_stage=FilterStage.SELECT_CONTENT
    )

    assert result.transformation.post_rotation == 0.0
    assert FilterStage.DESKEW not in result.stages_completed


def test_without_select_content_the_whole_page_is_the_content():
    sequence = StageSequence()
    sequence.select_content_filter.set_manual_content(
        PAGE, ContentBox(x=300, y=400, width=200, height=200)
    )

    result = _run(
        _without(pipeline.select_content),
        sequence,
        end_stage=FilterStage.PAGE_LAYOUT,
        render_image=False,
    )

    width, height = result.metadata["PAGE_LAYOUT"]["page_size_px"]
    assert width >= SCAN.shape[1]
    assert height >= SCAN.shape[0]


def test_without_margins_output_keeps_the_page_and_whitens_outside_the_content():
    scan = np.full((600, 400), 235, dtype=np.uint8)
    scan[100:200, 100:300] = 20
    scan[400:500, 100:300] = 20
    sequence = StageSequence()
    sequence.page_split_filter.set_layout_type(PAGE, LayoutType.SINGLE_PAGE_UNCUT)
    sequence.deskew_filter.set_manual_angle(PAGE, 0.0)
    sequence.select_content_filter.set_manual_content(
        PAGE, ContentBox(x=50, y=50, width=300, height=200)
    )

    result = _run(_without(pipeline.margins), sequence, scan)

    scale = result.dpi.horizontal / 300
    assert result.image.shape == (round(600 * scale), round(400 * scale))
    inside = result.image[round(150 * scale), round(200 * scale)]
    outside = result.image[round(450 * scale), round(200 * scale)]
    assert (inside, outside) == (0, 255)


def test_without_output_the_run_ends_with_the_laid_out_page():
    result = _run(_without(pipeline.output))

    assert result.stages_completed == list(FilterStage)[:-1]
    assert result.dpi is None
    rect = result.transformation.resulting_rect
    assert result.image.shape[:2] == (round(rect.height), round(rect.width))


def test_a_view_from_a_reduced_source_leaves_out_a_dropped_stage():
    sequence = StageSequence()
    sequence.page_split_filter.set_layout_type(PAGE, LayoutType.SINGLE_PAGE_UNCUT)
    sequence.deskew_filter.set_manual_angle(PAGE, 5.0)
    height, width = SCAN.shape
    options = PipelineOptions(
        dpi=300.0,
        stages=_without(pipeline.deskew),
        end_stage=FilterStage.SELECT_CONTENT,
    )

    rendered = render_from_reduced_source(
        SCAN[::2, ::2], (width, height), PAGE, sequence, options, fit=(100, 100)
    )

    assert rendered is not None
    assert rendered[1] == (width, height)


def test_a_view_from_a_reduced_source_is_turned_when_the_run_only_detects():
    sequence = StageSequence()
    sequence.fix_orientation_filter.set_rotation(
        PAGE.image_id, OrthogonalRotation(degrees=90)
    )
    height, width = SCAN.shape
    options = PipelineOptions(
        dpi=300.0, end_stage=FilterStage.FIX_ORIENTATION, detect_only=True
    )

    rendered = render_from_reduced_source(
        SCAN[::2, ::2], (width, height), PAGE, sequence, options, fit=(100, 100)
    )

    assert rendered is not None
    assert rendered[1] == (height, width)


def test_in_the_default_order_a_stored_box_is_read_as_stored_after_the_view_moved():
    box = ContentBox(x=300, y=400, width=400, height=500)
    margins_only = {
        "start_stage": FilterStage.PAGE_LAYOUT,
        "end_stage": FilterStage.PAGE_LAYOUT,
        "render_image": False,
    }
    sizes = []
    for settled_at in (0.0, 4.0):
        sequence = StageSequence()
        sequence.select_content_filter.set_manual_content(PAGE, box)
        sequence.deskew_filter.set_manual_angle(PAGE, settled_at)
        _run(pipeline.DEFAULT_STAGES, sequence, end_stage=FilterStage.SELECT_CONTENT)
        sequence.deskew_filter.set_manual_angle(PAGE, 4.0)
        result = _run(pipeline.DEFAULT_STAGES, sequence, **margins_only)
        sizes.append(result.metadata["PAGE_LAYOUT"]["page_size_px"])

    assert sizes[0] == sizes[1]


def test_a_drawn_box_keeps_its_size_when_select_content_moves_above_deskew():
    sequence = StageSequence()
    sequence.deskew_filter.set_manual_angle(PAGE, 5.0)
    sequence.select_content_filter.set_manual_content(
        PAGE, ContentBox(x=150, y=200, width=700, height=900)
    )
    to_margins = {"end_stage": FilterStage.PAGE_LAYOUT, "render_image": False}
    _run(pipeline.DEFAULT_STAGES, sequence, **to_margins)

    _run(CONTENT_FIRST, sequence, **to_margins)

    content = sequence.page_layout_filter.settings.get_params(PAGE).content_rect
    assert (content.width, content.height) == pytest.approx((700, 900), abs=0.01)


def test_a_run_to_margins_lays_the_sheet_out_after_a_deskew_listed_below_it():
    to_margins = {"end_stage": FilterStage.PAGE_LAYOUT, "render_image": False}

    above = _run(MARGINS_FIRST, **to_margins)

    below = _run(CONTENT_FIRST, **to_margins)
    assert above.stages_completed == below.stages_completed
    assert above.metadata["PAGE_LAYOUT"] == below.metadata["PAGE_LAYOUT"]


@pytest.mark.parametrize(
    "order",
    [
        CONTENT_FIRST,
        MARGINS_FIRST,
        _without(pipeline.split_pages),
        _without(pipeline.deskew),
        _without(pipeline.select_content),
        _without(pipeline.margins),
    ],
    ids=lambda order: "+".join(stage.id for stage in order),
)
def test_the_stored_numbers_give_the_view_each_stage_left(order):
    sequence = StageSequence()
    _run(pipeline.DEFAULT_STAGES, sequence)
    _run(order, sequence)
    size = (SCAN.shape[1], SCAN.shape[0])
    running = pipeline.run_order(order)

    for stage in running[:-1]:
        left = _run(order, sequence, end_stage=stage).transformation
        built = build_transformation(sequence, PAGE, size, 300.0, stage, running)

        assert left is not None
        np.testing.assert_allclose(built.transform, left.transform, atol=1e-9)
        np.testing.assert_allclose(
            built.resulting_rect.to_polygon(), left.resulting_rect.to_polygon()
        )


def test_a_stage_the_pipeline_cannot_run_is_named():
    @stages.stage(id="ocr", name="OCR", scope=stages.Scope.PAGE)
    def ocr(page: stages.OutputPage) -> None:
        pass

    with pytest.raises(ValueError, match="cannot run OCR"):
        _run((*pipeline.DEFAULT_STAGES, ocr))


def test_a_left_out_start_stage_reports_from_the_next_listed_stage():
    result = _run(
        _without(pipeline.deskew),
        start_stage=FilterStage.DESKEW,
        end_stage=FilterStage.PAGE_LAYOUT,
        render_image=False,
    )

    assert result.stages_completed == [
        FilterStage.SELECT_CONTENT,
        FilterStage.PAGE_LAYOUT,
    ]


def test_a_start_stage_below_the_end_stage_detects_and_reports_nothing():
    sequence = StageSequence()

    result = _run(
        CONTENT_FIRST,
        sequence,
        start_stage=FilterStage.DESKEW,
        end_stage=FilterStage.SELECT_CONTENT,
        render_image=False,
    )

    assert result.stages_completed == []
    assert not sequence.select_content_filter.is_params_set(PAGE)


def test_with_nothing_above_output_the_geometry_pass_reads_no_scan():
    def unread() -> NDArray[np.uint8]:
        raise AssertionError("the scan was read")

    options = PipelineOptions(dpi=300.0, stages=(pipeline.output,))

    assert detect_geometry(unread, PAGE, StageSequence(), options, (1100, 1500)) is None


def test_a_batch_without_margins_has_no_geometry_pass(monkeypatch):
    passes = []
    monkeypatch.setattr(
        pipeline, "detect_geometry", lambda *args, **kwargs: passes.append(args)
    )
    options = PipelineOptions(
        dpi=300.0,
        stages=_without(pipeline.margins, pipeline.output),
        end_stage=FilterStage.OUTPUT,
        render_image=False,
    )

    process_batch([(SCAN, PAGE)], StageSequence(), options)

    assert passes == []


@pytest.mark.parametrize(
    ("angle", "page_box_side"),
    # Upright bounds of a square of 100 turned by the angle.
    [(0.0, 100.0), (5.0, 108.335)],
)
def test_a_drawn_content_box_stays_inside_the_page_box_above_deskew(
    angle, page_box_side
):
    sequence = StageSequence()
    sequence.deskew_filter.set_manual_angle(PAGE, angle)
    select = sequence.select_content_filter
    select.set_manual_page(PAGE, PageBox(x=100, y=100, width=100, height=100))
    select.set_manual_content(PAGE, ContentBox(x=50, y=50, width=200, height=200))

    _run(CONTENT_FIRST, sequence, end_stage=FilterStage.PAGE_LAYOUT, render_image=False)

    content = sequence.page_layout_filter.settings.get_params(PAGE).content_rect
    assert (content.width, content.height) == pytest.approx(
        (page_box_side, page_box_side), abs=0.01
    )


def test_a_batch_checks_the_list_for_every_page_before_it_stores_anything():
    turned = PageId(image_id=ImageId(file_path=Path("turned.png")))
    sequence = StageSequence()
    sequence.fix_orientation_filter.set_rotation(
        turned.image_id, OrthogonalRotation(degrees=90)
    )
    options = PipelineOptions(dpi=300.0, stages=_without(pipeline.fix_orientation))

    with pytest.raises(ValueError, match="1 scan is turned or trimmed"):
        process_batch([(SCAN, PAGE), (SCAN, turned)], sequence, options)

    assert not sequence.select_content_filter.is_params_set(PAGE)


def test_a_list_whose_run_would_do_nothing_is_still_checked():
    refused = PipelineOptions(dpi=300.0, stages=(pipeline.output, pipeline.deskew))
    output_only = PipelineOptions(dpi=300.0, stages=(pipeline.output,))
    sequence = StageSequence()

    with pytest.raises(ValueError, match="Move Output below Deskew"):
        process_batch([], sequence, refused)
    with pytest.raises(ValueError, match="Move Output below Deskew"):
        detect_geometry(SCAN, PAGE, sequence, refused)

    sequence.fix_orientation_filter.set_rotation(
        PAGE.image_id, OrthogonalRotation(degrees=90)
    )
    with pytest.raises(ValueError, match="1 scan is turned or trimmed"):
        detect_geometry(SCAN, PAGE, sequence, output_only)


def test_a_built_in_id_with_another_declaration_does_not_run():
    @stages.stage(id=pipeline.deskew.id, name="Deskew", scope=stages.Scope.PAGE)
    def reads_nothing() -> stages.Skew:
        return stages.Skew(rotation_deg=0.0, oblique_deg=0.0)

    changed = tuple(
        reads_nothing if stage == pipeline.deskew else stage
        for stage in pipeline.DEFAULT_STAGES
    )

    with pytest.raises(ValueError, match="cannot run Deskew"):
        _run(changed)


def test_a_built_in_stage_reaches_a_worker_process_as_itself():
    for_a_worker = pickle.dumps(pipeline.DEFAULT_STAGES)

    assert pickle.loads(for_a_worker) == pipeline.DEFAULT_STAGES
