"""The batch runs the stages its stage list names, in that order."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from scantailor.core import pipeline, stages
from scantailor.core.batch import BatchResult, largest_page_bytes, run_batch
from scantailor.core.image_io import write_image
from scantailor.core.models import (
    Dpi,
    ImageId,
    Margins,
    OrthogonalRotation,
    PageId,
    SubPage,
)
from scantailor.core.pipeline import PipelineOptions, process_batch, process_page
from scantailor.core.project import PageOutputRecord
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.core.worker_pool import spawn_pool
from scantailor.filters.page_layout.alignment import Alignment
from scantailor.filters.page_layout.params import ContentSize
from tests.core.dark_pages import printed_page
from tests.core.inline_pool import InlinePool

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
SCANS = (printed_page(angle=2.0), printed_page(900, 1200, angle=-1.5, seed=3))


def _without(*dropped: stages.Stage) -> tuple[stages.Stage, ...]:
    return tuple(stage for stage in pipeline.DEFAULT_STAGES if stage not in dropped)


@pytest.fixture
def pages(tmp_path: Path) -> list[PageId]:
    """Two pages of different sizes, scanned at 300 dpi."""
    folder = tmp_path / "in"
    folder.mkdir()
    found = []
    for number, scan in enumerate(SCANS):
        path = folder / f"{number}.tif"
        write_image(path, scan, Dpi.uniform(300))
        found.append(PageId(image_id=ImageId(file_path=path)))
    return found


def _batch(
    pages: list[PageId],
    out: Path,
    order: tuple[stages.Stage, ...],
    records: dict[PageId, PageOutputRecord] | None = None,
    **options: object,
) -> BatchResult:
    """Run a batch in this process with fresh settings.

    Args:
        pages (list[PageId]): The pages.
        out (Path): The output folder.
        order (tuple[stages.Stage, ...]): The stage list.
        records (dict[PageId, PageOutputRecord] | None): An earlier batch's.
        **options (object): Other arguments of ``run_batch``.
    """
    settings: dict = {"executor": InlinePool(), "keep_scans": False} | options
    return run_batch(
        StageSequence(),
        pages,
        out,
        max_workers=1,
        output_records=records,
        stage_list=order,
        **settings,
    )


def _written(result: BatchResult, page: PageId) -> NDArray[np.uint8]:
    with Image.open(result.written[page]) as image:
        return np.asarray(image.convert("L"))


def test_a_refused_list_stops_the_batch_before_any_page(pages, tmp_path):
    out_of_order = (
        pipeline.fix_orientation,
        pipeline.deskew,
        pipeline.split_pages,
        pipeline.output,
    )

    with pytest.raises(ValueError, match="Move Deskew below Split Pages"):
        _batch(pages, tmp_path / "out", out_of_order)

    assert not (tmp_path / "out").exists()


def test_the_turned_scans_of_the_batch_keep_fix_orientation_in_the_list(
    pages, tmp_path
):
    sequence = StageSequence()
    for page in pages:
        sequence.fix_orientation_filter.set_rotation(
            page.image_id, OrthogonalRotation(degrees=90)
        )

    with pytest.raises(ValueError, match="2 scans are turned or trimmed"):
        run_batch(
            sequence,
            pages,
            tmp_path / "out",
            stage_list=_without(pipeline.fix_orientation),
        )


@pytest.mark.parametrize(
    "order",
    [
        CONTENT_FIRST,
        MARGINS_FIRST,
        _without(pipeline.deskew),
        _without(pipeline.fix_orientation),
    ],
    ids=["content first", "margins first", "no deskew", "no orientation"],
)
def test_a_batch_gives_the_pages_the_pipeline_gives_with_the_shared_size_settled(
    pages, tmp_path, order
):
    result = _batch(pages, tmp_path / "out", order)

    expected = process_batch(
        list(zip(SCANS, pages, strict=True)),
        StageSequence(),
        PipelineOptions(dpi=300.0, stages=order),
    )
    assert not result.failed
    for page, one in zip(pages, expected, strict=True):
        np.testing.assert_array_equal(_written(result, page), one.image)


def test_worker_processes_run_the_list_they_are_handed(pages, tmp_path):
    inline = _batch(pages[:1], tmp_path / "inline", CONTENT_FIRST)

    with spawn_pool(1) as pool:
        spawned = _batch(pages[:1], tmp_path / "spawned", CONTENT_FIRST, executor=pool)

    np.testing.assert_array_equal(
        _written(spawned, pages[0]), _written(inline, pages[0])
    )


def test_no_output_is_reused_across_a_change_of_the_list_or_back(pages, tmp_path):
    out, page = tmp_path / "out", pages[:1]
    first = _batch(page, out, pipeline.DEFAULT_STAGES)
    usual = _written(first, page[0])

    moved = _batch(page, out, CONTENT_FIRST, first.output_records)
    looser = _written(moved, page[0])
    back = _batch(page, out, pipeline.DEFAULT_STAGES, moved.output_records)
    again = _batch(page, out, pipeline.DEFAULT_STAGES, back.output_records)

    assert (moved.reused, back.reused, again.reused) == ([], [], page)
    assert looser.shape != usual.shape
    np.testing.assert_array_equal(_written(back, page[0]), usual)


def test_without_split_pages_no_scan_is_split(pages, tmp_path):
    class Unasked:
        def is_settled(self, image_id):
            raise AssertionError("the batch asked about a split")

        pages_after_split = is_settled

    result = _batch(
        pages[:1],
        tmp_path / "out",
        _without(pipeline.split_pages),
        page_lister=Unasked(),
    )

    assert list(result.written) == pages[:1]


def test_a_list_without_output_writes_no_file(pages, tmp_path):
    result = _batch(pages[:1], tmp_path / "out", _without(pipeline.output))

    assert result.detected == pages[:1]
    assert result.written == {}
    assert not list((tmp_path / "out").glob("*"))


@pytest.mark.parametrize(
    ("margin_mm", "other_page_mm"),
    [(-20.0, 0.0), (0.0, 400.0)],
    ids=["margins", "shared sheet"],
)
def test_a_page_is_priced_without_its_stored_layout_when_margins_is_dropped(
    pages, margin_mm, other_page_mm
):
    page, other = pages
    plain, stored = StageSequence(), StageSequence()
    plain.page_layout_filter.set_margins(page, Margins())
    plain.page_layout_filter.set_alignment(page, Alignment.independent())
    layout = stored.page_layout_filter
    layout.set_margins(page, Margins.uniform(margin_mm))
    layout.set_params(
        other,
        layout.get_params(other).model_copy(
            update={
                "content_size_mm": ContentSize(
                    width_mm=other_page_mm, height_mm=other_page_mm
                )
            }
        ),
    )

    price = largest_page_bytes(stored, [page], stage_list=_without(pipeline.margins))

    assert price == largest_page_bytes(plain, [page])


def test_a_page_is_priced_as_its_whole_scan_when_split_pages_is_dropped(tmp_path):
    path = tmp_path / "spread.tif"
    spread = np.hstack([printed_page(800, 1100), printed_page(800, 1100, seed=1)])
    write_image(path, spread, Dpi.uniform(300))
    left = PageId(image_id=ImageId(file_path=path), sub_page=SubPage.LEFT_PAGE)
    sequence = StageSequence()
    process_page(
        spread,
        left,
        sequence,
        PipelineOptions(
            dpi=300.0, end_stage=FilterStage.PAGE_SPLIT, render_image=False
        ),
    )

    as_a_half = largest_page_bytes(sequence, [left])
    whole = largest_page_bytes(
        sequence, [left], stage_list=_without(pipeline.split_pages)
    )

    assert whole > 1.5 * as_a_half


def test_the_sheet_a_detected_angle_enlarges_is_priced_before_the_render(
    tmp_path, monkeypatch
):
    path = tmp_path / "tilted.tif"
    write_image(path, printed_page(600, 800, angle=6.0), Dpi.uniform(300))
    page = PageId(image_id=ImageId(file_path=path))
    sequence, order = StageSequence(), _without(pipeline.select_content)
    prices = []
    monkeypatch.setattr(
        "scantailor.core.batch.memory_worker_limit",
        lambda workers, page_bytes: prices.append(page_bytes) or 1,
    )

    run_batch(
        sequence,
        [page],
        tmp_path / "out",
        max_workers=1,
        executor=InlinePool(),
        keep_scans=False,
        stage_list=order,
    )

    assert prices[-1] == largest_page_bytes(sequence, [page], stage_list=order)
    assert prices[-1] > prices[0]
