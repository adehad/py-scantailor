"""A page whose geometry is all stored is not decoded to detect it again."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from scantailor.core import batch
from scantailor.core.batch import BatchResult, run_batch
from scantailor.core.debug_images import DebugImages
from scantailor.core.image_io import write_image
from scantailor.core.models import Dpi, ImageId, OrthogonalRotation, PageId, SubPage
from scantailor.core.pipeline import PipelineOptions, detect_geometry
from scantailor.core.project import FileStamp
from scantailor.core.stage_params import (
    collect_stage_defaults,
    collect_stage_params,
    restore_stages,
)
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.deskew.filter import Filter as DeskewFilter
from scantailor.filters.page_split.layout_type import LayoutType


def _write_scan(path: Path, width: int = 600) -> None:
    """A 600 dpi page of dark lines on light paper."""
    pixels = np.full((800, width), 225, np.uint8)
    for top in range(160, 640, 40):
        pixels[top : top + 14, 120 : width - 120] = 40
    write_image(path, pixels, Dpi.uniform(600))


@pytest.fixture
def pages(tmp_path: Path) -> list[PageId]:
    """Both halves of one image."""
    path = tmp_path / "scan.tif"
    _write_scan(path)
    image = ImageId(file_path=path)
    return [
        PageId(image_id=image, sub_page=side)
        for side in (SubPage.LEFT_PAGE, SubPage.RIGHT_PAGE)
    ]


@pytest.fixture
def stages(pages: list[PageId]) -> StageSequence:
    sequence = StageSequence()
    sequence.output_filter.settings.set_default_dpi(Dpi.uniform(300))
    for page in pages:
        sequence.page_split_filter.set_layout_type(page, LayoutType.TWO_PAGES)
    return sequence


@pytest.fixture
def detection_decodes(monkeypatch: pytest.MonkeyPatch) -> list[ImageId]:
    """Every decode the geometry pass makes."""
    seen: list[ImageId] = []
    real = batch._load_for_detection

    def counting(job):
        seen.append(job.page.image_id)
        return real(job)

    monkeypatch.setattr(batch, "_load_for_detection", counting)
    return seen


def _run(
    stages: StageSequence,
    pages: list[PageId],
    before: BatchResult | None = None,
    end_stage: FilterStage = FilterStage.OUTPUT,
    dpi: Dpi | None = None,
    fails: bool = False,
) -> BatchResult:
    """Run a batch and check that it detected every page, or failed every page."""
    with ThreadPoolExecutor(1) as pool:
        result = run_batch(
            stages,
            pages,
            pages[0].image_id.file_path.parent / "out",
            max_workers=1,
            executor=pool,  # type: ignore[arg-type]
            end_stage=end_stage,
            output_records=None if before is None else before.output_records,
            dpi_overrides=None if dpi is None else {pages[0].image_id: dpi},
        )
    assert sorted([*result.detected, *result.failed]) == sorted(pages)
    assert bool(result.failed) == fails
    return result


def test_a_repeat_batch_decodes_nothing_and_reports_the_same(
    stages, pages, detection_decodes
):
    first = _run(stages, pages)
    params = collect_stage_params(stages, pages)
    detection_decodes.clear()

    second = _run(stages, pages, first)

    assert detection_decodes == []
    assert second.reused == pages
    assert second.detected == first.detected
    assert second.source_sizes == first.source_sizes
    assert collect_stage_params(stages, pages) == params


def test_a_batch_after_manual_and_back_to_auto_detects_no_angle_again(
    stages, pages, monkeypatch
):
    _run(stages, pages, end_stage=FilterStage.DESKEW)
    params = collect_stage_params(stages, pages)
    stages.deskew_filter.set_manual_angle(pages[0], 3.0)
    _run(stages, pages, end_stage=FilterStage.DESKEW)
    detect = Mock(wraps=stages.deskew_filter.detect_skew)
    monkeypatch.setattr(DeskewFilter, "detect_skew", detect)

    stages.deskew_filter.redetect_rotation(pages[0])
    _run(stages, pages, end_stage=FilterStage.DESKEW)

    detect.assert_not_called()
    assert collect_stage_params(stages, pages) == params


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda s, p: s.deskew_filter.reset_to_auto(p), id="deskew-auto"),
        pytest.param(
            lambda s, p: s.deskew_filter.set_manual_angle(p, 3.0),
            id="deskew-moves-the-automatic-content-box",
        ),
        pytest.param(
            lambda s, p: s.fix_orientation_filter.set_rotation(
                p.image_id, OrthogonalRotation(degrees=90)
            ),
            id="orientation",
        ),
    ],
)
def test_an_edit_that_needs_detection_gives_what_a_batch_without_records_gives(
    stages, pages, detection_decodes, edit
):
    first = _run(stages, pages)
    edit(stages, pages[0])
    fresh = restore_stages(
        collect_stage_defaults(stages), collect_stage_params(stages, pages)
    )
    detection_decodes.clear()

    _run(stages, pages, first, FilterStage.PAGE_LAYOUT)

    assert detection_decodes
    _run(fresh, pages, None, FilterStage.PAGE_LAYOUT)
    assert collect_stage_params(stages, pages) == collect_stage_params(fresh, pages)


def test_a_new_resolution_gives_what_a_batch_without_records_gives(stages, pages):
    first = _run(stages, pages)
    fresh = restore_stages(
        collect_stage_defaults(stages), collect_stage_params(stages, pages)
    )
    dpi = Dpi(horizontal=600, vertical=400)

    _run(stages, pages, first, FilterStage.PAGE_LAYOUT, dpi)

    _run(fresh, pages, None, FilterStage.PAGE_LAYOUT, dpi)
    assert collect_stage_params(stages, pages) == collect_stage_params(fresh, pages)


def test_a_source_replaced_by_another_size_is_detected_again(
    stages, pages, detection_decodes
):
    first = _run(stages, pages)
    _write_scan(pages[0].image_id.file_path, width=700)
    detection_decodes.clear()

    second = _run(stages, pages, first)

    assert len(detection_decodes) == 2
    assert second.reused == []
    assert second.source_sizes == {pages[0].image_id: (700, 800)}


def test_a_settled_page_fails_when_its_source_no_longer_decodes(stages, pages):
    """The header of the damaged file is intact, so only decoding shows it."""
    first = _run(stages, pages)
    path = pages[0].image_id.file_path
    noise = np.random.default_rng(1).integers(0, 256, (800, 600), np.uint8)
    write_image(path, noise, Dpi.uniform(600))
    data = bytearray(path.read_bytes())
    data[2000:-4000] = bytes(len(data) - 6000)
    path.write_bytes(data)

    second = _run(stages, pages, first, FilterStage.SELECT_CONTENT, fails=True)

    assert list(second.failed) == pages
    assert second.detected == []


def test_a_scan_without_a_resolution_gets_the_default_decoded_or_not(
    tmp_path, monkeypatch
):
    path = tmp_path / "scan.png"
    write_image(path, np.full((40, 30), 225, np.uint8), Dpi())
    page = PageId(image_id=ImageId(file_path=path))
    settings = batch._pack_settings(batch.collect_stage_defaults(StageSequence()), {})
    config = batch._PhaseConfig("", settings, default_dpi=150)
    seen = []
    monkeypatch.setattr(
        batch,
        "detect_geometry",
        lambda scan, page, stages, options, full_size: seen.append(
            (options.dpi, full_size)
        ),
    )

    for stamp in (None, FileStamp.of(path)):
        batch._detect_page(batch._PageJob(page, config, rendered_source=stamp))

    assert seen == [(Dpi.uniform(150), (30, 40))] * 2


@pytest.mark.parametrize("debug", [False, True])
def test_only_debug_images_make_a_settled_page_read_its_pixels(debug):
    page = PageId(image_id=ImageId(file_path=Path("scan.tif")))
    pixels = np.full((400, 300), 225, np.uint8)
    pixels[100:300:20, 60:240] = 40
    stages = StageSequence()
    options = PipelineOptions(end_stage=FilterStage.DESKEW)
    detect_geometry(pixels, page, stages, options)
    reads = []

    def read():
        reads.append(1)
        return pixels

    with DebugImages() as images:
        options.debug_images = images if debug else None
        detect_geometry(read, page, stages, options, full_size=(300, 400))

    assert len(reads) == debug
