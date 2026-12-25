"""The polarity a batch measures, hands to Output and stores."""

from pathlib import Path

import numpy as np
import pytest

from scantailor.core import pipeline
from scantailor.core.batch import PageDetected, run_batch
from scantailor.core.image_io import load_image, write_image
from scantailor.core.models import Dpi, ImageId, PageId, SubPage
from scantailor.core.project import ImageMetadata, Project
from scantailor.core.propagation import ProjectPageLister
from scantailor.core.settings import BlackOnWhiteDetection
from scantailor.core.stage_sequence import StageSequence
from scantailor.filters.page_split.layout_type import LayoutType
from tests.core.dark_pages import dark_page, printed_page
from tests.core.inline_pool import InlinePool


@pytest.fixture
def dark_source(tmp_path: Path) -> PageId:
    path = tmp_path / "in" / "dark.tif"
    path.parent.mkdir()
    write_image(path, dark_page(400, 500), Dpi.uniform(300))
    return PageId(image_id=ImageId(file_path=path), sub_page=SubPage.SINGLE_PAGE)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("detection", "stored"),
    [(BlackOnWhiteDetection(), False), (BlackOnWhiteDetection(at_output=False), True)],
    ids=["measured at output", "not measured at output"],
)
def test_batch_stores_the_polarity_output_worked_in(
    tmp_path: Path,
    dark_source: PageId,
    detection: BlackOnWhiteDetection,
    stored: bool,
):
    stages = StageSequence()

    result = run_batch(
        stages,
        [dark_source],
        tmp_path / "out",
        max_workers=1,
        black_on_white_detection=detection,
    )

    assert result.failed == {}
    assert stages.output_filter.get_params(dark_source).black_on_white is stored
    written, _ = load_image(ImageId(file_path=result.written[dark_source]))
    assert (np.mean(written) < 128) is not stored


@pytest.mark.parametrize(
    ("dpi", "spread", "replaced", "measured"),
    [
        (300, False, False, 1),
        (300, True, False, 2),
        (300, False, True, 2),
        (600, False, False, 2),
    ],
    ids=["whole scan", "two halves", "file replaced", "detected on a shrunk copy"],
)
def test_a_batch_measures_a_page_again_only_when_output_reads_other_pixels(
    tmp_path, monkeypatch, dpi, spread, replaced, measured
):
    path = tmp_path / "in" / "scan.tif"
    path.parent.mkdir()
    write_image(path, dark_page(800, 500), Dpi.uniform(dpi))
    page = PageId(image_id=ImageId(file_path=path))
    project, stages = Project(), StageSequence()
    project.add_image(
        page.image_id, ImageMetadata(width=800, height=500, dpi=Dpi.uniform(dpi))
    )
    if spread:
        stages.page_split_filter.set_layout_type(page, LayoutType.TWO_PAGES)
    calls = []
    measure = pipeline.is_black_on_white

    def measuring(*args):
        calls.append(measure(*args))
        return calls[-1]

    def replacing(event):
        if replaced and isinstance(event, PageDetected):
            write_image(path, printed_page(800, 500), Dpi.uniform(300))

    monkeypatch.setattr(pipeline, "is_black_on_white", measuring)

    result = run_batch(
        stages,
        [page],
        tmp_path / "out",
        max_workers=1,
        executor=InlinePool(),
        on_progress=replacing,
        page_lister=ProjectPageLister(project, stages) if spread else None,
    )

    assert not result.failed
    assert len(result.written) == 1 + spread
    assert len(calls) == measured
    for written in result.written:
        params = stages.output_filter.get_params(written)
        assert params.black_on_white is replaced
