"""An Output thumbnail is made from the file a batch wrote while that is current."""

import os
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PySide6 import QtCore, QtGui

from scantailor.app.ui import MainWindow as main_window_module
from scantailor.app.ui.MainWindow import MainWindowManager
from scantailor.app.ui.page_renderer import (
    WrittenOutput,
    _read_written_page,
    bgr_to_rgb,
    render_page,
    render_thumbnail,
    thumbnail_from_output_file,
)
from scantailor.core.batch import BatchEvent, BatchResult, PageDone, run_batch
from scantailor.core.image_io import write_image
from scantailor.core.models import Dpi, ImageId, PageId
from scantailor.core.page_source import dpi_overrides_of
from scantailor.core.pipeline import DEFAULT_STAGES
from scantailor.core.settings import (
    ApplicationSettings,
    BlackOnWhiteDetection,
    TiffCompression,
    TiffCompressions,
)
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.output.color_options import (
    ColorCommonOptions,
    PosterizationOptions,
)
from scantailor.filters.output.dewarping_options import DewarpingMode, DewarpingOptions
from scantailor.filters.output.splitting_options import SplittingOptions
from scantailor.filters.page_split.layout_type import LayoutType
from tests.dewarping.synthetic import PAGE_DPI, curved_text_page

OUTPUT = str(int(FilterStage.OUTPUT))
# 160 logical pixels on a screen scaled to 200%.
BOX = QtCore.QSize(320, 320)


@dataclass
class _Batch:
    """A page a batch has written, and what a thumbnail worker knows of it."""

    page: PageId
    stages: StageSequence
    written: WrittenOutput

    @property
    def file(self) -> Path:
        return self.written.directory / self.written.names[self.page]

    def from_file(self) -> QtGui.QImage | None:
        return thumbnail_from_output_file(
            self.page, self.stages, BOX, self.written, stage_list=DEFAULT_STAGES
        )


@pytest.fixture
def run() -> Iterator[Callable[..., BatchResult]]:
    """``run_batch`` with its worker inside this process."""
    with ThreadPoolExecutor(1) as executor:

        def run_here(*args: Any, **kwargs: Any) -> BatchResult:
            result = run_batch(*args, executor=executor, max_workers=1, **kwargs)
            assert not result.failed
            return result

        yield run_here


@pytest.fixture
def make_batch(
    tmp_path: Path, run: Callable[..., BatchResult]
) -> Callable[..., _Batch]:
    """Write a page of curved text beside a coloured picture with some options."""

    def make(
        options: Mapping[str, object],
        compressions: TiffCompressions | None = None,
    ) -> _Batch:
        scan = cv2.cvtColor(curved_text_page(), cv2.COLOR_GRAY2BGR)
        ramp = np.linspace(30, 200, 400, dtype=np.uint8)
        scan[1100:1400, 400:800] = np.stack([ramp, ramp[::-1], ramp // 2], axis=1)
        path = tmp_path / "scan.tif"
        write_image(path, scan, Dpi.uniform(PAGE_DPI))
        page = PageId(image_id=ImageId(file_path=path))
        stages = StageSequence()
        stages.page_split_filter.set_layout_type(page, LayoutType.SINGLE_PAGE_UNCUT)
        stages.deskew_filter.set_manual_angle(page, 0.0)
        params = stages.output_filter.get_params(page)
        stages.output_filter.set_params(
            page,
            params.model_copy(update={"output_dpi": Dpi.uniform(PAGE_DPI), **options}),
        )
        out = tmp_path / "out"
        result = run(stages, [page], out, tiff_compressions=compressions)
        names = {page: result.written[page].name}
        return _Batch(page, stages, WrittenOutput(out, names, result.output_records))

    return make


@pytest.fixture
def batch(make_batch: Callable[..., _Batch]) -> _Batch:
    return make_batch({})


def _pixels(image: QtGui.QImage) -> np.ndarray:
    """Return the image's RGB pixels, whichever format it is stored in.

    Args:
        image (QtGui.QImage): The image.

    Returns:
        numpy.ndarray of numpy.uint8: ``(H, W * 3)`` rows without padding.
    """
    rgb = image.convertToFormat(QtGui.QImage.Format.Format_RGB888)
    rows = np.frombuffer(rgb.constBits(), np.uint8).reshape(rgb.height(), -1)
    return rows[:, : 3 * rgb.width()].copy()


_MIXED = {"color_mode": ColorMode.MIXED}
_COLOUR = {"color_mode": ColorMode.COLOR_GRAYSCALE}


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="black-and-white"),
        pytest.param(_COLOUR, id="colour"),
        pytest.param(_MIXED, id="mixed"),
        pytest.param(
            _COLOUR
            | {
                "color_common": ColorCommonOptions(
                    posterization=PosterizationOptions(enabled=True)
                )
            },
            id="palette",
        ),
        pytest.param(
            _MIXED
            | {
                "splitting": SplittingOptions(
                    split_output=True, original_background=True
                )
            },
            id="split",
        ),
        pytest.param(
            _COLOUR | {"dewarping": DewarpingOptions(mode=DewarpingMode.AUTO)},
            id="dewarped",
        ),
    ],
)
def test_the_file_and_its_thumbnail_equal_the_render(make_batch, options):
    batch = make_batch(options)

    thumbnail = batch.from_file()

    assert thumbnail is not None
    rendered = render_thumbnail(batch.page, batch.stages, FilterStage.OUTPUT, BOX)
    assert np.array_equal(_pixels(thumbnail), _pixels(rendered))
    in_full = _read_written_page(
        batch.page, batch.stages, batch.written, None, DEFAULT_STAGES
    )
    assert in_full is not None
    assert np.array_equal(
        bgr_to_rgb(in_full),
        render_page(batch.page, batch.stages, FilterStage.OUTPUT),
    )


def test_a_jpeg_compressed_file_is_not_used_but_a_bilevel_one_beside_it_is(
    make_batch, monkeypatch
):
    compressions = TiffCompressions(color=TiffCompression.JPEG)
    monkeypatch.setattr(ApplicationSettings, "tiff_compressions", compressions)

    assert make_batch(_COLOUR, compressions).from_file() is None
    assert make_batch({}, compressions).from_file() is not None


def _damage(batch: _Batch) -> None:
    """Make the file unreadable without changing its size or time.

    Args:
        batch (_Batch): The batch that wrote the file.
    """
    stat = batch.file.stat()
    batch.file.write_bytes(bytes(stat.st_size))
    os.utime(batch.file, ns=(stat.st_atime_ns, stat.st_mtime_ns))


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            lambda b: b.stages.output_filter.set_color_mode(b.page, ColorMode.MIXED),
            id="edited-settings",
        ),
        pytest.param(_damage, id="unreadable-file"),
    ],
)
def test_a_change_since_the_batch_leaves_the_page_to_the_render(batch, change):
    assert batch.from_file() is not None

    change(batch)

    assert batch.from_file() is None


def test_turning_off_measuring_at_output_leaves_the_page_to_the_render(
    batch, monkeypatch
):
    unmeasured = BlackOnWhiteDetection(at_output=False)
    monkeypatch.setattr(ApplicationSettings, "polarity_detection", unmeasured)

    assert batch.from_file() is None


@pytest.mark.parametrize(
    "finished", [False, True], ids=["page-reported", "batch-finished"]
)
def test_the_window_serves_a_written_page_without_rendering_it(
    project_window: MainWindowManager, run, monkeypatch, finished
):
    window, project = project_window, project_window.project
    assert project is not None
    events: list[BatchEvent] = []
    pages = project.get_pages()
    result = run(
        window.stages,
        pages,
        project.output_directory,
        dpi_overrides=dpi_overrides_of(project),
        on_progress=events.append,
    )
    page = pages[-1]
    rendered: list[PageId] = []

    def noted(
        page_id: PageId, stages: StageSequence, stage: FilterStage, *args, **kwargs
    ) -> QtGui.QImage:
        if stage == FilterStage.OUTPUT:
            rendered.append(page_id)
        return render_thumbnail(page_id, stages, stage, *args, **kwargs)

    monkeypatch.setattr(main_window_module, "render_thumbnail", noted)
    if finished:
        window._on_batch_finished(result)
    else:
        (done,) = [e for e in events if isinstance(e, PageDone) and e.page == page]
        window._on_batch_progress(done)

    thumbnail = window._render_page_thumbnail(
        page, OUTPUT, window.thumbnails.model.picture_size
    )

    assert not thumbnail.isNull()
    assert rendered == []
