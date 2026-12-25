"""Batches that render from the gray scans their first pass kept."""

import tempfile
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, Future
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from scantailor.core import batch, kept_scans
from scantailor.core.batch import PageDetected, run_batch
from scantailor.core.models import Dpi, ImageId, PageId, SubPage
from scantailor.core.settings import ApplicationSettings
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.page_split.layout_type import LayoutType


@pytest.fixture(autouse=True)
def temporary_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty temporary folder with room for scans, whatever the computer has."""
    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    monkeypatch.setattr(kept_scans, "FREE_DISK_BYTES", 0)
    monkeypatch.setattr(kept_scans, "_is_held_in_memory", lambda _path: False)
    return folder


class _InlinePool(Executor):
    """Runs each job as it is submitted, in this process."""

    def submit(self, fn: Callable, /, *args: Any, **kwargs: Any) -> Future:
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as error:
            future.set_exception(error)
        return future


def _write_page(path: Path, dpi: int, first_line: int) -> PageId:
    """Write lines of dark blue text on tinted paper, 2 by 1.5 inches.

    Args:
        path (pathlib.Path): The image file.
        dpi (int): Its resolution.
        first_line (int): Where the first line goes, in pixels at 300 dpi.

    Returns:
        PageId: The whole image as a page.
    """
    scale = dpi / 300
    pixels = np.full((2 * dpi, 3 * dpi // 2, 3), (212, 238, 241), dtype=np.uint8)
    for top in range(first_line, 560, 34):
        cv2.putText(
            pixels,
            "The quick brown fox jumps.",
            (round(40 * scale), round(top * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8 * scale,
            (140, 35, 30),
            round(2 * scale),
            cv2.LINE_AA,
        )
    path.parent.mkdir(exist_ok=True)
    Image.fromarray(pixels[:, :, ::-1]).save(path, dpi=(dpi, dpi))
    return PageId(image_id=ImageId(file_path=path))


def _run(
    stages: StageSequence,
    pages: Sequence[PageId],
    out: Path,
    temporary_folder: Path,
    **options: Any,
) -> tuple[list[bytes], int]:
    """Run a batch, and check that it fails no page and leaves no scan.

    Args:
        stages (StageSequence): The stages.
        pages (Sequence[PageId]): The pages.
        out (pathlib.Path): Output folder.
        temporary_folder (pathlib.Path): Where the batch keeps scans.
        **options (Any): Further arguments of ``run_batch``.

    Returns:
        tuple[list[bytes], int]: The output files and how many scans were kept.
    """
    kept = []

    def count(event):
        if isinstance(event, PageDetected):
            kept.append(len(list(temporary_folder.glob("*/*.gray"))))

    result = run_batch(
        stages,
        pages,
        out,
        max_workers=1,
        executor=_InlinePool(),
        on_progress=count,
        **options,
    )
    assert not result.failed
    assert list(temporary_folder.iterdir()) == []
    return [path.read_bytes() for path in sorted(out.glob("*.tif"))], kept[-1]


@pytest.mark.parametrize(
    ("name", "dpi", "override", "kept", "decodes"),
    [
        ("a.tif", 300, None, 1, 1),
        ("a.tif", 300, Dpi(horizontal=400, vertical=400), 1, 1),
        ("a.tif", 600, None, 1, 1),
        ("a.jpg", 600, None, 0, 2),
    ],
)
def test_a_scan_decoded_in_full_is_decoded_once_and_gives_the_same_output(
    tmp_path, temporary_folder, monkeypatch, name, dpi, override, kept, decodes
):
    page = _write_page(tmp_path / "scans" / name, dpi, 60)
    decoded, detected_on = [], []
    load_page, detect_geometry = batch.load_page, batch.detect_geometry

    def loading(image_id, *args, **kwargs):
        decoded.append(image_id)
        return load_page(image_id, *args, **kwargs)

    def detecting(scan, *args, **kwargs):
        pixels = scan()
        detected_on.append(pixels.shape[:2])
        return detect_geometry(pixels, *args, **kwargs)

    monkeypatch.setattr(batch, "load_page", loading)
    monkeypatch.setattr(batch, "detect_geometry", detecting)

    def run(keep_scans):
        return _run(
            StageSequence(),
            [page],
            tmp_path / str(keep_scans),
            temporary_folder,
            keep_scans=keep_scans,
            dpi_overrides={page.image_id: override} if override else {},
        )

    ours, found = run(True)
    decoded_when_kept = len(decoded)
    twice, _ = run(False)

    assert ours == twice
    assert (found, decoded_when_kept) == (kept, decodes)
    assert detected_on == [(600, 450)] * 2


@pytest.mark.parametrize(
    ("in_colour", "kept"),
    [([SubPage.LEFT_PAGE], 1), ([SubPage.LEFT_PAGE, SubPage.RIGHT_PAGE], 0)],
)
def test_a_half_in_colour_is_rendered_from_the_image_beside_one_in_gray(
    tmp_path, temporary_folder, in_colour, kept
):
    image = _write_page(tmp_path / "scans" / "a.tif", 300, 60).image_id
    pages = [
        PageId(image_id=image, sub_page=half)
        for half in (SubPage.LEFT_PAGE, SubPage.RIGHT_PAGE)
    ]

    def run(keep_scans):
        stages = StageSequence()
        for page in pages:
            stages.page_split_filter.set_layout_type(page, LayoutType.TWO_PAGES)
        for half in in_colour:
            page = PageId(image_id=image, sub_page=half)
            params = stages.output_filter.get_params(page)
            stages.output_filter.set_params(
                page,
                params.model_copy(update={"color_mode": ColorMode.COLOR_GRAYSCALE}),
            )
        out = tmp_path / str(keep_scans)
        return _run(stages, pages, out, temporary_folder, keep_scans=keep_scans)

    ours, found = run(True)
    twice, _ = run(False)

    assert len(ours) == 2
    assert ours == twice
    assert found == kept


@pytest.mark.parametrize(
    ("setting", "asked", "end_stage", "keeps"),
    [
        (True, None, FilterStage.OUTPUT, True),
        (False, None, FilterStage.OUTPUT, False),
        (True, False, FilterStage.OUTPUT, False),
        (True, None, FilterStage.PAGE_LAYOUT, False),
    ],
)
def test_the_setting_decides_unless_the_caller_does_and_only_for_output(
    tmp_path, temporary_folder, setting, asked, end_stage, keeps
):
    ApplicationSettings.get_instance().keep_decoded_scans = setting
    page = _write_page(tmp_path / "scans" / "a.tif", 300, 60)

    _, kept = _run(
        StageSequence(),
        [page],
        tmp_path / "out",
        temporary_folder,
        keep_scans=asked,
        end_stage=end_stage,
    )

    assert bool(kept) == keeps


def test_an_image_replaced_between_the_passes_is_decoded_again(
    tmp_path, temporary_folder, monkeypatch
):
    path = tmp_path / "scans" / "a.tif"
    page = _write_page(path, 300, 60)
    decoded = []
    load_page, read_header = batch.load_page, batch.read_image_metadata

    def loading(*args):
        decoded.append(path.read_bytes())
        return load_page(*args)

    def replacing(*args):
        _write_page(path, 300, 90)
        return read_header(*args)

    monkeypatch.setattr(batch, "load_page", loading)
    monkeypatch.setattr(batch, "read_image_metadata", replacing)

    _, kept = _run(
        StageSequence(), [page], tmp_path / "out", temporary_folder, keep_scans=True
    )

    assert kept == 1
    assert len(set(decoded)) == 2


def test_a_batch_deletes_what_an_earlier_one_left(tmp_path, temporary_folder):
    left = temporary_folder / "scantailor-scans-left"
    left.mkdir()
    (left / "a.gray").touch()

    run_batch(StageSequence(), [], tmp_path / "out", keep_scans=False)

    assert not left.exists()
