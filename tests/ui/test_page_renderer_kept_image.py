"""The thumbnail of the page on screen reuses the render the view already shows."""

import gc
import os
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6 import QtCore
from pytestqt.qtbot import QtBot

from scantailor.app.ui import MainWindow as main_window_module
from scantailor.app.ui import page_renderer
from scantailor.app.ui.MainWindow import MainWindowManager
from scantailor.app.ui.page_renderer import (
    PageRenderer,
    render_page_with_model,
    shrink_to_thumbnail,
)
from scantailor.core.image_io import write_image
from scantailor.core.models import Dpi, ImageId, PageId, SubPage
from scantailor.core.page_source import LoadedPage
from scantailor.core.pipeline import DEFAULT_STAGES, OutputMemo
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.output.generator import OutputSteps
from scantailor.filters.page_layout.params import ContentRect, ContentSize
from scantailor.filters.page_split.layout_type import LayoutType
from scantailor.filters.select_content.content_box import ContentBox
from tests.ui.conftest import RENDER_TIMEOUT_MS


@pytest.fixture
def page(tmp_path: Path) -> PageId:
    pixels = np.full((400, 300, 3), 220, dtype=np.uint8)
    pixels[100:300, 80:220] = (40, 60, 90)
    path = tmp_path / "page.tif"
    write_image(path, pixels, Dpi.uniform(300))
    return PageId(image_id=ImageId(file_path=path))


def _stages(page: PageId) -> StageSequence:
    stages = StageSequence()
    stages.page_split_filter.set_layout_type(page, LayoutType.SINGLE_PAGE_UNCUT)
    stages.deskew_filter.set_manual_angle(page, 0.0)
    stages.select_content_filter.set_manual_content(
        page, ContentBox(x=80, y=100, width=140, height=200)
    )
    return stages


def _render(qtbot: QtBot, renderer: PageRenderer, *args, **kwargs) -> np.ndarray:
    with qtbot.waitSignal(renderer.render_done, timeout=RENDER_TIMEOUT_MS) as blocker:
        renderer.request(*args, stage_list=DEFAULT_STAGES, **kwargs)
    renderer.wait_for_done()
    return blocker.args[1]


def test_a_tagged_render_is_handed_out_for_its_page_stage_and_tag(
    qtbot: QtBot, page: PageId
) -> None:
    renderer = PageRenderer()

    image = _render(
        qtbot, renderer, page, _stages(page), FilterStage.DESKEW, tag="params-1"
    )

    assert renderer.rendered(page, FilterStage.DESKEW, "params-1") is image
    assert renderer.rendered(page, FilterStage.DESKEW, "params-2") is None
    assert renderer.rendered(page, FilterStage.SELECT_CONTENT, "params-1") is None


def test_an_untagged_render_keeps_no_image(qtbot: QtBot, page: PageId) -> None:
    renderer = PageRenderer()

    _render(qtbot, renderer, page, _stages(page), FilterStage.DESKEW)

    assert renderer.rendered(page, FilterStage.DESKEW, None) is None


def test_a_new_request_or_a_cancel_drops_the_kept_image(
    qtbot: QtBot, page: PageId
) -> None:
    renderer = PageRenderer()
    stages = _stages(page)
    _render(qtbot, renderer, page, stages, FilterStage.DESKEW, tag="a")

    _render(qtbot, renderer, page, stages, FilterStage.SELECT_CONTENT)

    assert renderer.rendered(page, FilterStage.DESKEW, "a") is None
    _render(qtbot, renderer, page, stages, FilterStage.DESKEW, tag="a")
    renderer.cancel()
    assert renderer.rendered(page, FilterStage.DESKEW, "a") is None


def test_a_renderer_that_has_rendered_is_freed_without_the_cycle_collector(
    qtbot: QtBot, page: PageId
) -> None:
    renderer = PageRenderer()
    _render(qtbot, renderer, page, _stages(page), FilterStage.DESKEW, tag="a")
    destroyed: list[bool] = []
    renderer.destroyed.connect(lambda: destroyed.append(True))
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del renderer
        assert destroyed
    finally:
        if was_enabled:
            gc.enable()


def test_a_shrunk_page_fits_the_box_and_keeps_its_shape() -> None:
    image = np.zeros((400, 200, 3), dtype=np.uint8)

    thumbnail = shrink_to_thumbnail(image, QtCore.QSize(100, 100))

    assert (thumbnail.width(), thumbnail.height()) == (50, 100)


@pytest.mark.slow
def test_the_output_thumbnail_of_the_page_on_screen_reuses_its_render(
    qtbot: QtBot,
    project_window: MainWindowManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    getattr(
        project_window, f"actionSwitchFilter{int(FilterStage.OUTPUT) + 1}"
    ).trigger()
    layout = project_window.stages.page_layout_filter.settings
    for each in project_window.pages():
        layout.update_content_size_and_get_aggregate(
            each,
            ContentRect(width=600, height=800),
            ContentRect(width=500, height=700),
            ContentSize(width_mm=100, height_mm=150),
        )
    # A render, or the thumbnails of the other pages it sets off, can move the
    # aggregate page size, which makes every thumbnail render again. Render
    # until one leaves the thumbnails alone: that is what a revisit looks like.
    for _ in range(4):
        epoch = project_window._thumbnail_epoch
        with qtbot.waitSignal(
            project_window.renderer.render_done, timeout=RENDER_TIMEOUT_MS
        ):
            project_window._request_render()
        project_window.renderer.wait_for_done()
        project_window.thumbnails.model.wait_for_idle(RENDER_TIMEOUT_MS)
        if project_window._thumbnail_epoch == epoch:
            break
    current = project_window._current_page
    assert current is not None
    pipeline_runs: list[PageId] = []

    def counted(page_id: PageId, *args, **kwargs):
        pipeline_runs.append(page_id)
        return real(page_id, *args, **kwargs)

    real = main_window_module.render_thumbnail
    monkeypatch.setattr(main_window_module, "render_thumbnail", counted)
    stage = str(int(FilterStage.OUTPUT))
    size = project_window.thumbnails.model.picture_size

    reused = project_window._render_page_thumbnail(current, stage, size)
    project_window._invalidate_thumbnails(current)
    rendered_again = project_window._render_page_thumbnail(current, stage, size)

    assert not reused.isNull()
    assert pipeline_runs == [current]
    assert (reused.width(), reused.height()) == (
        rendered_again.width(),
        rendered_again.height(),
    )


def test_output_steps_are_kept_only_while_the_page_stays_on_screen_in_output(
    qtbot, page
):
    renderer = PageRenderer()
    stages = _stages(page)
    other = PageId(image_id=page.image_id, sub_page=SubPage.RIGHT_PAGE)
    kept: list[weakref.ref] = []

    def render(shown: PageId, stage: FilterStage, **options: bool) -> OutputSteps:
        _render(qtbot, renderer, shown, stages, stage, **options)
        assert renderer._output_memo is not None
        steps = renderer._output_memo[1].last
        assert steps is not None
        kept.append(weakref.ref(steps))
        return steps

    first = render(page, FilterStage.OUTPUT)
    assert render(page, FilterStage.OUTPUT).view is first.view
    del first
    render(other, FilterStage.OUTPUT)
    assert kept[0]() is None and kept[1]() is None

    _render(qtbot, renderer, other, stages, FilterStage.PAGE_LAYOUT)
    assert kept[2]() is None
    render(page, FilterStage.OUTPUT)
    _render(qtbot, renderer, page, stages, FilterStage.OUTPUT, debug=True)
    assert kept[3]() is None
    render(page, FilterStage.OUTPUT)
    renderer.cancel()
    assert kept[4]() is None


def test_a_source_replaced_while_it_loads_leaves_no_steps(monkeypatch, page):
    load, memo = page_renderer.load_page, OutputMemo()

    def load_then_replace(*args: Any) -> LoadedPage:
        loaded = load(*args)
        os.utime(page.image_id.file_path, (1, 1))
        return loaded

    monkeypatch.setattr(page_renderer, "load_page", load_then_replace)
    render_page_with_model(
        page,
        _stages(page),
        FilterStage.OUTPUT,
        output_memo=memo,
        stage_list=DEFAULT_STAGES,
    )

    assert memo.last is None


def test_a_source_replaced_on_disk_is_rendered_anew(tmp_path):
    path = tmp_path / "scan.tif"
    page = PageId(image_id=ImageId(file_path=path))
    stages, memo = _stages(page), OutputMemo()

    def render(level: int, output_memo: OutputMemo | None) -> np.ndarray:
        pixels = np.full((400, 300), 220, dtype=np.uint8)
        pixels[100:300, 80 : 100 + level] = 30
        write_image(path, pixels, Dpi.uniform(300))
        os.utime(path, (level, level))
        return render_page_with_model(
            page,
            stages,
            FilterStage.OUTPUT,
            output_memo=output_memo,
            stage_list=DEFAULT_STAGES,
        )[0]

    before = render(10, memo)
    replaced = render(100, memo)

    assert not np.array_equal(before, replaced)
    assert np.array_equal(replaced, render(100, None))
