"""An Output visit shows the file a batch wrote; a render waits until it is needed."""

import os
import threading
import tracemalloc
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from pytestqt.qtbot import QtBot

from scantailor.app.ui import page_renderer
from scantailor.app.ui.image_views.output import (
    ImageViewTab,
    OutputImageView,
    ViewZone,
    ZoneKind,
)
from scantailor.app.ui.MainWindow import MainWindowManager
from scantailor.core.batch import run_batch
from scantailor.core.models import PageId
from scantailor.core.page_source import dpi_overrides_of
from scantailor.core.project import Project
from scantailor.core.stage_sequence import FilterStage
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.output.dewarping_options import DewarpingMode, DewarpingOptions
from scantailor.filters.select_content.content_box import ContentBox
from tests.ui.conftest import RENDER_TIMEOUT_MS, settle


class _Visits:
    """A window whose pages a batch wrote, and how it got each page it showed."""

    def __init__(
        self, window: MainWindowManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.window = window
        self.rendered: list[PageId] = []
        self.from_file: list[PageId] = []
        self.reading_threads: set[int] = set()
        # Cleared by a test that holds a render once it has started.
        self.may_render = threading.Event()
        self.may_render.set()
        render = page_renderer.render_page_with_model
        decode = page_renderer.decode_written_page

        def counted(page: PageId, *args, **kwargs):
            # Only the render of the page on screen asks for the tabs' pictures.
            if kwargs.get("on_extras") is not None:
                self.rendered.append(page)
                assert self.may_render.wait(RENDER_TIMEOUT_MS / 1000)
            return render(page, *args, **kwargs)

        def noted(data: bytes):
            self.reading_threads.add(threading.get_ident())
            return decode(data)

        monkeypatch.setattr(page_renderer, "render_page_with_model", counted)
        monkeypatch.setattr(page_renderer, "decode_written_page", noted)
        window.renderer.written_page_found.connect(
            lambda page, _metrics: self.from_file.append(page)
        )

    @property
    def view(self) -> OutputImageView:
        view = self.window._panels.view
        assert isinstance(view, OutputImageView)
        return view

    @property
    def options(self) -> QtWidgets.QWidget:
        return self.window._panels.options

    @property
    def shown(self) -> np.ndarray:
        """The picture of the page on screen."""
        return self.window._panels._stage_image

    def settle(self, *timers: QtCore.QTimer) -> None:
        """Wait for the picture and for the scan, which the view needs to place it.

        Args:
            *timers (QtCore.QTimer): Timers to wait out as well.
        """
        assert self.window._panels._source_pool.waitForDone(RENDER_TIMEOUT_MS)
        settle(self.window, *timers)

    def batch(self) -> None:
        """Write every page, as a batch from Output does, in this process."""
        window, project = self.window, self.window.project
        assert project is not None
        with ThreadPoolExecutor(1) as executor:
            result = run_batch(
                window.stages,
                project.get_pages(),
                project.output_directory,
                dpi_overrides=dpi_overrides_of(project),
                executor=executor,
                max_workers=1,
            )
        assert not result.failed
        window._on_batch_finished(result)
        self.settle()

    def open_output(self) -> None:
        self.window._select_stage_row(int(FilterStage.OUTPUT))
        self.settle()
        self.forget()

    def forget(self) -> None:
        self.rendered.clear()
        self.from_file.clear()

    def visit(self, index: int = 1) -> PageId:
        """Go to another page without waiting for its picture."""
        self.window._go_to_page_index(index)
        page = self.window.current_page
        assert page is not None
        return page


@pytest.fixture
def visits(
    project_window: MainWindowManager, monkeypatch: pytest.MonkeyPatch
) -> _Visits:
    """Every page written by a batch, the first one on screen at Output."""
    made = _Visits(project_window, monkeypatch)
    made.batch()
    made.open_output()
    return made


def test_a_visit_shows_the_file_and_keeps_nothing_else(visits):
    window = visits.window

    page = visits.visit()
    visits.settle()

    assert (visits.rendered, visits.from_file) == ([], [page])
    assert threading.get_ident() not in visits.reading_threads
    assert window._panels._extras is None
    assert window.renderer._output_memo[1].last is None
    file_picture = visits.shown
    tag = window._thumbnail_digest(page, str(int(FilterStage.OUTPUT)))
    assert window.renderer.rendered(page, FilterStage.OUTPUT, tag) is file_picture
    window.reloadCurrentPage()
    visits.settle()
    assert visits.rendered == [page]
    assert window._panels._extras is not None
    # A batch ends on the first page, whose tabs then need a new render.
    visits.visit(0)
    visits.settle()
    visits.view.set_current_tab(ImageViewTab.DEWARPING)
    visits.settle()
    assert visits.view.control_points() != ([], [])
    visits.view.set_current_tab(ImageViewTab.OUTPUT)
    visits.batch()
    assert window._panels._extras is None
    assert visits.view.control_points() == ([], [])


def test_another_tab_renders_the_page_once_for_all_tabs(visits):
    tabs = (
        ImageViewTab.PICTURE_ZONES,
        ImageViewTab.DEWARPING,
        ImageViewTab.DESPECKLING,
    )
    for index, tab in zip((1, 2, 0), tabs):
        visits.view.set_current_tab(ImageViewTab.OUTPUT)
        visits.forget()
        page = visits.visit(index)
        visits.settle()
        assert visits.rendered == []

        for each in (tab, *ImageViewTab):
            visits.view.set_current_tab(each)
            visits.settle()

        assert (visits.rendered, visits.from_file) == ([page], [page])


def test_a_page_opened_on_another_tab_renders_at_once(visits):
    visits.view.set_current_tab(ImageViewTab.FILL_ZONES)
    visits.settle()
    visits.forget()

    page = visits.visit()
    visits.settle()

    assert (visits.rendered, visits.from_file) == ([page], [])


def test_a_batch_that_ends_with_another_tab_open_reads_no_file(visits):
    """The tab still has the pictures from before the batch, now out of date."""
    page = visits.window.current_page
    visits.view.set_current_tab(ImageViewTab.FILL_ZONES)
    visits.settle()
    visits.forget()

    visits.batch()

    assert (visits.rendered, visits.from_file) == ([page], [])


def test_a_tab_opened_while_the_file_is_read_renders_once_after_it(visits):
    page = visits.visit()
    visits.view.set_current_tab(ImageViewTab.DESPECKLING)
    visits.settle()

    assert (visits.rendered, visits.from_file) == ([page], [page])


def test_a_tab_opened_during_a_render_does_not_start_it_again(qtbot, visits):
    page = visits.visit()
    visits.settle()
    visits.may_render.clear()
    visits.options._threshold_slider.setValue(30)
    qtbot.waitUntil(lambda: visits.rendered == [page], timeout=RENDER_TIMEOUT_MS)
    visits.view.set_current_tab(ImageViewTab.DEWARPING)
    visits.may_render.set()
    visits.settle()

    assert (visits.rendered, visits.from_file) == ([page], [page])


def test_an_edit_back_to_the_files_settings_still_renders(visits):
    page = visits.visit()
    visits.settle()
    slider = visits.options._threshold_slider
    start = slider.value()
    before = visits.shown

    slider.setValue(30)
    visits.settle()
    assert not np.array_equal(visits.shown, before)
    slider.setValue(start)
    visits.settle()

    assert (visits.rendered, visits.from_file) == ([page, page], [page])


def test_a_tab_opened_before_a_delayed_edit_is_reported_renders_once(visits):
    window = visits.window
    page = visits.visit()
    visits.settle()
    window.stages.output_filter.set_params(
        page,
        window.stages.output_filter.get_params(page).with_dewarping(
            DewarpingOptions(mode=DewarpingMode.AUTO)
        ),
    )
    options = visits.options
    options._min_span_spinbox.setValue(options._min_span_spinbox.value() + 5)
    assert options._reload_timer.isActive()

    visits.view.set_current_tab(ImageViewTab.FILL_ZONES)

    assert not options._reload_timer.isActive()
    visits.settle()
    assert visits.rendered == [page]


def test_a_visit_without_a_usable_file_renders(visits):
    window = visits.window
    project = window.project
    assert project is not None
    unrecorded, replaced, damaged = window.pages()
    project.forget_output_records([unrecorded])
    window._refresh_written_output()
    written = window._written_output
    file = written.directory / written.names[replaced]
    file.write_bytes(file.read_bytes() + b"\0")
    file = written.directory / written.names[damaged]
    stat = file.stat()
    file.write_bytes(bytes(stat.st_size))
    os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    for index in (1, 2, 0):
        visits.visit(index)
        visits.settle()

    assert visits.rendered == [replaced, damaged, unrecorded]
    assert visits.from_file == []


def test_debug_mode_renders_on_the_visit(visits):
    visits.window.debug = True

    page = visits.visit()
    visits.settle()

    assert (visits.rendered, visits.from_file) == ([page], [])


@pytest.mark.parametrize("mode", [ColorMode.BLACK_AND_WHITE, ColorMode.COLOR_GRAYSCALE])
def test_the_render_leaves_the_zoomed_view_of_the_file_as_it_is(
    project_window, monkeypatch, mode
):
    """The second mode's file is grey while its render is RGB."""
    visits = _Visits(project_window, monkeypatch)
    for page in project_window.pages():
        project_window.stages.output_filter.set_color_mode(page, mode)
    visits.batch()
    visits.open_output()
    visits.visit()
    visits.settle()
    view = visits.view
    view.set_current_tab(ImageViewTab.OUTPUT)
    view.set_zoom(1.7, QtCore.QPointF(37.0, 61.0))
    view.verticalScrollBar().setValue(view.verticalScrollBar().value() + 13)
    visits.settle(view._hq_timer)
    image, transform = view.image, view.image_to_widget()
    redrawn: list[bool] = []
    view.transform_changed.connect(lambda: redrawn.append(True))

    view.set_current_tab(ImageViewTab.FILL_ZONES)
    visits.settle()

    assert len(visits.rendered) == 1
    assert view.image is image
    assert view.image_to_widget() == transform
    assert redrawn == []
    assert view._hq_ready


def _dewarp_automatically(window: MainWindowManager) -> None:
    for page in window.pages():
        params = window.stages.output_filter.get_params(page)
        window.stages.output_filter.set_params(
            page, params.with_dewarping(DewarpingOptions(mode=DewarpingMode.AUTO))
        )


def test_the_dewarping_note_comes_from_the_record_of_a_saved_project(
    project_window, monkeypatch, tmp_path
):
    visits = _Visits(project_window, monkeypatch)
    _dewarp_automatically(project_window)
    visits.batch()
    project = project_window.project
    assert project is not None
    project.save(tmp_path / "book.json")
    saved = Project.load(tmp_path / "book.json").project.output_record_map()
    project.set_output_records(saved)
    project_window._refresh_written_output()
    visits.open_output()

    page = visits.visit()
    visits.settle()

    assert (visits.rendered, visits.from_file) == ([], [page])
    metrics = saved[page].dewarp_metrics
    assert metrics is not None
    note = visits.view.dewarp_note()
    assert note == visits.options._dewarp_metrics_label.text() == metrics.describe()
    visits.view.set_current_tab(ImageViewTab.DEWARPING)
    visits.settle()
    assert visits.view.dewarp_note() == note


def test_an_automatically_dewarped_page_without_a_noted_finding_renders(
    project_window, monkeypatch
):
    visits = _Visits(project_window, monkeypatch)
    _dewarp_automatically(project_window)
    visits.batch()
    project = project_window.project
    assert project is not None
    old = project.model_dump(mode="json")
    for record in old["output_records"]:
        del record["dewarp_metrics"], record["dewarp_metrics_noted"]
    project.output_records = Project.model_validate(old).output_records
    project_window._refresh_written_output()
    visits.open_output()

    page = visits.visit()
    visits.settle()

    assert (visits.rendered, visits.from_file) == ([page], [])
    assert visits.view.dewarp_note() != ""


def test_a_blank_automatically_dewarped_page_shows_its_file(
    project_window, monkeypatch
):
    """Dewarping has nothing to say about such a page, which is not an old record."""
    visits = _Visits(project_window, monkeypatch)
    _dewarp_automatically(project_window)
    for page in project_window.pages():
        params = project_window.stages.select_content_filter.get_params(page)
        project_window.stages.select_content_filter.set_params(
            page, params.with_manual_content(ContentBox())
        )
    visits.batch()
    visits.open_output()

    page = visits.visit()
    visits.settle()

    record = project_window._written_output.records[page]
    assert record.dewarp_metrics is None
    assert (visits.rendered, visits.from_file) == ([], [page])


def test_an_edit_of_the_size_of_a_grey_page_shows_the_new_size(
    project_window, monkeypatch
):
    """The grey file is compared with an RGB render of another height and width."""
    visits = _Visits(project_window, monkeypatch)
    for page in project_window.pages():
        project_window.stages.output_filter.set_color_mode(
            page, ColorMode.COLOR_GRAYSCALE
        )
    visits.batch()
    visits.open_output()
    page = visits.visit()
    visits.settle()
    height, width = visits.shown.shape[:2]
    spinbox = visits.options._dpi_spinbox

    spinbox.setValue(spinbox.value() // 2)
    visits.settle()

    assert visits.rendered == [page]
    assert visits.shown.shape[:2] == pytest.approx((height / 2, width / 2), abs=1)


@pytest.fixture
def waiting(
    project_window: MainWindowManager, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot
) -> Iterator[_Visits]:
    """A dewarped Mixed page shown from its file, whose render for Dewarping is held."""
    visits = _Visits(project_window, monkeypatch)
    _dewarp_automatically(project_window)
    for page in project_window.pages():
        project_window.stages.output_filter.set_color_mode(page, ColorMode.MIXED)
    visits.batch()
    visits.open_output()
    page = visits.visit()
    visits.settle()
    visits.may_render.clear()
    visits.view.set_current_tab(ImageViewTab.DEWARPING)
    qtbot.waitUntil(lambda: visits.rendered == [page], timeout=RENDER_TIMEOUT_MS)
    yield visits
    visits.may_render.set()


def test_tabs_wait_and_refuse_edits_until_their_pictures_arrive(waiting):
    view, output = waiting.view, waiting.window.stages.output_filter
    page = waiting.window.current_page
    before = output.get_params(page)
    assert view.is_waiting()
    assert view.control_points() == ([], [])
    view.set_current_tab(ImageViewTab.PICTURE_ZONES)
    assert view.is_waiting()
    square = QtGui.QPolygonF(QtCore.QRectF(10, 10, 50, 50))
    view.set_zones([ViewZone(kind, square, (0, 0, 0)) for kind in ZoneKind])
    view.zones_changed.emit()

    after = output.get_params(page)
    assert after.picture_zones == before.picture_zones
    assert len(after.fill_zones) == 1

    waiting.may_render.set()
    waiting.settle()
    assert not view.is_waiting()
    view.set_current_tab(ImageViewTab.DEWARPING)
    assert not view.is_waiting()
    assert view.control_points() != ([], [])


def test_a_failed_render_ends_the_wait(waiting, monkeypatch):
    """The fault comes after the render, while its picture is compared."""

    def broken(*_args):
        raise ValueError("broken picture")

    monkeypatch.setattr(page_renderer, "_same_picture", broken)

    waiting.may_render.set()
    waiting.settle()

    assert not waiting.view.is_waiting()
    assert waiting.view.control_points() == ([], [])


def test_a_failed_batch_renders_the_page_its_start_cancelled(waiting, monkeypatch):
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *_args: None)
    waiting.window._cancel_render()
    waiting.may_render.set()

    waiting.window._on_batch_failed("no worker")
    waiting.settle()

    assert not waiting.view.is_waiting()
    assert waiting.view.control_points() != ([], [])


def test_a_fault_while_the_file_is_read_renders_the_page(visits, monkeypatch):
    def broken(_data):
        raise ValueError("broken file")

    monkeypatch.setattr(page_renderer, "decode_written_page", broken)

    page = visits.visit()
    visits.settle()

    assert (visits.rendered, visits.from_file) == ([page], [])


def test_the_wait_ends_when_the_project_has_no_page_to_show(waiting):
    waiting.window._panels.set_page(None)

    assert not waiting.view.is_waiting()


@pytest.mark.parametrize("changed", [False, True])
def test_pictures_are_compared_without_a_copy_as_large_as_they_are(changed):
    file = np.zeros((2000, 1000), np.uint8)
    render = np.zeros((2000, 1000, 3), np.uint8)
    render[-1, -1, -1] = changed

    tracemalloc.start()
    same = page_renderer._same_picture(file, render)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    assert same is not changed
    assert peak < render.nbytes / 10
