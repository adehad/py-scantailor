"""Files on disk count for the marks at Output, and the window never waits for them."""

import shutil
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from pytestqt.qtbot import QtBot

from scantailor.app.ui import batch_runner, output_files
from scantailor.app.ui.MainWindow import MainWindowManager
from scantailor.app.ui.output_files import OutputFilesReader
from scantailor.app.ui.page_renderer import WrittenOutput
from scantailor.app.ui.thumbnails.model import StatusRole
from scantailor.core.image_io import list_image_pages
from scantailor.core.output_reuse import find_files
from scantailor.core.page_status import PageStatus
from scantailor.core.project import FileStamp, PageOutputRecord, Project
from scantailor.core.stage_sequence import FilterStage
from tests.ui.conftest import RENDER_TIMEOUT_MS, flush_events, settle

DONE, STALE, MISSING = PageStatus


class HeldSearches:
    """Searches that begin on their own thread and end when the test says so."""

    def __init__(self, qtbot: QtBot) -> None:
        self.asked: list[tuple[Path, threading.Thread]] = []
        """The folder of each search and the thread it ran on."""
        self._qtbot = qtbot
        self._ended = 0
        self._may_end = threading.Semaphore(0)

    def __call__(self, records, folder, stopped):
        """Stand in for :func:`~scantailor.core.output_reuse.find_files`."""
        self.asked.append((folder, threading.current_thread()))
        assert self._may_end.acquire(timeout=RENDER_TIMEOUT_MS / 1000)
        # As when the last file was looked at before the answer was dropped.
        return find_files(records, folder, lambda: False)

    def end_one(self) -> None:
        """Let the search under way end, once it has begun."""
        self._qtbot.waitUntil(
            lambda: len(self.asked) > self._ended, timeout=RENDER_TIMEOUT_MS
        )
        self._ended += 1
        self._may_end.release()


@pytest.fixture
def held(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> HeldSearches:
    """Hold every search for files until the test ends it."""
    searches = HeldSearches(qtbot)
    monkeypatch.setattr(output_files, "find_files", searches)
    return searches


@pytest.fixture
def written(page_images) -> WrittenOutput:
    """Files that were written for the first page and are gone."""
    ((image, metadata),) = list_image_pages(page_images.paths[0])
    project = Project()
    project.add_image(image, metadata)
    (page,) = project.get_pages()
    record = PageOutputRecord(
        page=page,
        params_hash="",
        source=FileStamp(size=1, mtime_ns=1),
        files={"page.tif": FileStamp(size=1, mtime_ns=1)},
    )
    return WrittenOutput(page_images.directory, {page: "page.tif"}, {page: record})


def _finish(qtbot, reader: OutputFilesReader) -> None:
    qtbot.waitUntil(lambda: not reader.is_searching, timeout=RENDER_TIMEOUT_MS)


def test_questions_during_a_search_lead_to_one_more(qtbot, host, held, written):
    reader = OutputFilesReader(host)
    for _question in range(4):
        reader.ask(written)

    held.end_one()
    held.end_one()
    _finish(qtbot, reader)

    assert len(held.asked) == 2
    assert [each.files for each in reader.found.values()] == [{"page.tif": None}]


@pytest.mark.parametrize("give_up", [OutputFilesReader.drop, OutputFilesReader.forget])
def test_an_answer_that_nobody_wants_any_more_is_ignored(
    qtbot, host, held, written, give_up
):
    reader = OutputFilesReader(host)
    told = []
    reader.changed.connect(lambda: told.append(1))
    reader.ask(written)

    give_up(reader)
    held.end_one()
    _finish(qtbot, reader)

    assert (reader.found, told) == ({}, [])


@pytest.fixture
def processed(
    main_window, page_images, tmp_path, qtbot, monkeypatch
) -> MainWindowManager:
    """The window at Output, after a batch wrote every page."""
    monkeypatch.setattr(batch_runner, "pool_size", lambda _limit: 1)
    project = Project(output_directory=tmp_path / "out")
    project.output_directory.mkdir()
    for path in page_images.paths:
        for image, metadata in list_image_pages(path):
            project.add_image(image, metadata)
    path = tmp_path / "book.ScanTailor"
    project.save(path)
    main_window.open_project_file(path)
    settle(main_window)
    _select(main_window, FilterStage.OUTPUT)
    _run_batch(qtbot, main_window)
    settle(main_window)
    assert _marks(main_window) == [DONE] * 3
    return main_window


def _select(window: MainWindowManager, stage: FilterStage) -> None:
    window._select_stage(stage)
    settle(window)


def _run_batch(qtbot, window: MainWindowManager) -> None:
    with qtbot.waitSignal(window.batch_runner.finished, timeout=RENDER_TIMEOUT_MS):
        window._start_batch(window.pages())


def _marks(window: MainWindowManager) -> list[PageStatus]:
    model = window.thumbnails.model
    return [model.index(row).data(StatusRole) for row in range(model.rowCount())]


def _output_file(window: MainWindowManager, number: int) -> Path:
    page = window.pages()[number]
    return window.project.output_directory / window._written_output.names[page]


def _come_back(_window: MainWindowManager) -> None:
    application = QGuiApplication.instance()
    application.applicationStateChanged.emit(Qt.ApplicationState.ApplicationActive)


def _leave_output_and_return(window: MainWindowManager) -> None:
    _select(window, FilterStage.DESKEW)
    _select(window, FilterStage.OUTPUT)


@pytest.mark.parametrize("look_again", [_come_back, _leave_output_and_return])
def test_deleted_and_edited_files_are_marked_when_the_user_returns(
    processed, qtbot, look_again: Callable[[MainWindowManager], None]
):
    _output_file(processed, 0).unlink()
    _output_file(processed, 1).write_bytes(b"edited")

    look_again(processed)
    settle(processed)

    assert _marks(processed) == [MISSING, STALE, DONE]
    _run_batch(qtbot, processed)
    settle(processed)
    assert _marks(processed) == [DONE] * 3


def test_only_the_search_thread_looks_at_the_files(processed, monkeypatch):
    threads = []
    real = FileStamp.of
    monkeypatch.setattr(processed.thumbnails.model, "_thumbnail", lambda _page: None)
    monkeypatch.setattr(processed, "_request_render", lambda **_how: None)
    monkeypatch.setattr(
        FileStamp,
        "of",
        lambda path: threads.append(threading.current_thread()) or real(path),
    )

    _come_back(processed)
    processed.thumbnails.view.grab()
    settle(processed)

    # Nothing changed on disk, so each scan and output file is looked at once.
    assert len(threads) == 6
    assert threading.main_thread() not in threads


def test_a_late_answer_does_not_reach_another_project(processed, held):
    _come_back(processed)

    processed._close_project_without_saving()
    held.end_one()
    settle(processed)

    assert processed._output_files.found == {}


def test_a_late_answer_does_not_reach_another_output_folder(
    processed, qtbot, held, tmp_path
):
    copied = shutil.copytree(processed.project.output_directory, tmp_path / "copied")
    _output_file(processed, 0).unlink()
    _come_back(processed)

    processed.project.output_directory = copied
    processed._list_pages_in_thumbnails(processed.project)
    held.end_one()
    qtbot.waitUntil(lambda: len(held.asked) == 2, timeout=RENDER_TIMEOUT_MS)

    assert processed._output_files.found == {}
    held.end_one()
    settle(processed)
    assert _marks(processed) == [DONE] * 3


def test_a_batch_does_not_show_its_own_files_as_out_of_date(processed, qtbot, held):
    for number in range(3):
        _output_file(processed, number).write_bytes(b"edited")
    shown = []
    processed.batch_runner.progress.connect(
        lambda _event: shown.append(_marks(processed))
    )
    _come_back(processed)

    # The search began before the batch and ends while the batch writes.
    processed._start_batch(processed.pages())
    held.end_one()
    qtbot.waitUntil(
        lambda: not processed.batch_runner.is_running, timeout=RENDER_TIMEOUT_MS
    )
    held.end_one()
    settle(processed)
    flush_events()

    assert shown
    assert all(STALE not in marks for marks in shown)
    assert _marks(processed) == [DONE] * 3
