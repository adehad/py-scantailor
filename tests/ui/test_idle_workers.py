"""Keeping a batch's worker processes for the next batch, and ending them."""

import multiprocessing
import os
from pathlib import Path
from typing import Any

import pytest
from PySide6 import QtCore
from pytestqt.qtbot import QtBot

from scantailor.app.ui import batch_runner
from scantailor.app.ui.batch_runner import IDLE_SECONDS, BatchRunner
from scantailor.app.ui.dialogs import project_files
from scantailor.app.ui.MainWindow import MainWindowManager
from scantailor.core.batch import BatchResult
from scantailor.core.pipeline import DEFAULT_STAGES
from scantailor.core.settings import ApplicationSettings
from scantailor.core.stage_sequence import StageSequence
from scantailor.core.worker_pool import spawn_pool


class _Pool:
    """A pool with no processes that notes its size and how it was shut down."""

    def __init__(self, workers: int) -> None:
        self.workers = workers
        self.waited: bool | None = None

    def submit(self, *_args: object) -> Any:
        return self

    def result(self) -> None:
        return None

    def shutdown(self, wait: bool = True) -> None:
        self.waited = wait


class _Bench:
    """A batch runner whose batches only note the pool they were given.

    Attributes:
        runner (BatchRunner): The runner.
        used (list[_Pool]): The pool of each batch, in order.
        max_workers (int | None): The worker count the last batch was given.
        room (bool): Whether memory allows idle workers.
        now (float): The time in seconds.
        during_batch (Callable[[], None]): Called on the batch thread.
    """

    def __init__(self, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
        self._qtbot = qtbot
        self.runner = BatchRunner()
        self.used: list[_Pool] = []
        self.max_workers: int | None = None
        self.room = True
        self.now = 0.0
        self.during_batch = lambda: None
        monkeypatch.setattr(batch_runner, "spawn_pool", _Pool)
        monkeypatch.setattr(batch_runner, "room_for_idle_workers", lambda: self.room)
        monkeypatch.setattr(batch_runner, "run_batch", self._run_batch)
        monkeypatch.setattr(batch_runner, "monotonic", lambda: self.now)

    def _run_batch(
        self, *_args: object, executor: Any, max_workers: int, **_kwargs: object
    ) -> Any:
        self.used.append(executor)
        self.max_workers = max_workers
        self.during_batch()
        return BatchResult()

    def batch(self) -> _Pool:
        """Run a batch to its end and return its pool."""
        self.runner.start(StageSequence(), [], Path(), stage_list=DEFAULT_STAGES)
        self._qtbot.waitUntil(lambda: not self.runner.is_running, timeout=10_000)
        return self.used[-1]

    def time_out(self, seconds: float = 0) -> None:
        """Let the idle timer run out once, ``seconds`` later."""
        timer = self.runner.findChild(QtCore.QTimer)
        assert timer is not None and timer.isActive()
        self.now += seconds
        timer.timeout.emit()


@pytest.fixture
def bench(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> _Bench:
    """A batch runner that starts no processes."""
    return _Bench(qtbot, monkeypatch)


def _turn_off(_bench: _Bench) -> None:
    ApplicationSettings.get_instance().keep_batch_workers = False


def _fill_memory(bench: _Bench) -> None:
    bench.room = False


def _fail(_bench: _Bench) -> None:
    raise ValueError


def test_the_next_batch_runs_on_the_workers_of_the_last_one(bench):
    first = bench.batch()
    bench.time_out(IDLE_SECONDS - 1)

    second = bench.batch()
    # The idle time starts anew after every batch.
    bench.time_out(IDLE_SECONDS - 1)

    assert second is first
    assert first.waited is None


@pytest.mark.usefixtures("sixteen_processors")
def test_a_batch_has_workers_for_a_choice_above_the_automatic_number(bench):
    pool = bench.batch()

    assert pool.workers == bench.max_workers == 16


@pytest.mark.parametrize("change", [_turn_off, _fill_memory, _fail])
def test_workers_end_with_a_batch_that_leaves_no_reason_to_keep_them(bench, change):
    bench.during_batch = lambda: change(bench)

    assert bench.batch().waited is True


def test_workers_end_when_the_option_is_turned_off_as_the_batch_ends(
    bench, monkeypatch
):
    def turn_off_after_the_option_was_read():
        _turn_off(bench)
        return True

    monkeypatch.setattr(
        batch_runner, "room_for_idle_workers", turn_off_after_the_option_was_read
    )

    assert bench.batch().waited is False


@pytest.mark.parametrize(
    "end",
    [
        pytest.param(lambda bench: bench.time_out(IDLE_SECONDS), id="idle time over"),
        pytest.param(
            lambda bench: (_fill_memory(bench), bench.time_out()), id="memory short"
        ),
    ],
)
def test_idle_workers_end_without_holding_up_the_window(bench, end):
    first = bench.batch()

    end(bench)

    assert first.waited is False
    assert bench.batch() is not first


@pytest.mark.parametrize(
    "act",
    [
        pytest.param(lambda window: window.closeProject(), id="project closed"),
        pytest.param(
            lambda window: window._run_pdf_job("", lambda *_: None, lambda _: None),
            id="PDF job started",
        ),
        pytest.param(
            lambda window: window._default_project_files_dialog(window.ui).extract_pdf(
                Path("missing.pdf")
            ),
            id="PDF added to the project",
        ),
        pytest.param(
            lambda window: (_turn_off(window), window.openSettingsDialog()),
            id="option turned off",
        ),
    ],
)
def test_the_window_ends_idle_workers(
    main_window: MainWindowManager, bench, act, monkeypatch, project_window
):
    pool = bench.batch()
    main_window.batch_runner._idle_pool = pool
    main_window.modified = False
    monkeypatch.setattr(
        main_window, "_run_dialog", lambda dialog: dialog.settings_changed.emit()
    )
    monkeypatch.setattr(project_files, "extract_pdf_pages", lambda *_: None)

    act(main_window)

    assert pool.waited is False
    main_window.pdf_job.wait()


@pytest.mark.slow
def test_a_batch_gets_new_workers_when_an_idle_one_was_killed():
    idle = spawn_pool(1)
    pid = idle.submit(os.getpid).result()
    worker = next(p for p in multiprocessing.active_children() if p.pid == pid)
    worker.kill()
    worker.join()

    with batch_runner._working_pool(idle, 1) as pool:
        assert pool is not idle
        assert pool.submit(os.getpid).result() != pid
