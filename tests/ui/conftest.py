"""Shared harness for automated UI pathway tests (pytest-qt, offscreen)."""

import dataclasses
import os
import pathlib
import threading
from collections.abc import Callable, Iterator
from typing import Any

# Must be set before the first QApplication is created.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import shiboken6
from PySide6 import QtCore, QtGui, QtTest, QtWidgets
from pytestqt.qtbot import QtBot

from scantailor.app._ui import resources_rc
from scantailor.app.ui import icons, theme
from scantailor.app.ui.dialogs.project_files import ProjectFilesDialog
from scantailor.app.ui.MainWindow import MainWindowManager, SaveChoice
from scantailor.app.ui.stage_panels import StagePanels
from scantailor.app.ui.theme.tokens import LIGHT, set_active_tokens
from scantailor.app.ui.thumbnails.model import ThumbnailModel
from scantailor.core.stage_sequence import DEFAULT_ORDER, FilterStage, StageSequence
from scantailor.main import setup_qcore

PAGE_WIDTH = 600
PAGE_HEIGHT = 800
# Every text line starts at this margin and is at least this wide and tall.
FIRST_LINE_TOP = 80
LINE_LEFT = 60
LINE_PITCH = 40
BLOB_HEIGHT = 14
MIN_WORD_WIDTH = 20
# 300 dpi; the default Qt writes (about 100 dpi) would open the Fix DPI dialog.
SCAN_DOTS_PER_METER = 11811
# Bounds a wait for renders; a test that reaches it has hung, not run slowly.
RENDER_TIMEOUT_MS = 60_000


@pytest.fixture
def sixteen_processors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any machine one with 16 processors, for 8 automatic workers."""
    monkeypatch.setattr("os.cpu_count", lambda: 16)
    monkeypatch.setattr("os.process_cpu_count", lambda: 16)


def flush_events() -> None:
    """Deliver every posted event and queued signal now, without waiting."""
    QtCore.QCoreApplication.sendPostedEvents()
    QtWidgets.QApplication.processEvents()


def finish_checks(model: ThumbnailModel) -> None:
    """Run the event loop until the list has looked at the status of every page.

    Args:
        model (ThumbnailModel): The model of the list.
    """
    deadline = QtCore.QDeadlineTimer(RENDER_TIMEOUT_MS)
    while model.is_checking:
        assert not deadline.hasExpired(), "still checking after the timeout"
        flush_events()


def settle(
    window: MainWindowManager | None = None,
    *timers: QtCore.QTimer,
    timeout_ms: int = RENDER_TIMEOUT_MS,
) -> None:
    """Wait until nothing is pending, then deliver what finished.

    Pending means a render or thumbnail job of ``window`` still running, the
    window still waiting for the page it shows, a page status or output file
    still to be looked at, or one of ``timers`` active.
    Delivering results can start more work, such as thumbnails requested as
    the list paints, so the wait ends only when a round of delivery leaves
    nothing pending.

    Args:
        window (MainWindowManager | None): Window whose workers to wait for.
        *timers (QtCore.QTimer): Timers to wait out, such as a view's delayed
            full-quality redraw.
        timeout_ms (int): Longest wait in all; reaching it fails the test.
    """
    deadline = QtCore.QDeadlineTimer(timeout_ms)

    def pending() -> bool:
        if any(timer.isActive() for timer in timers):
            return True
        return window is not None and (
            window.render_pending
            or not window.renderer.wait_for_done(0)
            or not window.thumbnails.model.wait_for_idle(0)
            or window.thumbnails.model.is_checking
            or window._output_files.is_searching
        )

    while True:
        if window is not None:
            assert window.renderer.wait_for_done(deadline.remainingTime()), (
                "a render is still running"
            )
            assert window.thumbnails.model.wait_for_idle(deadline.remainingTime()), (
                "thumbnail workers still busy"
            )
        for timer in timers:
            if timer.isActive():
                QtTest.QTest.qWait(max(1, timer.remainingTime()))
        flush_events()
        if not pending():
            return
        assert not deadline.hasExpired(), "still pending after the timeout"


@pytest.fixture(scope="session", autouse=True)
def _conf_qt():
    """Session-wide Qt core and resource initialisation."""
    setup_qcore()
    resources_rc.qInitResources()
    yield
    # Explicitly release resources to keep valgrind / sanitizers happy
    if hasattr(resources_rc, "qCleanupResources"):
        resources_rc.qCleanupResources()


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: pathlib.Path) -> Iterator[pathlib.Path]:
    """Redirect QSettings to a per-test directory so user settings are never touched."""
    settings_dir = tmp_path / "qsettings"
    settings_dir.mkdir()
    previous_format = QtCore.QSettings.defaultFormat()
    previous_org = QtCore.QCoreApplication.organizationName()
    previous_app = QtCore.QCoreApplication.applicationName()

    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.Format.IniFormat)
    for scope in (
        QtCore.QSettings.Scope.UserScope,
        QtCore.QSettings.Scope.SystemScope,
    ):
        QtCore.QSettings.setPath(
            QtCore.QSettings.Format.IniFormat, scope, str(settings_dir)
        )
    QtCore.QCoreApplication.setOrganizationName(f"scantailor-test-{tmp_path.name}")
    QtCore.QCoreApplication.setApplicationName("scantailor-test")
    yield settings_dir

    QtCore.QSettings.setDefaultFormat(previous_format)
    QtCore.QCoreApplication.setOrganizationName(previous_org)
    QtCore.QCoreApplication.setApplicationName(previous_app)


def _parentless_windows() -> dict[int, QtWidgets.QWidget]:
    """Return the live top-level widgets that no other widget owns, by address.

    Popups such as menus are top-level windows too, but their parent deletes them.
    """
    windows = {}
    for widget in QtWidgets.QApplication.topLevelWidgets():
        if shiboken6.isValid(widget) and widget.parentWidget() is None:
            windows[shiboken6.getCppPointer(widget)[0]] = widget
    return windows


@pytest.fixture(autouse=True)
def no_window_outlives_its_test(qapp: QtWidgets.QApplication) -> Iterator[None]:
    """Fail a test that leaves a parentless widget alive, then delete the widget.

    A leftover window keeps its thumbnail and render workers running after the
    test's files are gone, and the cycle collector may later destroy it on a worker
    thread, which crashes Qt. The offscreen platform also hands QTest.mouseMove to
    the first exposed top-level window containing the point, so a leftover window
    swallows hovers meant for later tests.

    Args:
        qapp (QtWidgets.QApplication): Needed so widgets can be listed.
    """
    before = set(_parentless_windows())
    yield
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    leaked = []
    for address, widget in _parentless_windows().items():
        if address in before:
            widget.hide()
        else:
            leaked.append(widget)
    names = sorted(
        " ".join(filter(None, (type(widget).__name__, widget.objectName())))
        for widget in leaked
    )
    for widget in leaked:
        widget.hide()
        shiboken6.delete(widget)
    assert not names, (
        f"the test left windows alive: {', '.join(names)}; give them to "
        "qtbot.addWidget or delete them at teardown"
    )


@pytest.fixture
def host(qtbot: QtBot) -> QtWidgets.QWidget:
    """Return a top-level window to build the widgets under test in.

    Qt deletes the window's children with it at teardown, so a widget built
    with ``parent=host`` never outlives its test.

    Args:
        qtbot (QtBot): Closes and deletes the window at teardown.

    Returns:
        QtWidgets.QWidget: A hidden window whose layout has no margins.
    """
    window = QtWidgets.QWidget()
    QtWidgets.QVBoxLayout(window).setContentsMargins(0, 0, 0, 0)
    qtbot.addWidget(window)
    return window


@pytest.fixture(autouse=True)
def no_translation_outlives_its_test(
    qapp: QtWidgets.QApplication,
) -> Iterator[None]:
    """Uninstall translators a test installed, such as by accepting a new language.

    A translator left on the shared application would show later tests on the same
    worker translated text where they look for English.
    """
    yield
    for translator in qapp.findChildren(QtCore.QTranslator):
        qapp.removeTranslator(translator)
        translator.setParent(None)


@pytest.fixture(autouse=True)
def no_theme_outlives_its_test(
    qapp: QtWidgets.QApplication, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Take the theme off the application again, such as after the settings window.

    A theme left on would restyle the widgets of later tests on the same worker,
    and a test of applying it would find it already there.
    """
    monkeypatch.delenv(theme.THEME_ENV_VAR, raising=False)
    style, palette, font = qapp.style().name(), qapp.palette(), qapp.font()
    yield
    controller = qapp.findChild(QtCore.QObject, "scantailorThemeController")
    if controller is None:
        return
    shiboken6.delete(controller)
    qapp.setStyleSheet("")
    qapp.setStyle(style)
    qapp.setPalette(palette)
    qapp.setFont(font)
    set_active_tokens(LIGHT)
    icons.set_semantic_colors(theme.semantic_colors(LIGHT))


@pytest.fixture(autouse=True)
def cursor_starts_in_the_screen_corner(qapp: QtWidgets.QApplication) -> None:
    """Park the platform cursor where no test points it before each test.

    QTest.mouseMove sets the platform cursor, and Qt drops a set to the point the
    cursor is already at, so no move event reaches the widget. The cursor keeps its
    place across the tests of a worker: a test that moves to the point an earlier
    test left it at would never see its hover.

    Args:
        qapp (QtWidgets.QApplication): Needed so a screen exists.
    """
    screen = qapp.primaryScreen()
    QtGui.QCursor.setPos(screen, screen.geometry().bottomRight())


@pytest.fixture
def main_window(
    qtbot: QtBot, isolated_settings: pathlib.Path
) -> Iterator[MainWindowManager]:
    """Construct, show and activate the main window; close it on teardown."""
    manager = MainWindowManager()

    def discard_changes(_widget: QtWidgets.QWidget) -> None:
        # Closing a modified project would otherwise block on the save prompt.
        manager.modified = False

    qtbot.addWidget(manager.ui, before_close_func=discard_changes)
    manager.ui.show()
    qtbot.wait_active(manager.ui)
    yield manager
    if shiboken6.isValid(manager.ui):
        discard_changes(manager.ui)
        # Closing a parent leaves its visible child dialogs (batch progress,
        # about) showing.
        for dialog in manager.ui.findChildren(QtWidgets.QDialog):
            dialog.close()
        manager.ui.close()
        # Deleting the window joins its thumbnail and render pools, so no worker
        # still reads the test's files once its other fixtures tear down.
        shiboken6.delete(manager.ui)


@pytest.fixture
def make_stage_panels(
    qapp: QtWidgets.QApplication,
) -> Iterator[Callable[[FilterStage, StageSequence], StagePanels]]:
    """Return a function that builds stage panels deleted at teardown.

    The panels go before their widgets: deleting them joins their source
    decoding pool.

    Args:
        qapp (QtWidgets.QApplication): Needed before any widget is built.
    """
    made: list[StagePanels] = []

    def make(stage: FilterStage, sequence: StageSequence) -> StagePanels:
        panels = StagePanels(stage, sequence, order=DEFAULT_ORDER)
        made.append(panels)
        return panels

    yield make
    for panels in made:
        for qobject in (panels, panels.view, panels.options):
            if shiboken6.isValid(qobject):
                shiboken6.delete(qobject)


@pytest.fixture
def wait_for_thumbnails() -> Callable[[MainWindowManager], None]:
    """Return a function that waits until the thumbnail workers are done.

    Workers store auto-detected parameters for pages other than the current
    one, so a test that reads or counts parameters or renders must wait for
    them first. Their results are delivered through the event loop, which the
    function also drains.
    """

    def wait(window: MainWindowManager, timeout_ms: int = 60_000) -> None:
        assert window.thumbnails.model.wait_for_idle(timeout_ms), (
            "thumbnail workers still busy"
        )
        QtWidgets.QApplication.processEvents()

    return wait


@pytest.fixture
def hold_measuring(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[MainWindowManager, str], None]:
    """Return a function that renders the current page and holds it at Margins.

    The render stops where it stores the size it measured, and goes on when the
    window waits for renders. The function takes the window, which shows Margins, and
    what renders, "page view" or "thumbnails".
    """

    def hold(window: MainWindowManager, worker: str) -> None:
        of_window = window.stages.page_layout_filter.settings
        layout = type(of_window)
        store = layout.update_content_size_and_get_aggregate
        arrived, may_store = threading.Event(), threading.Event()

        def held(settings: Any, *args: Any, **kwargs: Any) -> Any:
            # The window checks page statuses on copies, in the thread that releases.
            if settings is of_window:
                arrived.set()
                assert may_store.wait(RENDER_TIMEOUT_MS / 1000)
            return store(settings, *args, **kwargs)

        def release_before(owner: QtCore.QObject, name: str) -> None:
            wait = getattr(owner, name)
            monkeypatch.setattr(
                owner, name, lambda *args: may_store.set() or wait(*args)
            )

        monkeypatch.setattr(layout, "update_content_size_and_get_aggregate", held)
        model = window.thumbnails.model
        if worker == "page view":
            release_before(window.renderer, "wait_for_done")
            window._request_render()
        else:
            release_before(model, "stop_renders")
            release_before(model, "wait_for_idle")
            window._invalidate_thumbnails()
            row = model.index(model.row_of(window.current_page))
            model.data(row, QtCore.Qt.ItemDataRole.DecorationRole)
        assert arrived.wait(RENDER_TIMEOUT_MS / 1000)

    return hold


@dataclasses.dataclass
class PageImages:
    """Synthetic scanned pages written to disk."""

    directory: pathlib.Path
    paths: list[pathlib.Path]
    ink_point: tuple[int, int]
    """(x, y) of a pixel that is dark on every page."""


def _draw_text_like_blobs(rng: np.random.Generator) -> np.ndarray:
    page = np.full((PAGE_HEIGHT, PAGE_WIDTH, 3), 255, dtype=np.uint8)
    for line_top in range(FIRST_LINE_TOP, PAGE_HEIGHT - 80, LINE_PITCH):
        x = LINE_LEFT
        while x < PAGE_WIDTH - 60:
            word_width = int(rng.integers(MIN_WORD_WIDTH, 80))
            page[
                line_top : line_top + BLOB_HEIGHT,
                x : min(x + word_width, PAGE_WIDTH - 60),
            ] = 30
            x += word_width + 12
    return page


@pytest.fixture
def page_images(tmp_path: pathlib.Path) -> PageImages:
    """Write three 600x800 PNG pages with text-like dark blobs into tmp_path."""
    directory = tmp_path / "scans"
    directory.mkdir()
    paths = []
    for index in range(3):
        rng = np.random.default_rng(seed=index)
        pixels = np.ascontiguousarray(_draw_text_like_blobs(rng))
        image = QtGui.QImage(
            pixels.data,
            PAGE_WIDTH,
            PAGE_HEIGHT,
            3 * PAGE_WIDTH,
            QtGui.QImage.Format.Format_RGB888,
        )
        path = directory / f"page_{index + 1:03d}.png"
        image.setDotsPerMeterX(SCAN_DOTS_PER_METER)
        image.setDotsPerMeterY(SCAN_DOTS_PER_METER)
        assert image.save(str(path)), f"could not write {path}"
        paths.append(path)
    ink_point = (
        LINE_LEFT + MIN_WORD_WIDTH // 2,
        FIRST_LINE_TOP + BLOB_HEIGHT // 2,
    )
    return PageImages(directory=directory, paths=paths, ink_point=ink_point)


@dataclasses.dataclass
class FileDialogStub:
    """Programmable replacement for static QFileDialog calls."""

    open_file: str = ""
    save_file: str = ""
    directory: str = ""
    calls: list[tuple[str, tuple, dict]] = dataclasses.field(default_factory=list)


@pytest.fixture
def file_dialogs(monkeypatch: pytest.MonkeyPatch) -> FileDialogStub:
    """Stub static QFileDialog getters so no native/modal dialog opens."""
    stub = FileDialogStub()

    def get_open_file_name(*args, **kwargs):
        stub.calls.append(("getOpenFileName", args, kwargs))
        return stub.open_file, ""

    def get_save_file_name(*args, **kwargs):
        stub.calls.append(("getSaveFileName", args, kwargs))
        return stub.save_file, ""

    def get_existing_directory(*args, **kwargs):
        stub.calls.append(("getExistingDirectory", args, kwargs))
        return stub.directory

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", get_open_file_name)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", get_save_file_name)
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getExistingDirectory", get_existing_directory
    )
    return stub


class ModalResponder:
    """Answers modal dialogs from the event loop and fails when none appears.

    The callback runs while the modal dialog is blocking in exec(), so it works
    for dialogs and QMessageBox instances alike. A response that finds no modal
    within its timeout, or is still waiting when the test ends, is recorded in
    ``unanswered`` and fails the test at teardown.
    """

    def __init__(self) -> None:
        self.unanswered = 0
        self._pending = 0
        self._cancelled = False

    def __call__(self, accept: bool = True, timeout_ms: int = 5000) -> None:
        """Schedule a response to the next modal dialog.

        Args:
            accept: Accept the dialog; otherwise reject it.
            timeout_ms: How long to wait for a modal dialog to appear.
        """
        deadline = QtCore.QDeadlineTimer(timeout_ms)
        self._pending += 1

        def poll() -> None:
            if self._cancelled:
                return
            modal = QtWidgets.QApplication.activeModalWidget()
            if isinstance(modal, QtWidgets.QDialog):
                self._pending -= 1
                if accept:
                    modal.accept()
                else:
                    modal.reject()
            elif deadline.hasExpired():
                self._pending -= 1
                self.unanswered += 1
            else:
                QtCore.QTimer.singleShot(10, poll)

        QtCore.QTimer.singleShot(10, poll)

    def finish(self) -> int:
        """Stop waiting and return how many responses never met a modal dialog."""
        self._cancelled = True
        self.unanswered += self._pending
        self._pending = 0
        return self.unanswered

    def forget_unanswered(self) -> None:
        """Accept that scheduled responses found no modal, so teardown passes."""
        self.unanswered = 0


@pytest.fixture
def respond_to_modal(qtbot: QtBot) -> Iterator[ModalResponder]:
    """Return a function that schedules a response to the next modal dialog."""
    responder = ModalResponder()
    yield responder
    unanswered = responder.finish()
    assert unanswered == 0, (
        f"{unanswered} scheduled modal response(s) never met a modal dialog"
    )


@dataclasses.dataclass
class DialogFactory:
    """Project files dialog factory that records the dialogs it created."""

    input_dir: pathlib.Path
    names: list[str]
    output_dir: pathlib.Path | None = None
    created: list[ProjectFilesDialog] = dataclasses.field(default_factory=list)

    def __call__(self, parent: QtWidgets.QWidget) -> ProjectFilesDialog:
        dialog = ProjectFilesDialog(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            project_files=self.names,
            parent=parent,
        )
        self.created.append(dialog)
        return dialog


@pytest.fixture
def dialog_factory(page_images: PageImages, tmp_path: pathlib.Path) -> DialogFactory:
    """Factory choosing all synthetic page images, with an output dir in tmp_path."""
    return DialogFactory(
        input_dir=page_images.directory,
        names=[path.name for path in page_images.paths],
        output_dir=tmp_path / "out",
    )


@pytest.fixture
def project_window(
    main_window: MainWindowManager,
    dialog_factory: DialogFactory,
    respond_to_modal: Callable[..., None],
) -> MainWindowManager:
    """Main window with a new, unsaved project holding the three synthetic pages."""
    main_window.project_files_dialog_factory = dialog_factory
    respond_to_modal(accept=True)
    main_window.actionNewProject.trigger()
    assert main_window.project is not None
    # Windows will not move or delete a scan a worker still holds open.
    settle(main_window)
    return main_window


@dataclasses.dataclass
class SavePromptScript:
    """Scripted answers for the unsaved-changes prompt."""

    answers: list[SaveChoice] = dataclasses.field(default_factory=list)
    prompts: int = 0

    def __call__(self) -> SaveChoice:
        self.prompts += 1
        return self.answers.pop(0)


@pytest.fixture
def save_prompt(main_window: MainWindowManager) -> SavePromptScript:
    """Replace the unsaved-changes prompt with a scripted one."""
    script = SavePromptScript()
    main_window.save_prompt = script
    return script
