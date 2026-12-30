"""Looks at a project's output files and scans without holding up the window."""

import threading
from collections.abc import Mapping

from PySide6.QtCore import QCoreApplication, QObject, Qt, Signal
from PySide6.QtGui import QGuiApplication

from scantailor.app.ui.page_renderer import WrittenOutput
from scantailor.core.models import PageId
from scantailor.core.output_reuse import FilesOnDisk, find_files


class _Search(QObject):
    """One search, which outlives its reader when a drive does not answer."""

    done = Signal(object, object)
    """The search ended. Carries itself and the files by page."""

    def __init__(self, written: WrittenOutput) -> None:
        super().__init__()
        self._written = written
        self.dropped = threading.Event()
        """Set when nobody wants the answer any more."""

    def run(self) -> None:
        """Search on the thread this is called on."""
        written = self._written
        found = find_files(written.records, written.directory, self.dropped.is_set)
        self.done.emit(self, found)


class OutputFilesReader(QObject):
    """Keeps what was last seen of the files that batches wrote.

    Args:
        parent (QObject): Parent object.
    """

    changed = Signal()
    """:attr:`found` has another answer."""
    may_have_changed = Signal()
    """The user is back from another program, such as a file manager."""

    def __init__(self, parent: QObject) -> None:
        """Start without having seen any file."""
        super().__init__(parent)
        self.found: Mapping[PageId, FilesOnDisk] = {}
        """The files of every page as last seen."""
        self._search: _Search | None = None
        self._next: WrittenOutput | None = None
        application = QCoreApplication.instance()
        if isinstance(application, QGuiApplication):
            application.applicationStateChanged.connect(self._on_state_changed)

    @property
    def is_searching(self) -> bool:
        """Whether an answer is still to come."""
        return self._search is not None

    def ask(self, written: WrittenOutput) -> None:
        """Look at the files, after the search under way if there is one.

        Args:
            written (WrittenOutput): The files; the last ones asked for count.
        """
        if not written.records:
            self.forget()
            return
        if self._search is not None:
            self._next = written
            return
        self._search = _Search(written)
        self._search.done.connect(self._on_done)
        # A pool would wait for a drive that does not answer when the window closes.
        threading.Thread(target=self._search.run, daemon=True).start()

    def drop(self) -> None:
        """Ignore the answer that is still to come."""
        self._next = None
        if self._search is not None:
            self._search.dropped.set()

    def forget(self) -> None:
        """Drop everything, as for another project or output folder."""
        self.drop()
        self.found = {}

    def _on_state_changed(self, state: Qt.ApplicationState) -> None:
        if state == Qt.ApplicationState.ApplicationActive:
            self.may_have_changed.emit()

    def _on_done(self, search: _Search, found: dict[PageId, FilesOnDisk]) -> None:
        self._search = None
        if not search.dropped.is_set() and found != self.found:
            self.found = found
            self.changed.emit()
        if self._next is not None:
            written, self._next = self._next, None
            self.ask(written)
