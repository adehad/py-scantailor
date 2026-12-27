"""Progress window of a running batch."""

from collections.abc import Sequence

from PySide6 import QtCore, QtWidgets

from scantailor.app.ui.panels.batch_processing import BatchProcessingLowerPanel
from scantailor.app.ui.plugin_documents import describe_document
from scantailor.app.ui.thumbnails.model import page_label
from scantailor.core.batch import BatchResult, PageDetected, PageDone, ProgressEvent
from scantailor.core.plugins.runner import StepProgress, StepResult

# The reason why a plugin failed fits in two lines.
_WIDTH_WITH_STEPS = 400


class BatchProgressDialog(QtWidgets.QDialog):
    """Shows how far a batch is and how each page ended.

    The dialog does not stop the work itself; it asks for it through
    ``stop_requested``. Closing it while the batch runs counts as a stop request.
    Its system load control stores a page count the user chose in the settings,
    where the next batch finds it.

    Signals:
        stop_requested: The user asked to stop the batch.
        load_changed: The user chose how many pages run at once. Args: count (int).
    """

    stop_requested = QtCore.Signal()
    load_changed = QtCore.Signal(int)

    def __init__(
        self,
        total: int,
        parent: QtWidgets.QWidget | None = None,
        *,
        renders: bool = True,
    ) -> None:
        """Build the dialog.

        Args:
            total (int): Number of pages in the batch.
            parent (QtWidgets.QWidget | None): Owner of the dialog.
            renders (bool): False for a batch that stops before Output, which
                only has the detecting phase.
        """
        super().__init__(parent)
        self.setWindowTitle(self.tr("Batch processing"))
        self.setModal(False)
        self._total = total
        self._renders = renders
        self._running = True
        self._detected = 0
        self._rendered = 0
        self._rendering = False

        layout = QtWidgets.QVBoxLayout(self)
        self._status = QtWidgets.QLabel(self)
        self._status.setWordWrap(True)
        self._bar = QtWidgets.QProgressBar(self)
        self._bar.setRange(0, max(total, 1))
        self._steps: list[_StepRow] = []
        self._step_grid = QtWidgets.QGridLayout()
        self._step_grid.setColumnStretch(1, 1)
        self._results = QtWidgets.QListWidget(self)
        self._results.setWordWrap(True)
        self._panel = BatchProcessingLowerPanel(self)
        self._panel.load_changed.connect(self.load_changed)
        self._button = QtWidgets.QPushButton(self.tr("Stop"), self)
        self._button.clicked.connect(self._on_button)
        layout.addWidget(self._status)
        layout.addWidget(self._bar)
        layout.addLayout(self._step_grid)
        for widget in (self._results, self._panel, self._button):
            layout.addWidget(widget)
        self._update_status()

    @property
    def is_running(self) -> bool:
        """Whether the batch has not finished yet."""
        return self._running

    @property
    def load(self) -> int:
        """Number of pages the system load control lets run at once."""
        return self._panel.get_load()

    @property
    def beep_when_finished(self) -> bool:
        """Whether the user asked for a beep when the batch completes."""
        return self._panel.is_beep_enabled()

    @beep_when_finished.setter
    def beep_when_finished(self, enabled: bool) -> None:
        self._panel.set_beep_enabled(enabled)

    @property
    def reported(self) -> int:
        """Number of pages reported so far."""
        return self._results.count()

    @property
    def phase(self) -> str:
        """Either ``"detecting"`` or ``"rendering"``."""
        return "rendering" if self._rendering else "detecting"

    def result_lines(self) -> list[str]:
        """Return the per-page result lines in report order."""
        return [self._results.item(row).text() for row in range(self._results.count())]

    def set_total(self, listed: int) -> None:
        """Count a different number of pages, once Page Split has listed them.

        Pages already reported, which can only be failures at this point,
        stay in the total, since the bar counts them.

        Args:
            listed (int): Number of pages the later stages now process.
        """
        total = listed + self._results.count()
        self._total = total
        self._bar.setRange(0, max(total, 1))
        self._update_status()

    def add_detected(self, event: PageDetected) -> None:
        """Count a page whose geometry was measured.

        Args:
            event (PageDetected): The measured page.
        """
        self._detected += 1
        if not self._renders:
            self._bar.setValue(self._detected + self._results.count())
        elif self._detected >= self._total:
            self._rendering = True
        self._update_status()

    def add_result(self, event: ProgressEvent) -> None:
        """Record how a page ended.

        Args:
            event (ProgressEvent): The page's outcome.
        """
        name = page_label(event.page)
        if isinstance(event, PageDone):
            self._rendered += 1
            self._rendering = True
            line = f"{name}: {event.path.name}"
        else:
            line = f"{name}: {self.tr('failed')} ({event.error})"
        self._results.addItem(line)
        self._results.scrollToBottom()
        self._bar.setValue(
            self._results.count() + (0 if self._renders else self._detected)
        )
        self._update_status()

    def set_steps(self, names: Sequence[str]) -> None:
        """List the plugins that run after the last stage.

        Args:
            names (Sequence[str]): Their names, in their order.
        """
        if names:
            self.setMinimumWidth(_WIDTH_WITH_STEPS)
        for name in names:
            row = _StepRow(name, self.tr("Waiting"))
            place = self._step_grid.rowCount()
            for column, widget in enumerate((row.name, row.bar, row.status)):
                self._step_grid.addWidget(widget, place, column)
            self._steps.append(row)

    def step_lines(self) -> list[str]:
        """Return the name and status of each plugin."""
        return [f"{row.name.text()}: {row.status.text()}" for row in self._steps]

    def show_step(self, number: int, progress: StepProgress) -> None:
        """Show how far a plugin is.

        Args:
            number (int): Its place in the list, from 0.
            progress (StepProgress): How far it is.
        """
        row = self._steps[number]
        self._status.setText(self.tr("Running {plugin}").format(plugin=row.name.text()))
        if progress.starting:
            row.show(progress.done, 0, self.tr("Starting"))
            return
        if progress.writing:
            row.show(progress.done, 0, self.tr("Writing files"))
            return
        if progress.error and progress.image is not None:
            row.failed += 1
            self._add_line(
                self.tr("{plugin}: failed on {file} ({error})").format(
                    plugin=row.name.text(),
                    file=progress.image.name,
                    error=progress.error,
                )
            )
        row.show(progress.done, progress.total, self._counted(row, progress))

    def _counted(self, row: _StepRow, progress: StepProgress) -> str:
        text = f"{progress.done}/{progress.total}"
        if row.failed:
            text += self.tr(", {count} failed").format(count=row.failed)
        return text

    def _finish_step(self, row: _StepRow, result: StepResult) -> None:
        text = self.tr("{count} done").format(
            count=len(result.lines) - len(result.empty)
        )
        if result.failed:
            text += self.tr(", {count} failed").format(count=len(result.failed))
        if result.empty:
            text += self.tr(", nothing found on {count}").format(
                count=len(result.empty)
            )
        if result.cancelled:
            text = self.tr("Stopped")
        if result.problem:
            text = self.tr("Cannot run")
            self._add_line(f"{row.name.text()}: {result.problem}")
        for line in describe_document(row.name.text(), result.document):
            self._add_line(line)
        row.finish(text)

    def _add_line(self, text: str) -> None:
        self._results.addItem(text)
        self._results.scrollToBottom()

    def finish(self, result: BatchResult, steps: Sequence[StepResult] = ()) -> None:
        """Show the outcome and turn the stop button into a close button.

        Args:
            result (BatchResult): The finished batch.
            steps (Sequence[StepResult]): What the plugins did, none when they did
                not run.
        """
        self._running = False
        if self._renders and result.reused:
            summary = self.tr("Done: {written} written, {kept} kept, {failed} failed")
            summary = summary.format(
                written=len(result.written) - len(result.reused),
                kept=len(result.reused),
                failed=len(result.failed),
            )
        elif self._renders:
            summary = self.tr("Done: {written} written, {failed} failed").format(
                written=len(result.written), failed=len(result.failed)
            )
        else:
            summary = self.tr("Done: {processed} processed, {failed} failed").format(
                processed=len(result.detected), failed=len(result.failed)
            )
        if result.cancelled:
            summary += self.tr(", {count} not started").format(
                count=len(result.cancelled)
            )
        done = list(steps) or [StepResult(cancelled=True) for _ in self._steps]
        for row, outcome in zip(self._steps, done, strict=True):
            self._finish_step(row, outcome)
        self._status.setText(summary)
        self._button.setText(self.tr("Close"))
        self._button.setEnabled(True)

    def reject(self) -> None:
        """Ask for a stop while running; otherwise close."""
        if self._running:
            self._request_stop()
            return
        super().reject()

    def _on_button(self) -> None:
        if self._running:
            self._request_stop()
        else:
            self.accept()

    def _request_stop(self) -> None:
        self._button.setEnabled(False)
        self._status.setText(self.tr("Stopping..."))
        self.stop_requested.emit()

    def _update_status(self) -> None:
        if self._rendering:
            text = self.tr("Rendering {done}/{total}").format(
                done=self._rendered, total=self._total
            )
        else:
            text = self.tr("Detecting {done}/{total}").format(
                done=self._detected, total=self._total
            )
        self._status.setText(text)


class _StepRow:
    """A plugin's name, progress bar and status in the batch window."""

    def __init__(self, name: str, status: str) -> None:
        self.name = QtWidgets.QLabel(name)
        self.name.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 1)
        self.bar.setTextVisible(False)
        self.status = QtWidgets.QLabel(status)
        self.failed = 0

    def show(self, done: int, total: int, status: str) -> None:
        """Update the bar and the status; a total of 0 means it is not known."""
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.status.setText(status)

    def finish(self, status: str) -> None:
        """Show the final status and end the motion of an unknown total."""
        if self.bar.maximum() == 0:
            self.bar.setRange(0, 1)
        self.status.setText(status)
