"""System load widget for controlling parallel processing load."""

import sys
from pathlib import Path

from PySide6 import QtWidgets
from PySide6.QtCore import QSettings, QSignalBlocker, Signal

from scantailor.app.ui import load_ui_widget
from scantailor.app.ui.icons import icon
from scantailor.app.ui.utils import get_cwidget
from scantailor.core.worker_pool import automatic_workers, pool_size

_UI_FOLDER = Path(__file__).parent
_SETTINGS_KEY = "settings/batch_processing_threads"


class SystemLoadWidget(QtWidgets.QWidget):
    """Widget for controlling system load during batch processing.

    A tick box chooses the automatic number of pages to run at once. Without it
    the user sets the number with a slider and its +/- buttons.

    QSettings holds the user's number, and nothing while the box is ticked.

    Signals:
        load_changed: Emitted when the load value changes.
            Args: load_value (int) - the new load value
    """

    load_changed = Signal(int)

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Initialize the system load widget.

        Args:
            parent (QtWidgets.QWidget | None): Widget that owns this one.
        """
        super().__init__(parent)

        self._max_threads = pool_size(None)

        # Restrict threads for 32-bit systems due to address space constraints
        if sys.maxsize <= 2**32:  # 32-bit system
            self._max_threads = min(self._max_threads, 2)
        self._automatic_threads = min(automatic_workers(), self._max_threads)

        # Load UI
        self.ui = load_ui_widget(_UI_FOLDER / "SystemLoadWidget.ui", self)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.ui)
        self._setup_widgets()
        self._connect_signals()
        self._load_state()

    def _setup_widgets(self) -> None:
        """Set up widget references."""
        self._automatic_box = get_cwidget(self.ui, QtWidgets.QCheckBox, "automaticBox")
        self._automatic_box.setText(
            self.tr("Automatic ({count} on this computer)").format(
                count=self._automatic_threads
            )
        )
        self._slider = get_cwidget(self.ui, QtWidgets.QSlider, "slider")
        self._minus_btn = get_cwidget(self.ui, QtWidgets.QToolButton, "minusBtn")
        self._plus_btn = get_cwidget(self.ui, QtWidgets.QToolButton, "plusBtn")
        self._value_label = get_cwidget(self.ui, QtWidgets.QLabel, "valueLabel")
        # Room for the widest count, so that the slider keeps its width.
        self._value_label.setText(self._count_text(self._max_threads))
        self._value_label.setMinimumWidth(self._value_label.sizeHint().width())

        # Configure slider
        self._slider.setMinimum(1)
        self._slider.setMaximum(self._max_threads)
        self._slider.setTracking(True)

        self._minus_btn.setIcon(icon("minus"))
        self._plus_btn.setIcon(icon("plus"))

    def _connect_signals(self) -> None:
        """Connect widget signals."""
        self._automatic_box.toggled.connect(self._on_automatic_toggled)
        self._slider.valueChanged.connect(self._on_value_changed)
        self._minus_btn.clicked.connect(self._decrease_load)
        self._plus_btn.clicked.connect(self._increase_load)

    def _on_automatic_toggled(self, automatic: bool) -> None:
        """Move to the automatic count, or let the user start from it.

        Args:
            automatic (bool): Whether the box is ticked.
        """
        if automatic:
            self._slider.setValue(self._automatic_threads)
        self._update_controls()
        self._save_state()

    def _on_value_changed(self, value: int) -> None:
        """Handle slider value change.

        Args:
            value: New slider value.
        """
        self._update_controls()
        self._save_state()
        self.load_changed.emit(value)

    def _decrease_load(self) -> None:
        """Decrease the load value by 1."""
        self._slider.setValue(self._slider.value() - 1)

    def _increase_load(self) -> None:
        """Increase the load value by 1."""
        self._slider.setValue(self._slider.value() + 1)

    def _count_text(self, threads: int) -> str:
        return f"{threads} / {self._max_threads}"

    def _update_controls(self) -> None:
        """Show the count, and enable what can change it."""
        current = self._slider.value()
        manual = not self._automatic_box.isChecked()
        self._value_label.setText(self._count_text(current))
        self._value_label.setEnabled(manual)
        self._slider.setEnabled(manual)
        self._minus_btn.setEnabled(manual and current > 1)
        self._plus_btn.setEnabled(manual and current < self._max_threads)

    def _load_state(self) -> None:
        """Show the saved choice without saving it back or announcing it."""
        saved = self._saved_load()
        with QSignalBlocker(self._automatic_box), QSignalBlocker(self._slider):
            self._automatic_box.setChecked(saved is None)
            self._slider.setValue(saved or self._automatic_threads)
        self._update_controls()

    def _saved_load(self) -> int | None:
        """Return the thread count stored in QSettings, clamped to this machine.

        Returns:
            int | None: The stored count, or None when none is stored or the
            stored value is not a number.
        """
        saved_value = QSettings().value(_SETTINGS_KEY)
        if not isinstance(saved_value, int | str):
            return None
        try:
            value = int(saved_value)
        except ValueError:
            return None
        return min(self._max_threads, max(1, value))

    def _save_state(self) -> None:
        """Save the user's thread count, or forget it for the automatic one."""
        if self._automatic_box.isChecked():
            QSettings().remove(_SETTINGS_KEY)
        else:
            QSettings().setValue(_SETTINGS_KEY, self._slider.value())

    def get_load(self) -> int:
        """Get the current load value.

        Returns:
            Current load value.
        """
        return self._slider.value()
