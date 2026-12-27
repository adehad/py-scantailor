"""The dialog that adds a plugin step to the project."""

from collections.abc import Collection, Sequence

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from scantailor.app.ui.icons import IconLabel
from scantailor.app.ui.plugin_kinds import effect
from scantailor.app.ui.theme.stylesheet import SPACE_S
from scantailor.core.plugins.registry import RegisteredPlugin
from scantailor.core.plugins.runner import RUNNABLE_KINDS

_WIDTH = 420
# Space the theme leaves above and below an entry, with its border.
_ITEM_MARGIN = 4
_SCROLL_BAR_WIDTH = 16
_MOST_HEIGHT = 360
_ID_ROLE = Qt.ItemDataRole.UserRole


class AddStepDialog(QtWidgets.QDialog):
    """Lists the enabled plugins with what each one does.

    Signals:
        plugins_requested: The user wants to add a plugin from a folder. The dialog
            has closed.
    """

    plugins_requested = QtCore.Signal()

    def __init__(
        self,
        plugins: Sequence[RegisteredPlugin],
        used: Collection[str],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Build the dialog.

        Args:
            plugins (Sequence[RegisteredPlugin]): The enabled plugins.
            used (Collection[str]): Ids of those that are a step already. Saved
                results and settings belong to an id, so none is added twice.
            parent (QtWidgets.QWidget | None): Owner of the dialog.
        """
        super().__init__(parent)
        self.setWindowTitle(self.tr("Add a plugin step"))
        self.setMinimumWidth(_WIDTH)
        self._list = QtWidgets.QListWidget(self)
        self._list.setObjectName("stepPlugins")
        self._list.setAccessibleName(self.tr("Plugins"))
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        for plugin in plugins:
            self._add_entry(plugin, plugin.id in used)
        self._list.itemSelectionChanged.connect(self._update)
        self._list.itemDoubleClicked.connect(self._on_double_click)

        nothing = QtWidgets.QLabel(self.tr("No plugin is enabled yet."), self)
        nothing.setVisible(not plugins)
        self._list.setVisible(bool(plugins))
        from_folder = QtWidgets.QPushButton(
            self.tr("Add a plugin from a folder..."), self
        )
        from_folder.setObjectName("addFromFolder")
        from_folder.setAutoDefault(False)
        from_folder.clicked.connect(self._open_plugins)
        self._buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Cancel, self
        )
        self._add_button = self._buttons.addButton(
            self.tr("Add"), QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
        )
        self._add_button.setObjectName("addStep")
        self._add_button.setDefault(True)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._list)
        layout.addWidget(nothing)
        layout.addWidget(from_folder)
        layout.addWidget(self._buttons)
        self._select_first()
        self._update()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """Size the entries, whose fonts the theme sets when the dialog is shown.

        Args:
            event (QtGui.QShowEvent): The show event.
        """
        super().showEvent(event)
        width = self._list.viewport().width() - _SCROLL_BAR_WIDTH
        heights = []
        for row in range(self._list.count()):
            item = self._list.item(row)
            entry = self._list.itemWidget(item)
            heights.append(entry.heightForWidth(width) + 2 * _ITEM_MARGIN)
            item.setSizeHint(QtCore.QSize(width, heights[-1]))
        frame = self._list.height() - self._list.viewport().height()
        self._list.setMinimumHeight(min(sum(heights) + frame, _MOST_HEIGHT))

    def plugin_id(self) -> str:
        """Return the id of the chosen plugin, or an empty text."""
        chosen = self._list.selectedItems()
        return chosen[0].data(_ID_ROLE) if chosen else ""

    def _add_entry(self, plugin: RegisteredPlugin, used: bool) -> None:
        assert plugin.manifest is not None
        kind = plugin.manifest.kind
        does = self.tr("Already a step of this project") if used else effect(kind)
        title = f"{plugin.name} {plugin.manifest.version}"
        item = QtWidgets.QListWidgetItem(self._list)
        item.setData(_ID_ROLE, plugin.id)
        warn = kind not in RUNNABLE_KINDS and not used
        spoken = self.tr("Warning: {problem}").format(problem=does) if warn else does
        item.setData(Qt.ItemDataRole.AccessibleTextRole, f"{title}, {spoken}")
        if warn or used:
            item.setFlags(Qt.ItemFlag.NoItemFlags)
        entry = _Entry(title, does, usable=not (warn or used), warn=warn)
        self._list.setItemWidget(item, entry)

    def _select_first(self) -> None:
        for row in range(self._list.count()):
            if self._list.item(row).flags() & Qt.ItemFlag.ItemIsSelectable:
                self._list.setCurrentRow(row)
                return

    def _update(self) -> None:
        self._add_button.setEnabled(bool(self.plugin_id()))

    def _on_double_click(self) -> None:
        if self.plugin_id():
            self.accept()

    def _open_plugins(self) -> None:
        self.reject()
        self.plugins_requested.emit()


class _Entry(QtWidgets.QWidget):
    """A plugin's name above what it does, with a sign when it cannot run."""

    def __init__(self, title: str, does: str, *, usable: bool, warn: bool) -> None:
        super().__init__()
        # Let the list below see the clicks.
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        name, note = QtWidgets.QLabel(title), QtWidgets.QLabel(does)
        note.setProperty("textRole", "small")
        note.setProperty("warning", warn)
        note.setWordWrap(True)
        name.setEnabled(usable)
        # The theme mutes what is off, and a warning must stay easy to read.
        note.setEnabled(usable or warn)
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(2)
        texts.addStretch()
        for label in (name, note):
            label.setTextFormat(Qt.TextFormat.PlainText)
            texts.addWidget(label)
        texts.addStretch()
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(SPACE_S, SPACE_S, SPACE_S, SPACE_S)
        layout.setSpacing(SPACE_S)
        if warn:
            layout.addWidget(IconLabel("triangle-alert", tint="warning"))
        layout.addLayout(texts, 1)
