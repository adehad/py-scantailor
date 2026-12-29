"""Fix DPI dialog for images whose resolution is undefined or doubtful."""

from pathlib import Path
from typing import ClassVar, cast

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtGui import QIntValidator

from scantailor.app.ui import embed_ui, load_ui_widget
from scantailor.app.ui.utils import get_cwidget
from scantailor.core.models import Dpi, ImageId
from scantailor.core.project import DpiStatus, ImageInfo, ImageMetadata

_UI_FOLDER = Path(__file__).parent
_ROW_INDEX_ROLE = Qt.ItemDataRole.UserRole


_DPI_WARNINGS: dict[DpiStatus, str] = {
    DpiStatus.TOO_LARGE: cast(
        str,
        QtCore.QT_TRANSLATE_NOOP(
            "FixDpiDialog", "DPI is too large and most likely wrong."
        ),
    ),
    DpiStatus.TOO_SMALL: cast(
        str,
        QtCore.QT_TRANSLATE_NOOP(
            "FixDpiDialog",
            "DPI is too small. Even if it's correct, you are not going to get "
            "acceptable results with it.",
        ),
    ),
    DpiStatus.TOO_SMALL_FOR_PIXEL_SIZE: cast(
        str,
        QtCore.QT_TRANSLATE_NOOP(
            "FixDpiDialog",
            "DPI is too small for this pixel size. Such combination would probably "
            "lead to out of memory errors.",
        ),
    ),
}
_DPI_FIELD_MAX_LENGTH = 4
"""Digits of the longest DPI the fields take."""


def _worst_status(statuses: list[DpiStatus]) -> DpiStatus:
    """Pick the status to show for several images: the first one that is not OK."""
    return next((status for status in statuses if status != DpiStatus.OK), DpiStatus.OK)


def _size_text(metadata: ImageMetadata) -> str:
    """Format the page size the DPI gives, empty when the DPI is undefined."""
    size = metadata.size_mm()
    return f"{size[0]:.0f} x {size[1]:.0f} mm" if size else ""


def _file_label(info: ImageInfo) -> str:
    """Name shown for an image; multi-page files list the page number too."""
    name = info.id.file_path.name
    return f"{name} [{info.id.page}]" if info.id.page else name


class FixDpiDialog(QtWidgets.QDialog):
    """Dialog for correcting the DPI of images.

    The first tab lists images whose DPI is undefined or makes the page oversized,
    the second all images. Other doubtful values are accepted and flagged in the
    fields. OK stays disabled until no image needs fixing; ticking the box that
    keeps large sizes settles the oversized ones.
    """

    DPI_PRESETS: ClassVar[list[tuple[str, int, int]]] = [
        ("Custom", 0, 0),
        ("300", 300, 300),
        ("400", 400, 400),
        ("600", 600, 600),
        ("1200", 1200, 1200),
    ]

    def __init__(
        self,
        images: list[ImageInfo],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Initialize the dialog.

        Args:
            images (list[ImageInfo]): Images to list, in display order.
            parent (QtWidgets.QWidget | None): Parent widget.
        """
        super().__init__(parent)
        self._images = list(images)
        self._effective = [info.metadata for info in self._images]
        self._initial_text: tuple[str, str] = ("", "")

        self.ui = load_ui_widget(_UI_FOLDER / "FixDpiDialog.ui", self)
        embed_ui(self, self.ui)
        self._setup_widgets()
        self._populate_views()
        self._connect_signals()
        self._prefill_from_selection()

    def _setup_widgets(self) -> None:
        """Look up the form's widgets and configure them."""
        self._tab_widget = get_cwidget(self.ui, QtWidgets.QTabWidget, "tabWidget")
        self._undefined_view = get_cwidget(
            self.ui, QtWidgets.QTreeView, "undefinedDpiView"
        )
        self._all_pages_view = get_cwidget(self.ui, QtWidgets.QTreeView, "allPagesView")
        self._dpi_combo = get_cwidget(self.ui, QtWidgets.QComboBox, "dpiCombo")
        self._x_dpi = get_cwidget(self.ui, QtWidgets.QLineEdit, "xDpi")
        self._y_dpi = get_cwidget(self.ui, QtWidgets.QLineEdit, "yDpi")
        self._apply_btn = get_cwidget(self.ui, QtWidgets.QPushButton, "applyBtn")
        self._keep_large_sizes = get_cwidget(
            self.ui, QtWidgets.QCheckBox, "keepLargeSizes"
        )
        self._button_box = get_cwidget(self.ui, QtWidgets.QDialogButtonBox, "buttonBox")

        self._dpi_combo.clear()
        for name, _, _ in self.DPI_PRESETS:
            self._dpi_combo.addItem(name)
        for field in (self._x_dpi, self._y_dpi):
            field.setMaxLength(_DPI_FIELD_MAX_LENGTH)
            field.setValidator(QIntValidator(field))
        self._normal_palette = self._x_dpi.palette()
        self._error_palette = QtGui.QPalette(self._normal_palette)
        self._error_palette.setColor(
            QtGui.QPalette.ColorRole.Text, QtGui.QColor(Qt.GlobalColor.red)
        )

    def _populate_views(self) -> None:
        """Fill both tree views from the images."""
        self._undefined_model = QtGui.QStandardItemModel(self)
        self._all_model = QtGui.QStandardItemModel(self)
        for model in (self._undefined_model, self._all_model):
            model.setHorizontalHeaderLabels(
                [self.tr("File"), self.tr("DPI"), self.tr("Page size")]
            )
        self._undefined_view.setModel(self._undefined_model)
        self._all_pages_view.setModel(self._all_model)

        for row, info in enumerate(self._images):
            self._all_model.appendRow(self._make_row(row, info))
            if info.metadata.needs_dpi_check():
                self._undefined_model.appendRow(self._make_row(row, info))
        self._refresh_cells()

        for view in (self._undefined_view, self._all_pages_view):
            view.setSelectionMode(
                QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
            )
            view.setRootIsDecorated(False)
            view.header().setStretchLastSection(True)
            view.resizeColumnToContents(0)

    def _make_row(self, index: int, info: ImageInfo) -> list[QtGui.QStandardItem]:
        """Build the model row of one image.

        Args:
            index (int): Position of the image in the dialog's image list.
            info (ImageInfo): The image.

        Returns:
            list[QtGui.QStandardItem]: The name cell and the empty DPI and size
                cells.
        """
        name_item = QtGui.QStandardItem(_file_label(info))
        name_item.setData(index, _ROW_INDEX_ROLE)
        name_item.setToolTip(str(info.id.file_path))
        name_item.setEditable(False)
        dpi_item, size_item = QtGui.QStandardItem(), QtGui.QStandardItem()
        for item in (dpi_item, size_item):
            item.setEditable(False)
        return [name_item, dpi_item, size_item]

    def _connect_signals(self) -> None:
        """Connect widget signals."""
        self._button_box.accepted.connect(self.accept)
        self._button_box.rejected.connect(self.reject)
        for view in (self._undefined_view, self._all_pages_view):
            view.selectionModel().selectionChanged.connect(self._prefill_from_selection)
        self._tab_widget.currentChanged.connect(self._prefill_from_selection)
        self._dpi_combo.currentIndexChanged.connect(self._on_dpi_preset_changed)
        self._x_dpi.textChanged.connect(self._on_dpi_text_changed)
        self._y_dpi.textChanged.connect(self._on_dpi_text_changed)
        self._apply_btn.clicked.connect(self._apply_dpi)
        self._keep_large_sizes.toggled.connect(self._refresh_cells)
        self._keep_large_sizes.toggled.connect(self._update_controls)

    def _current_view(self) -> QtWidgets.QTreeView:
        """Return the tree view of the visible tab."""
        if self._tab_widget.currentIndex() == 0:
            return self._undefined_view
        return self._all_pages_view

    def _selected_image_indexes(self) -> list[int]:
        """Return the image list positions selected in the visible tab."""
        view = self._current_view()
        model = view.model()
        return [
            model.data(model.index(index.row(), 0), _ROW_INDEX_ROLE)
            for index in view.selectionModel().selectedRows()
        ]

    def _entered_dpi(self) -> Dpi | None:
        """Return the DPI typed into the fields, or None if incomplete or negative."""
        try:
            horizontal, vertical = int(self._x_dpi.text()), int(self._y_dpi.text())
        except ValueError:
            return None
        if horizontal < 0 or vertical < 0:
            return None
        return Dpi(horizontal=horizontal, vertical=vertical)

    def _prefill_from_selection(self) -> None:
        """Show the DPI the selected images share; clear the fields if they differ."""
        selected = self._selected_image_indexes()
        shared = {
            (self._effective[i].dpi.horizontal, self._effective[i].dpi.vertical)
            for i in selected
        }
        horizontal, vertical = shared.pop() if len(shared) == 1 else (0, 0)
        if Dpi(horizontal=horizontal, vertical=vertical).is_null():
            self._initial_text = ("", "")
        else:
            self._initial_text = (str(horizontal), str(vertical))
        with QtCore.QSignalBlocker(self._x_dpi), QtCore.QSignalBlocker(self._y_dpi):
            self._x_dpi.setText(self._initial_text[0])
            self._y_dpi.setText(self._initial_text[1])
        self._on_dpi_text_changed()

    def _update_controls(self) -> None:
        """Enable the DPI controls and the buttons to match the current state."""
        selected = self._selected_image_indexes()
        for widget in (self._dpi_combo, self._x_dpi, self._y_dpi):
            widget.setEnabled(bool(selected))
        entered = self._entered_dpi()
        self._decorate_dpi_fields(selected, entered)
        unchanged = (self._x_dpi.text(), self._y_dpi.text()) == self._initial_text
        self._apply_btn.setEnabled(
            bool(selected)
            and not unchanged
            and entered is not None
            and all(self._effective[i].with_dpi(entered).is_dpi_ok() for i in selected)
        )
        self._keep_large_sizes.setVisible(
            any(self._is_unconfirmed(metadata) for metadata in self._effective)
        )
        ok_button = self._button_box.button(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
        )
        if ok_button is not None:
            ok_button.setEnabled(not self.images_needing_fix())

    def _on_dpi_text_changed(self) -> None:
        """Keep the preset box in step with the typed values."""
        entered = self._entered_dpi()
        preset = 0
        if entered is not None:
            for row, (_, horizontal, vertical) in enumerate(self.DPI_PRESETS):
                if row and (horizontal, vertical) == (
                    entered.horizontal,
                    entered.vertical,
                ):
                    preset = row
        with QtCore.QSignalBlocker(self._dpi_combo):
            self._dpi_combo.setCurrentIndex(preset)
        self._update_controls()

    def _decorate_dpi_fields(self, selected: list[int], entered: Dpi | None) -> None:
        """Mark a field red and explain why when its value is doubtful.

        Args:
            selected (list[int]): Selected image positions.
            entered (Dpi | None): The typed DPI, or None while incomplete.
        """
        if entered is None or not selected:
            for field in (self._x_dpi, self._y_dpi):
                self._decorate(field, DpiStatus.UNDEFINED)
            return
        metadata = [self._effective[i].with_dpi(entered) for i in selected]
        self._decorate(
            self._x_dpi, _worst_status([m.horizontal_dpi_status() for m in metadata])
        )
        self._decorate(
            self._y_dpi, _worst_status([m.vertical_dpi_status() for m in metadata])
        )

    def _decorate(self, field: QtWidgets.QLineEdit, status: DpiStatus) -> None:
        """Colour ``field`` and set its tooltip for ``status``."""
        field.setPalette(
            self._normal_palette if status == DpiStatus.OK else self._error_palette
        )
        field.setToolTip(
            self.tr(_DPI_WARNINGS[status]) if status in _DPI_WARNINGS else ""
        )

    def _on_dpi_preset_changed(self, index: int) -> None:
        """Copy a preset's values into the DPI fields."""
        if not 0 <= index < len(self.DPI_PRESETS):
            return
        _, horizontal, vertical = self.DPI_PRESETS[index]
        if horizontal > 0:
            self._x_dpi.setText(str(horizontal))
            self._y_dpi.setText(str(vertical))

    def _apply_dpi(self) -> None:
        """Give the selected images the DPI typed into the fields."""
        entered = self._entered_dpi()
        selected = self._selected_image_indexes()
        if entered is None or not selected:
            return
        for index in selected:
            self._effective[index] = self._images[index].metadata.with_dpi(entered)
        if any(self._is_unconfirmed(self._effective[i]) for i in selected):
            # The tick was given for the sizes shown before, not for this one.
            self._keep_large_sizes.setChecked(False)
        self._refresh_cells()
        self._prefill_from_selection()

    @staticmethod
    def _is_unconfirmed(metadata: ImageMetadata) -> bool:
        """Whether the page is oversized and nobody has said it really is."""
        return metadata.is_oversized() and not metadata.size_confirmed

    def _dpi_text(self, dpi: Dpi) -> str:
        """Format a DPI for display, with a placeholder when it is undefined."""
        if dpi.is_null():
            return self.tr("Undefined")
        if dpi.horizontal == dpi.vertical:
            return str(dpi.horizontal)
        return f"{dpi.horizontal}x{dpi.vertical}"

    def _refresh_cells(self) -> None:
        """Show the current DPI and page size of every row in both views."""
        chosen = self._chosen()
        for model in (self._undefined_model, self._all_model):
            for row in range(model.rowCount()):
                metadata = chosen[model.item(row, 0).data(_ROW_INDEX_ROLE)]
                model.item(row, 1).setText(self._dpi_text(metadata.dpi))
                size_item = model.item(row, 2)
                size_item.setText(_size_text(metadata))
                size_item.setData(
                    QtGui.QBrush(Qt.GlobalColor.red)
                    if self._is_unconfirmed(metadata)
                    else None,
                    Qt.ItemDataRole.ForegroundRole,
                )

    def images_needing_fix(self) -> list[ImageId]:
        """Return the images whose DPI is undefined or whose size is unconfirmed."""
        return [
            info.id
            for info, metadata in zip(self._images, self._chosen(), strict=True)
            if metadata.needs_dpi_check()
        ]

    def _chosen(self) -> list[ImageMetadata]:
        """Return each image's metadata as the controls now stand."""
        if not self._keep_large_sizes.isChecked():
            return self._effective
        return [
            metadata.model_copy(update={"size_confirmed": True})
            if self._is_unconfirmed(metadata)
            else metadata
            for metadata in self._effective
        ]

    def get_changes(self) -> dict[ImageId, ImageMetadata]:
        """Return the metadata of every image given a DPI or a confirmed size.

        A scan can finish decoding while the dialog is open and turn out to have
        other pixel sides. It keeps those, and the size shown here stays
        unconfirmed for it.

        Returns:
            dict[ImageId, ImageMetadata]: New metadata by image.
        """
        changes = {}
        for info, metadata in zip(self._images, self._chosen(), strict=True):
            changed = metadata.with_pixels(info.metadata.width, info.metadata.height)
            if changed != info.metadata:
                changes[info.id] = changed
        return changes
