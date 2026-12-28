"""Options widget for Deskew filter.

Provides UI controls for setting the deskew angle and the oblique (shear)
correction, each automatic or manual.
"""

from PySide6 import QtCore
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
    QWidget,
)

from scantailor.app.ui.widgets.collapsible_group_box import CollapsibleGroupBox
from scantailor.core.models import PageId
from scantailor.filters.deskew.filter import Filter
from scantailor.filters.deskew.params import (
    MAX_OBLIQUE_DEG,
    shown_deskew_angle,
    stored_deskew_angle,
)


class OptionsWidget(QWidget):
    """Options widget for the Deskew filter.

    Provides controls to switch between auto and manual deskew modes,
    a spin box to adjust the angle, the same for the oblique correction,
    and an "Apply to..." button. The spin box shows the rotation
    counter-clockwise positive, the opposite sign of the stored angle, and
    "?" until the page has one.

    Signals:
        angle_changed: Emitted when the deskew angle changes.
            Args: page_id (PageId), angle_deg (float) as stored, clockwise
            positive, is_manual (bool)
        oblique_changed: Emitted when the oblique angle or its mode changes.
            Args: page_id (PageId), angle_deg (float), is_manual (bool)
        auto_oblique_default_changed: Emitted when the "Automatic oblique
            correction" check box is toggled. Args: enabled (bool)
        top_edge_default_changed: Emitted when the "Top page edge" check box is
            toggled.
        apply_to_requested: Emitted when user clicks "Apply to..."
    """

    angle_changed = Signal(PageId, float, bool)
    oblique_changed = Signal(PageId, float, bool)
    auto_oblique_default_changed = Signal(bool)
    top_edge_default_changed = Signal()
    apply_to_requested = Signal()

    def __init__(
        self,
        filter_: Filter,
        parent: QWidget | None = None,
    ) -> None:
        """Initialize the options widget.

        Args:
            filter_: The Deskew filter instance.
            parent: The parent widget.
        """
        super().__init__(parent)

        self._filter = filter_
        self._current_page_id: PageId | None = None
        self._updating = False  # Prevent signal loops

        self._setup_ui()
        self._connect_signals()
        self._show_default()

    def _setup_ui(self) -> None:
        """Set up the user interface."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Deskew group box
        self._deskew_group = CollapsibleGroupBox(self.tr("Deskew"), self)
        self._deskew_group.setObjectName("deskewGroupBox")
        group_layout = QVBoxLayout(self._deskew_group)

        # Auto/Manual buttons
        mode_layout = QHBoxLayout()

        self._auto_btn = QPushButton(self.tr("Auto"))
        self._auto_btn.setObjectName("autoBtn")
        self._auto_btn.setCheckable(True)
        self._auto_btn.setChecked(True)
        self._auto_btn.setAutoExclusive(True)
        self._auto_btn.setToolTip(
            QtCore.QCoreApplication.translate(
                "deskew::OptionsWidget",
                "Measure how far the lines of text are tilted and rotate the page "
                "to make them level. Works well on pages with plenty of text.",
            )
        )
        mode_layout.addWidget(self._auto_btn)

        self._manual_btn = QPushButton(self.tr("Manual"))
        self._manual_btn.setObjectName("manualBtn")
        self._manual_btn.setCheckable(True)
        self._manual_btn.setAutoExclusive(True)
        self._manual_btn.setToolTip(
            QtCore.QCoreApplication.translate(
                "deskew::OptionsWidget",
                "Keep the angle you type below or set by dragging on the image. "
                "Pick this when Auto gets a page wrong, such as one that is "
                "mostly pictures.",
            )
        )
        mode_layout.addWidget(self._manual_btn)

        group_layout.addLayout(mode_layout)

        # Angle spin box row
        angle_layout = QHBoxLayout()
        angle_layout.addItem(
            QSpacerItem(1, 1, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        )

        self._angle_spinbox = QDoubleSpinBox()
        self._angle_spinbox.setObjectName("angleSpinBox")
        self._angle_spinbox.setRange(-45.0, 45.0)
        self._angle_spinbox.setSingleStep(0.01)
        self._angle_spinbox.setDecimals(2)
        self._angle_spinbox.setSuffix("°")
        self._angle_spinbox.setToolTip(
            QtCore.QCoreApplication.translate(
                "deskew::OptionsWidget",
                "Rotation applied to straighten the page, in degrees. Changing it "
                "switches the page to Manual.",
            )
        )
        angle_layout.addWidget(self._angle_spinbox)

        angle_layout.addItem(
            QSpacerItem(1, 1, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        )
        group_layout.addLayout(angle_layout)

        self._top_edge_check = QCheckBox(self.tr("Top page edge (book scans)"))
        self._top_edge_check.setObjectName("topEdgeCheckBox")
        self._top_edge_check.setToolTip(
            self.tr(
                "Use the top page edge for deskew "
                "(recommended for book scans with dark background)."
            )
        )
        group_layout.addWidget(self._top_edge_check)

        self._auto_oblique_check = QCheckBox(self.tr("Automatic oblique correction"))
        self._auto_oblique_check.setObjectName("autoObliqueCheckBox")
        self._auto_oblique_check.setToolTip(
            self.tr(
                "When deskew mode is Auto, run automatic oblique (shear) correction. "
                "Disable for pages that only need rotation."
            )
        )
        group_layout.addWidget(self._auto_oblique_check)

        # Oblique angle row
        oblique_layout = QHBoxLayout()
        self._oblique_label = QLabel(self.tr("Oblique (°):"))
        self._oblique_label.setObjectName("obliqueLabel")
        oblique_layout.addWidget(self._oblique_label)

        self._oblique_spinbox = QDoubleSpinBox()
        self._oblique_spinbox.setObjectName("obliqueSpinBox")
        self._oblique_spinbox.setRange(-MAX_OBLIQUE_DEG, MAX_OBLIQUE_DEG)
        self._oblique_spinbox.setSingleStep(0.1)
        self._oblique_spinbox.setDecimals(2)
        self._oblique_spinbox.setToolTip(
            QtCore.QCoreApplication.translate(
                "deskew::OptionsWidget",
                "Slant correction in degrees. It shears the page sideways so "
                "that columns which lean, as on a page that lay at an angle to "
                "the camera, stand upright.",
            )
        )
        oblique_layout.addWidget(self._oblique_spinbox)
        group_layout.addLayout(oblique_layout)

        # Oblique mode row
        oblique_mode_layout = QHBoxLayout()
        self._oblique_mode_label = QLabel(self.tr("Oblique mode"))
        self._oblique_mode_label.setObjectName("obliqueModeLabel")
        oblique_mode_layout.addWidget(self._oblique_mode_label)

        self._oblique_auto_btn = QPushButton(self.tr("Auto"))
        self._oblique_auto_btn.setObjectName("obliqueAutoBtn")
        self._oblique_auto_btn.setCheckable(True)
        self._oblique_auto_btn.setAutoExclusive(True)
        self._oblique_auto_btn.setToolTip(
            self.tr("Automatically estimate oblique (shear) correction.")
        )
        oblique_mode_layout.addWidget(self._oblique_auto_btn)

        self._oblique_manual_btn = QPushButton(self.tr("Manual"))
        self._oblique_manual_btn.setObjectName("obliqueManualBtn")
        self._oblique_manual_btn.setCheckable(True)
        self._oblique_manual_btn.setChecked(True)
        self._oblique_manual_btn.setAutoExclusive(True)
        self._oblique_manual_btn.setToolTip(
            self.tr("Keep the oblique angle set in the spin box.")
        )
        oblique_mode_layout.addWidget(self._oblique_manual_btn)
        group_layout.addLayout(oblique_mode_layout)

        # Apply to button row
        apply_layout = QHBoxLayout()
        apply_layout.addItem(
            QSpacerItem(1, 1, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        )

        self._apply_btn = QPushButton(
            QtCore.QCoreApplication.translate("deskew::OptionsWidget", "Apply To ...")
        )
        self._apply_btn.setObjectName("applyDeskewBtn")
        self._apply_btn.setToolTip(
            QtCore.QCoreApplication.translate(
                "deskew::OptionsWidget",
                "Copy this page's deskew settings, including the mode and the "
                "oblique correction, to other pages you choose.",
            )
        )
        apply_layout.addWidget(self._apply_btn)

        apply_layout.addItem(
            QSpacerItem(1, 1, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        )
        group_layout.addLayout(apply_layout)

        layout.addWidget(self._deskew_group)

        # Vertical spacer
        layout.addItem(
            QSpacerItem(1, 1, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        )

    def _connect_signals(self) -> None:
        """Connect widget signals to slots."""
        self._auto_btn.clicked.connect(self._on_auto_clicked)
        self._manual_btn.clicked.connect(self._on_manual_clicked)
        self._angle_spinbox.valueChanged.connect(self._on_angle_changed)
        self._top_edge_check.toggled.connect(self._on_top_edge_toggled)
        self._auto_oblique_check.toggled.connect(self._on_auto_oblique_toggled)
        self._oblique_auto_btn.clicked.connect(self._on_oblique_auto_clicked)
        self._oblique_manual_btn.clicked.connect(self._on_oblique_manual_clicked)
        self._oblique_spinbox.valueChanged.connect(self._on_oblique_value_changed)
        self._apply_btn.clicked.connect(self.apply_to_requested.emit)

    def _show_default(self) -> None:
        """Show a fresh page: automatic rotation, oblique per the default."""
        self._updating = True
        try:
            self._top_edge_check.setChecked(not self._filter.content_based)
            self._auto_oblique_check.setChecked(self._filter.auto_oblique_default)
            self._show_oblique_mode(self._filter.auto_oblique_default)
            self._show_angle_unknown()
        finally:
            self._updating = False

    def set_current_page(self, page_id: PageId) -> None:
        """Set the current page being edited.

        Args:
            page_id: The page ID to edit.
        """
        self._current_page_id = page_id
        self.refresh()

    def refresh(self) -> None:
        """Show the stored settings of the current page, e.g. a detected angle."""
        if self._current_page_id is None:
            return

        self._updating = True
        try:
            params = self._filter.get_params(self._current_page_id)

            # Update mode buttons
            self._auto_btn.setChecked(params.is_auto())
            self._manual_btn.setChecked(params.is_manual())

            if self._filter.is_rotation_known(self._current_page_id):
                self._show_angle(shown_deskew_angle(params.deskew_angle_deg))
            else:
                self._show_angle_unknown()

            self._top_edge_check.setChecked(not self._filter.content_based)
            self._auto_oblique_check.setChecked(self._filter.auto_oblique_default)
            self._show_oblique_mode(params.is_oblique_auto())
            if self._oblique_spinbox.value() != params.oblique_angle_deg:
                self._oblique_spinbox.setValue(params.oblique_angle_deg)
        finally:
            self._updating = False

    def _show_angle(self, shown_deg: float) -> None:
        """Show an angle the user can edit, in Auto as well as in Manual.

        Args:
            shown_deg: The angle counter-clockwise positive.
        """
        spin_box = self._angle_spinbox
        was_unknown = bool(spin_box.specialValueText())
        spin_box.setSpecialValueText("")
        # Setting an equal value would rewrite the text the user is typing.
        if was_unknown or spin_box.value() != shown_deg:
            spin_box.setValue(shown_deg)
        spin_box.setEnabled(True)

    def _show_angle_unknown(self) -> None:
        """Show "?" in place of an angle that detection has not found yet."""
        spin_box = self._angle_spinbox
        # Qt shows the special value text while the value sits at the minimum.
        spin_box.setSpecialValueText("?")
        spin_box.setValue(spin_box.minimum())
        spin_box.setEnabled(False)

    def _show_oblique_mode(self, auto: bool) -> None:
        self._oblique_auto_btn.setChecked(auto)
        self._oblique_manual_btn.setChecked(not auto)

    def _on_auto_clicked(self) -> None:
        """Make the rotation automatic; the oblique correction is left alone."""
        if self._current_page_id is None or self._updating:
            return

        self._filter.redetect_rotation(self._current_page_id)

        self.refresh()
        self.angle_changed.emit(
            self._current_page_id,
            self._filter.get_deskew_angle(self._current_page_id),
            False,
        )

    def _on_manual_clicked(self) -> None:
        """Handle manual mode button click."""
        if self._current_page_id is None or self._updating:
            return

        params = self._filter.get_params(self._current_page_id)
        new_params = params.with_manual_angle(params.deskew_angle_deg)
        self._filter.settings.set_params(self._current_page_id, new_params)

        self.refresh()
        self.angle_changed.emit(
            self._current_page_id, new_params.deskew_angle_deg, True
        )

    def _on_angle_changed(self, value: float) -> None:
        """Store an angle typed into the spin box; typing makes the page Manual.

        Args:
            value: The angle in degrees as shown, counter-clockwise positive.
        """
        if self._current_page_id is None or self._updating:
            return

        angle = stored_deskew_angle(value)
        self._filter.set_manual_angle(self._current_page_id, angle)

        # Update mode button if needed
        if not self._manual_btn.isChecked():
            self._updating = True
            self._manual_btn.setChecked(True)
            self._updating = False

        self.angle_changed.emit(self._current_page_id, angle, True)

    def _on_top_edge_toggled(self, checked: bool) -> None:
        """Choose the detection method, and detect the current page again if automatic.

        Args:
            checked: True to find the skew from the top page edge.
        """
        if self._updating:
            return

        self._filter.content_based = not checked
        self.top_edge_default_changed.emit()
        page_id = self._current_page_id
        if page_id is None or not self._filter.get_params(page_id).is_auto():
            return
        self._filter.redetect_rotation(page_id)
        self.refresh()
        self.angle_changed.emit(page_id, self._filter.get_deskew_angle(page_id), False)

    def _on_auto_oblique_toggled(self, enabled: bool) -> None:
        """Change the default for new pages, and the page itself while it is automatic.

        Args:
            enabled: Whether oblique correction is detected by default.
        """
        if self._updating:
            return

        self._filter.auto_oblique_default = enabled
        self.auto_oblique_default_changed.emit(enabled)

        page_id = self._current_page_id
        if page_id is None or not self._filter.get_params(page_id).is_auto():
            return
        if enabled:
            self._filter.redetect_oblique(page_id)
        else:
            self._filter.set_manual_oblique(page_id, 0.0)
        self.refresh()
        self.oblique_changed.emit(
            page_id,
            self._filter.get_params(page_id).oblique_angle_deg,
            not enabled,
        )

    def _on_oblique_auto_clicked(self) -> None:
        """Make the oblique angle automatic; the rotation is left alone."""
        if self._current_page_id is None or self._updating:
            return

        self._filter.redetect_oblique(self._current_page_id)

        self.refresh()
        self.oblique_changed.emit(
            self._current_page_id,
            self._filter.get_params(self._current_page_id).oblique_angle_deg,
            False,
        )

    def _on_oblique_manual_clicked(self) -> None:
        """Keep the oblique angle as it is, from now on edited by hand."""
        if self._current_page_id is None or self._updating:
            return

        params = self._filter.get_params(self._current_page_id)
        self._filter.set_manual_oblique(self._current_page_id, params.oblique_angle_deg)

        self.refresh()
        self.oblique_changed.emit(self._current_page_id, params.oblique_angle_deg, True)

    def _on_oblique_value_changed(self, value: float) -> None:
        """Handle the oblique spinbox changing; an edit makes the angle manual.

        Args:
            value: The new oblique angle in degrees.
        """
        if self._current_page_id is None or self._updating:
            return

        self._filter.set_manual_oblique(self._current_page_id, value)

        self._updating = True
        try:
            self._show_oblique_mode(False)
        finally:
            self._updating = False

        self.oblique_changed.emit(self._current_page_id, value, True)

    def set_oblique(self, angle: float, is_manual: bool = False) -> None:
        """Set the displayed oblique angle (called from external sources like the view).

        Args:
            angle: The angle in degrees.
            is_manual: Whether this is a manual setting.
        """
        self._updating = True
        try:
            self._oblique_spinbox.setValue(angle)
            self._show_oblique_mode(not is_manual)
        finally:
            self._updating = False
