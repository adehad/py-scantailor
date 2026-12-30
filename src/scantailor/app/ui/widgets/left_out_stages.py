"""The stages a project leaves out, each with a button that adds it back."""

from collections.abc import Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from scantailor.app.ui.icons import icon
from scantailor.app.ui.stage_texts import translated_stage_name
from scantailor.app.ui.theme.stylesheet import CHEVRON, SELECTED_BAR, SPACE_M, SPACE_S
from scantailor.app.ui.theme.tokens import active_tokens, qcolor
from scantailor.app.ui.widgets.collapsible_group_box import CollapsibleGroupBox
from scantailor.app.ui.widgets.stage_list_view import NAME_INDENT, stage_row_height
from scantailor.core.stage_findings import StageName


class _StageButton(QtWidgets.QToolButton):
    """A row as wide as the list, with a faded name and a plus where the minus was."""

    def __init__(self, name: str, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self._name = name
        self.setProperty("rowButton", True)
        self.setIcon(icon("plus", tint="positive"))
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
        )

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(0, stage_row_height(self.font()))

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtWidgets.QStylePainter(self)
        option = QtWidgets.QStyleOptionToolButton()
        self.initStyleOption(option)
        # QStyleOption fields are typed as `...` in the PySide6 stubs (PYSIDE-3034).
        # pyrefly: ignore[bad-assignment]
        option.icon = QtGui.QIcon()
        painter.drawComplexControl(
            QtWidgets.QStyle.ComplexControl.CC_ToolButton, option
        )

        metrics, enabled = self.fontMetrics(), self.isEnabled()
        plus = QtCore.QRect(0, 0, CHEVRON, CHEVRON)
        plus.moveCenter(self.rect().center())
        plus.moveRight(self.width() - SPACE_S)
        left = SPACE_M + SELECTED_BAR + metrics.horizontalAdvance(NAME_INDENT)
        name = self.rect().adjusted(left, 0, plus.left() - SPACE_M - self.width(), 0)
        tokens = active_tokens()
        painter.setPen(qcolor(tokens.text_dim if enabled else tokens.text_disabled))
        painter.drawText(
            QtWidgets.QStyle.visualRect(self.layoutDirection(), self.rect(), name),
            QtWidgets.QStyle.visualAlignment(
                self.layoutDirection(),
                QtCore.Qt.AlignmentFlag.AlignLeft
                | QtCore.Qt.AlignmentFlag.AlignVCenter,
            ),
            metrics.elidedText(
                self._name, QtCore.Qt.TextElideMode.ElideRight, name.width()
            ),
        )
        mode = QtGui.QIcon.Mode
        self.icon().paint(
            painter,
            QtWidgets.QStyle.visualRect(self.layoutDirection(), self.rect(), plus),
            mode=mode.Normal if enabled else mode.Disabled,
        )


class LeftOutStages(CollapsibleGroupBox):
    """A section with one button per stage; hidden while no stage is left out."""

    add_requested = QtCore.Signal(object)
    """The user wants a stage back. Carries its
    :class:`~scantailor.core.stage_findings.StageName`."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Create the section, hidden.

        Args:
            parent (QtWidgets.QWidget | None): Parent widget.
        """
        super().__init__(parent=parent)
        self.setObjectName("leftOutStages")
        self.buttons: list[QtWidgets.QToolButton] = []
        body = QtWidgets.QWidget(self)
        self._rows = QtWidgets.QVBoxLayout(body)
        self._rows.setContentsMargins(0, 0, 0, 0)
        self._rows.setSpacing(0)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(body)
        self.hide()

    def set_stages(self, stages: Sequence[StageName]) -> None:
        """Show the stages that are left out.

        Args:
            stages (Sequence[StageName]): The stages, first to last.
        """
        for button in self.buttons:
            self._rows.removeWidget(button)
            button.hide()
            button.deleteLater()
        self.setTitle(self.tr("Left out"))
        self.buttons = [self._button_for(stage) for stage in stages]
        self.setVisible(bool(stages))

    def _button_for(self, stage: StageName) -> QtWidgets.QToolButton:
        name = translated_stage_name(stage)
        button = _StageButton(name, self)
        button.setToolTip(self.tr("Add {stage} back").format(stage=name))
        button.setAccessibleName(button.toolTip())
        button.clicked.connect(lambda: self.add_requested.emit(stage))
        self._rows.addWidget(button)
        return button
