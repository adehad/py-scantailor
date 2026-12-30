"""Question asked before a change of the stage list that reaches pages."""

from PySide6 import QtCore, QtWidgets

from scantailor.app.ui.stage_list_change import ChangeKind, StageListChange
from scantailor.app.ui.stage_texts import (
    detail_text,
    findings_text,
    translated_stage_name,
)
from scantailor.app.ui.theme.stylesheet import SPACE_M, SPACE_S
from scantailor.app.ui.widgets.message_card import STRIPE
from scantailor.core.change_cost import ChangeCost
from scantailor.core.stages import Plan

_WIDTH = 440
_TITLE_SCALE = 1.2


class StageListQuestion(QtWidgets.QDialog):
    """Says what a change of the stage list does to the pages and asks to go on."""

    def __init__(
        self,
        change: StageListChange,
        plan: Plan,
        cost: ChangeCost,
        turned: int,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Build the dialog.

        Args:
            change (StageListChange): What the user asked for.
            plan (Plan): What it brings. A refusal is only about scans that the
                change resets first.
            cost (ChangeCost): The pages it reaches.
            turned (int): The scans that lose their rotation and trim first.
            parent (QtWidgets.QWidget | None): Owner of the dialog.
        """
        super().__init__(parent)
        name = translated_stage_name(change.stage)
        title, question, accept = {
            ChangeKind.MOVE: (
                self.tr("Move {stage}"),
                self.tr("Move {stage}?"),
                self.tr("Move"),
            ),
            ChangeKind.LEAVE_OUT: (
                self.tr("Leave Out {stage}"),
                self.tr("Leave out {stage}?"),
                self.tr("Leave Out"),
            ),
            ChangeKind.ADD: (
                self.tr("Add {stage}"),
                self.tr("Add {stage} back?"),
                self.tr("Add"),
            ),
        }[change.kind]
        if turned and change.kind == ChangeKind.LEAVE_OUT:
            accept = self.tr("Reset and Leave Out")
        self.setWindowTitle(title.format(stage=name))
        self.setFixedWidth(_WIDTH)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(*[2 * SPACE_M] * 4)
        layout.setSpacing(SPACE_M)
        heading = _wrapped(question.format(stage=name))
        font = heading.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * _TITLE_SCALE)
        heading.setFont(font)
        layout.addWidget(heading)
        if turned:
            layout.addWidget(
                _wrapped(
                    self.tr(
                        "Some scans are rotated or trimmed. They go back to how they "
                        "were scanned."
                    )
                )
            )
        else:
            for loss in plan.losses:
                layout.addWidget(_wrapped(detail_text(loss)))
        if plan.warnings:
            layout.addLayout(_marked(findings_text(*plan.warnings)))
        if plan.notes:
            layout.addWidget(_wrapped(findings_text(*plan.notes)))
        layout.addLayout(self._figures(cost, turned))
        if cost.unsplit:
            small = _wrapped(
                self.tr("A scan that is not split yet counts as one page.")
            )
            small.setProperty("textRole", "small")
            layout.addWidget(small)
        buttons = QtWidgets.QDialogButtonBox(self)
        go_on = buttons.addButton(
            accept, QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
        )
        go_on.setDefault(True)
        go_on.setMinimumWidth(go_on.sizeHint().width() + SPACE_M)
        cancel = buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        cancel.setAutoDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addSpacing(SPACE_M)
        layout.addWidget(buttons)
        # A size hint supposes narrower text than this, so more lines of it.
        self.setFixedHeight(layout.totalHeightForWidth(_WIDTH))

    def _figures(self, cost: ChangeCost, turned: int) -> QtWidgets.QGridLayout:
        """List how many scans and pages the change reaches."""
        up_to = self.tr("up to {count}")
        grid = QtWidgets.QGridLayout()
        grid.setColumnStretch(0, 1)
        for row, (label, count, form) in enumerate(
            (
                (self.tr("Scans that are reset"), turned, "{count}"),
                (self.tr("Pages that change"), cost.most_pages, up_to),
                (
                    self.tr("Finished pages the next batch renders again"),
                    cost.rendered_again,
                    up_to,
                ),
            )
        ):
            if not count:
                continue
            grid.addWidget(_wrapped(label), row, 0)
            figure = QtWidgets.QLabel(form.format(count=count))
            font = figure.font()
            font.setBold(True)
            figure.setFont(font)
            grid.addWidget(figure, row, 1, QtCore.Qt.AlignmentFlag.AlignRight)
        return grid

    @classmethod
    def ask(
        cls,
        change: StageListChange,
        plan: Plan,
        cost: ChangeCost,
        turned: int,
        parent: QtWidgets.QWidget | None = None,
    ) -> bool:
        """Show the question and tell whether to go on.

        Args:
            change (StageListChange): What the user asked for.
            plan (Plan): What it brings.
            cost (ChangeCost): The pages it reaches.
            turned (int): The scans that lose their rotation and trim first.
            parent (QtWidgets.QWidget | None): Owner of the dialog.
        """
        dialog = cls(change, plan, cost, turned, parent)
        accepted = dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
        dialog.deleteLater()
        return accepted


def _marked(text: str) -> QtWidgets.QHBoxLayout:
    """Lay out a text with a stripe in the warning colour before it."""
    stripe = QtWidgets.QFrame()
    stripe.setObjectName("warningStripe")
    stripe.setFixedWidth(STRIPE)
    row = QtWidgets.QHBoxLayout()
    row.setSpacing(SPACE_S)
    row.addWidget(stripe)
    row.addWidget(_wrapped(text), 1)
    return row


def _wrapped(text: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label
