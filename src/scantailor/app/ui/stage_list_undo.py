"""The way back from the last change of the stage list."""

import enum

from PySide6 import QtCore

from scantailor.core.project import Project


class Step(enum.Enum):
    """Which way the project can go."""

    UNDO = enum.auto()
    """Back to before the change."""
    REDO = enum.auto()
    """Forward to after it."""


class StageListUndo(QtCore.QObject):
    """Holds the open project as it was on the other side of the last change.

    The state goes back whole, so an edit made after it was taken would be lost.
    Whoever stores an edit must end the offer.
    """

    changed = QtCore.Signal()
    """There is another step to offer, or none."""

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        """Start without an offer.

        Args:
            parent (QtCore.QObject | None): Owner.
        """
        super().__init__(parent)
        self._other: Project | None = None
        self._step: Step | None = None

    @property
    def step(self) -> Step | None:
        """What the user can do; None when nothing is on offer."""
        return self._step

    def offer(self, before: Project) -> None:
        """Offer to undo a change that was just made.

        Args:
            before (Project): The project before it, with its settings stored.
        """
        self._set(before, Step.UNDO)

    def swap(self, now: Project) -> Project:
        """Take the other state and offer the way back from there.

        Args:
            now (Project): The project as it is, with its settings stored.

        Returns:
            Project: The state to show.

        Raises:
            ValueError: If nothing is on offer.
        """
        other = self._other
        if other is None:
            raise ValueError("no other state is on offer")
        self._set(now, Step.REDO if self._step == Step.UNDO else Step.UNDO)
        return other

    def end(self) -> None:
        """Forget the other state."""
        self._set(None, None)

    def _set(self, other: Project | None, step: Step | None) -> None:
        self._other, self._step = other, step
        self.changed.emit()
