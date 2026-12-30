"""A change of the stage list that the user asks for."""

import enum
from collections.abc import Sequence
from dataclasses import dataclass

from scantailor.core.project import StageListEntry
from scantailor.core.stage_findings import StageName


class ChangeKind(enum.Enum):
    """What the user does to the stage list."""

    MOVE = enum.auto()
    """A stage gets another place."""
    LEAVE_OUT = enum.auto()
    """A stage goes out of the list."""
    ADD = enum.auto()
    """A stage that was left out comes back."""


@dataclass(frozen=True)
class StageListChange:
    """A change of the stage list that the user asks for."""

    kind: ChangeKind
    """What happens to the stage."""
    stage: StageName
    """The stage."""
    entries: Sequence[StageListEntry]
    """The list it gives, first to last."""
