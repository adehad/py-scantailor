"""Stage lists that tests run beside the built-in one."""

from scantailor.core.pipeline import DEFAULT_STAGES
from scantailor.core.stages import Stage

CONTENT_FIRST = tuple(DEFAULT_STAGES[i] for i in (0, 1, 3, 2, 4, 5))
"""Select Content above Deskew."""

MARGINS_FIRST = tuple(DEFAULT_STAGES[i] for i in (0, 1, 3, 4, 2, 5))
"""Select Content and Margins above Deskew."""


def without(*dropped: Stage) -> tuple[Stage, ...]:
    """Return the built-in list with some stages left out."""
    return tuple(stage for stage in DEFAULT_STAGES if stage not in dropped)
