"""What there is to say about a stage list, as data and in words.

A :class:`Finding` names a rule and the stages it is about, so that a caller can
act on it. :func:`in_words` turns it into text, in the language of the caller.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from typing import Final, NamedTuple

from scantailor.core.models import ImageId

TEXT_CONTEXT: Final = "StageFinding"
"""The context of the texts of this module in the translation catalogues."""


class Effect(Enum):
    """What a finding means for a stage list."""

    REFUSED = auto()
    """The list cannot run."""
    WORSE = auto()
    """The list runs, but gives a worse result."""
    NOTE = auto()
    """The list runs and the result is as good, but a user may expect another order."""
    LOST = auto()
    """The pages lose what a stage did for them, as a change takes it out."""
    STUCK = auto()
    """A stage cannot move further. The list as it is runs."""


class Rule(Enum):
    """The reason for a finding.

    The first stage of :attr:`Finding.stages` is the one the rule is about. Where a
    rule sets it against another stage, that is the second.
    """

    EMPTY_LIST = auto()
    """No stage is listed."""
    LISTED_TWICE = auto()
    """It has more than one place in the list."""
    READS_FROM_ITSELF = auto()
    """The stage names itself as the source of :attr:`Finding.detail`."""
    SOURCE_NOT_LISTED = auto()
    """It reads :attr:`Finding.detail` from the other stage, which is not listed."""
    SOURCE_LACKS_OUTPUT = auto()
    """It reads :attr:`Finding.detail` from the other stage, which does not write it."""
    NOTHING_WRITES_INPUT = auto()
    """It needs :attr:`Finding.detail`, which no listed stage writes."""
    PAGE_ABOVE_SCAN = auto()
    """It works on a page, and the other stage below it on a scan."""
    READS_FROM_BELOW = auto()
    """It needs :attr:`Finding.detail`, which the other stage below it writes."""
    CHANGES_WRITTEN_PAGE = auto()
    """It writes the page, which the other stage below it still changes."""
    CHANGES_SCAN_TOO_EARLY = auto()
    """It changes the scan, and the other stage below it still places the page."""
    SCANS_STAY_TURNED = auto()
    """It is left out, and :attr:`Finding.scans` need it."""
    NOT_IN_THIS_VERSION = auto()
    """This version does not have it."""
    NOT_IN_THE_PIPELINE = auto()
    """It is declared, but the pipeline has no code that runs it."""
    NOT_LISTED = auto()
    """The project does not list it."""
    BOX_WOULD_MOVE = auto()
    """The one scan in :attr:`Finding.scans` cannot be read, so its boxes would move."""
    BOXES_OF_UNKNOWN_VIEW = auto()
    """This version cannot read what it did to :attr:`Finding.scans`, so their boxes
    would move."""
    BETTER_BELOW = auto()
    """It is above the other stage. :attr:`Finding.detail` says what that costs."""
    RUNS_LATER = auto()
    """It is listed above the other stage, and runs after it."""
    LEFT_OUT = auto()
    """A change takes it out. :attr:`Finding.detail` says what the pages lose."""
    FIRST_ALREADY = auto()
    """It cannot move up, as no stage is above it."""
    LAST_ALREADY = auto()
    """It cannot move down, as no stage is below it."""
    HELD_BELOW = auto()
    """It cannot move up, as the other stage has to stay above it."""
    HELD_ABOVE = auto()
    """It cannot move down, as the other stage has to stay below it."""


_EFFECTS: Final = {
    Rule.BETTER_BELOW: Effect.WORSE,
    Rule.RUNS_LATER: Effect.NOTE,
    Rule.LEFT_OUT: Effect.LOST,
    Rule.FIRST_ALREADY: Effect.STUCK,
    Rule.LAST_ALREADY: Effect.STUCK,
    Rule.HELD_BELOW: Effect.STUCK,
    Rule.HELD_ABOVE: Effect.STUCK,
}


class StageName(NamedTuple):
    """A stage as a finding names it, whether or not this version has it."""

    id: str
    """Its id in a stage list."""
    name: str
    """What the user calls it, in English."""


@dataclass(frozen=True)
class Finding:
    """One thing to say about a stage list."""

    rule: Rule
    """The reason."""
    stages: tuple[StageName, ...] = ()
    """The stages involved, in the order :class:`Rule` gives them."""
    detail: str = ""
    """What else the words name, in English, as the rule describes it."""
    scans: tuple[ImageId, ...] = ()
    """The scans it is about, where the rule names them."""

    @property
    def effect(self) -> Effect:
        """What it means for the list."""
        return _EFFECTS.get(self.rule, Effect.REFUSED)


class StageListError(ValueError):
    """A stage list that cannot run, or that a project cannot change to.

    Its text is the findings in English.
    """

    def __init__(self, *findings: Finding) -> None:
        """Create the error.

        Args:
            *findings (Finding): What is wrong.
        """
        super().__init__(*findings)
        self.findings = findings
        """What is wrong."""

    def __str__(self) -> str:
        """Return the findings in words."""
        return in_words(*self.findings)


def QT_TRANSLATE_NOOP(context: str, text: str) -> str:
    """Return a text as it is.

    lupdate finds the texts to translate by this name.
    """
    return text


SETTINGS_STAY: Final = QT_TRANSLATE_NOOP(
    "StageFinding", "Its settings stay in the project."
)
"""The detail of :attr:`Rule.LEFT_OUT` for a stage that this version cannot run."""
CANNOT_RETURN: Final = QT_TRANSLATE_NOOP(
    "StageFinding",
    "The project has no settings of it, so you cannot add it back in this version.",
)
"""The same, where the project then forgets the stage."""

_WORDS: Final[dict[Rule, str]] = {
    Rule.EMPTY_LIST: QT_TRANSLATE_NOOP("StageFinding", "The stage list is empty."),
    Rule.LISTED_TWICE: QT_TRANSLATE_NOOP(
        "StageFinding", "{stage} is in the list twice."
    ),
    Rule.READS_FROM_ITSELF: QT_TRANSLATE_NOOP(
        "StageFinding", "{stage} cannot take {detail} from itself."
    ),
    Rule.SOURCE_NOT_LISTED: QT_TRANSLATE_NOOP(
        "StageFinding",
        "{stage} needs {detail} from {other}, which is not in the list.",
    ),
    Rule.SOURCE_LACKS_OUTPUT: QT_TRANSLATE_NOOP(
        "StageFinding",
        "{stage} asks {other} for {detail}, which {other} does not offer.",
    ),
    Rule.NOTHING_WRITES_INPUT: QT_TRANSLATE_NOOP(
        "StageFinding",
        "{stage} needs {detail}, which no stage in the list provides.",
    ),
    Rule.PAGE_ABOVE_SCAN: QT_TRANSLATE_NOOP(
        "StageFinding",
        "{stage} works on a page, and {other} below it works on a scan. "
        "Move {stage} below {other}.",
    ),
    Rule.READS_FROM_BELOW: QT_TRANSLATE_NOOP(
        "StageFinding",
        "{stage} needs {detail} from {other}, which is further down. "
        "Move {stage} below {other}.",
    ),
    Rule.CHANGES_WRITTEN_PAGE: QT_TRANSLATE_NOOP(
        "StageFinding",
        "{other} changes the page, and {stage} above it has already written the "
        "page. Move {stage} below {other}.",
    ),
    Rule.CHANGES_SCAN_TOO_EARLY: QT_TRANSLATE_NOOP(
        "StageFinding",
        "{stage} changes the scan, and {other} below it still sets up the page. "
        "Move {stage} below {other}.",
    ),
    Rule.SCANS_STAY_TURNED: QT_TRANSLATE_NOOP(
        "StageFinding",
        "Rotated or trimmed scans: {count}. Reset the rotation and the trim of each "
        "before removing {stage}.",
    ),
    Rule.NOT_IN_THIS_VERSION: QT_TRANSLATE_NOOP(
        "StageFinding", 'This version does not have the stage "{stage}".'
    ),
    Rule.NOT_IN_THE_PIPELINE: QT_TRANSLATE_NOOP(
        "StageFinding", "The pipeline cannot run {stage}."
    ),
    Rule.NOT_LISTED: QT_TRANSLATE_NOOP(
        "StageFinding", "The project does not have the stage {stage}."
    ),
    Rule.BOX_WOULD_MOVE: QT_TRANSLATE_NOOP(
        "StageFinding",
        'The scan "{scan}" cannot be read, so its content boxes would move.',
    ),
    Rule.BOXES_OF_UNKNOWN_VIEW: QT_TRANSLATE_NOOP(
        "StageFinding",
        "Scans whose content boxes would move: {count}. This version cannot read "
        "the settings of {stage}, which the place of a box depends on.",
    ),
    Rule.BETTER_BELOW: QT_TRANSLATE_NOOP(
        "StageFinding", "{stage} is above {other}. {detail}"
    ),
    Rule.RUNS_LATER: QT_TRANSLATE_NOOP("StageFinding", "{stage} runs after {other}."),
    Rule.LEFT_OUT: QT_TRANSLATE_NOOP("StageFinding", "{stage} is left out. {detail}"),
    Rule.FIRST_ALREADY: QT_TRANSLATE_NOOP(
        "StageFinding", "{stage} is the first stage already."
    ),
    Rule.LAST_ALREADY: QT_TRANSLATE_NOOP(
        "StageFinding", "{stage} is the last stage already."
    ),
    Rule.HELD_BELOW: QT_TRANSLATE_NOOP(
        "StageFinding", "{stage} has to stay below {other}."
    ),
    Rule.HELD_ABOVE: QT_TRANSLATE_NOOP(
        "StageFinding", "{stage} has to stay above {other}."
    ),
}


def in_words(
    *findings: Finding,
    translate: Callable[[str], str] = str,
    name_of: Callable[[StageName], str] = lambda stage: stage.name,
) -> str:
    """Say findings to the user, one after the other.

    Args:
        *findings (Finding): What to say.
        translate (Callable[[str], str]): Gives a text of :data:`TEXT_CONTEXT` in the
            language to use.
        name_of (Callable[[StageName], str]): Gives the name of a stage in it.
    """
    return " ".join(
        translate(_WORDS[finding.rule])
        .format(
            **dict(zip(("stage", "other"), map(name_of, finding.stages), strict=False)),
            detail=translate(finding.detail) if finding.detail else "",
            count=len(finding.scans),
            scan=finding.scans[0].file_path.name if finding.scans else "",
        )
        .rstrip()
        for finding in findings
    )
