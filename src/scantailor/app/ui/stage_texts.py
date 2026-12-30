"""What the window says about stages, in its language and colours."""

from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QColor

from scantailor.app.ui.icons import Tint
from scantailor.app.ui.theme.tokens import active_tokens, qcolor
from scantailor.core.pipeline import DEFAULT_STAGES
from scantailor.core.stage_findings import (
    TEXT_CONTEXT,
    Effect,
    Finding,
    StageName,
    in_words,
)
from scantailor.core.stage_list import ListedStage


def translated_stage_names() -> list[str]:
    """Name the stages in the language of the window.

    Returns:
        list[str]: The names, in the order of
            :class:`~scantailor.core.stage_sequence.FilterStage`.
    """
    return [
        QCoreApplication.translate("fix_orientation::Filter", "Fix Orientation"),
        QCoreApplication.translate("page_split::Filter", "Split Pages"),
        QCoreApplication.translate("deskew::Filter", "Deskew"),
        QCoreApplication.translate("select_content::Filter", "Select Content"),
        QCoreApplication.translate("page_layout::Filter", "Margins"),
        QCoreApplication.translate("output::Filter", "Output"),
    ]


def translated_stage_name(stage: StageName) -> str:
    """Name one stage in the language of the window.

    Args:
        stage (StageName): The stage. One that this version cannot run keeps the name
            it has.
    """
    built_in = [each.named for each in DEFAULT_STAGES]
    if stage not in built_in:
        return stage.name
    return translated_stage_names()[built_in.index(stage)]


def detail_text(finding: Finding) -> str:
    """Return the detail of a finding in the language of the window.

    Args:
        finding (Finding): The finding.
    """
    return QCoreApplication.translate(TEXT_CONTEXT, finding.detail)


def findings_text(*findings: Finding) -> str:
    """Say findings about a stage list in the language of the window.

    Args:
        *findings (Finding): What to say.
    """
    return in_words(
        *findings,
        translate=lambda text: QCoreApplication.translate(TEXT_CONTEXT, text),
        name_of=translated_stage_name,
    )


def why_it_cannot_run(listed: ListedStage) -> str | None:
    """Say why this version cannot run a listed stage; None when it can.

    Args:
        listed (ListedStage): The stage.
    """
    if listed.waits_for is not None:
        return QCoreApplication.translate(
            "StageListModel",
            'This stage waits for "{stage}", which this version does not have.',
        ).format(stage=translated_stage_name(listed.waits_for))
    if listed.stage is None:
        return QCoreApplication.translate(
            "StageListModel",
            "This version cannot run this stage. Its settings stay in the project.",
        )
    return None


def tint_of(*findings: Finding) -> Tint:
    """Return the meaning of the colour for findings about a stage list.

    Args:
        *findings (Finding): What was found.

    Returns:
        Tint: Danger when one refuses the list, warning when one makes the
        result worse, and otherwise the accent.
    """
    effects = {each.effect for each in findings}
    if effects & {Effect.REFUSED, Effect.STUCK}:
        return "danger"
    return "warning" if Effect.WORSE in effects else "accent"


def tone_of(*findings: Finding) -> QColor:
    """Return the colour for findings about a stage list, as :func:`tint_of` has it.

    Args:
        *findings (Finding): What was found.
    """
    return qcolor(getattr(active_tokens(), tint_of(*findings)))
