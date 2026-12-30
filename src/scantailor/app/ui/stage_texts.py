"""Stages, and what there is to say about them, in the language of the window."""

from PySide6.QtCore import QCoreApplication

from scantailor.core.pipeline import DEFAULT_STAGES
from scantailor.core.stage_findings import (
    TEXT_CONTEXT,
    Finding,
    StageName,
    in_words,
)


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
