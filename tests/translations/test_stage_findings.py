"""What the window says about a stage list is in every catalogue."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PySide6 import QtCore

from scantailor.app.ui.stage_texts import findings_text
from scantailor.core import stage_findings
from scantailor.core.pipeline import DEFAULT_STAGES, deskew, margins, select_content
from scantailor.core.stage_findings import TEXT_CONTEXT, Finding, Rule
from scantailor.core.stages import plan
from scantailor.translations import TRANSLATIONS_DIR, load_translation

LANGUAGES = ("de", "es", "fr", "ko", "pl", "pt", "ru")


def _source_texts() -> set[str]:
    """Collect every text a finding can be made of, from the declarations."""
    return {
        *stage_findings._WORDS.values(),
        stage_findings.SETTINGS_STAY,
        stage_findings.CANNOT_RETURN,
        *(output.label for stage in DEFAULT_STAGES for output in stage.writes),
        *(read.output.label for stage in DEFAULT_STAGES for read in stage.reads),
        *(stage.left_out for stage in DEFAULT_STAGES),
        *(each.reason for stage in DEFAULT_STAGES for each in stage.prefers),
    }


def _finished(ts_file: Path) -> dict[str, str]:
    """Read the finished translations of the findings from a catalogue.

    Args:
        ts_file (Path): The catalogue.
    """
    (context,) = (
        each
        for each in ET.parse(ts_file).getroot().iter("context")
        if each.findtext("name") == TEXT_CONTEXT
    )
    return {
        message.findtext("source", ""): message.findtext("translation", "")
        for message in context.iter("message")
        if message.find("translation[@type]") is None
    }


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_text_is_translated_with_the_same_places_to_fill(language):
    translated = _finished(TRANSLATIONS_DIR / f"scantailor_{language}.ts")

    assert translated.keys() == _source_texts()
    for source, translation in translated.items():
        places = set(re.findall(r"{\w+}", source))
        assert translation
        assert set(re.findall(r"{\w+}", translation)) == places


def test_a_finding_is_in_the_language_of_the_window_with_its_stages_and_reason(
    qapp, compiled_qm_dir, removed_translators
):
    load_translation(qapp, QtCore.QLocale("de"), compiled_qm_dir)
    german = _finished(TRANSLATIONS_DIR / "scantailor_de.ts")
    (worse,) = plan((select_content, deskew)).warnings
    lacks_box = Finding(
        Rule.NOTHING_WRITES_INPUT, (margins.named,), detail="the content box"
    )

    assert findings_text(worse) == (
        "„Inhalt auswählen“ steht über „Geraderichten“. " + german[worse.detail]
    )
    assert findings_text(lacks_box).startswith("„Ränder“ benötigt ein Ergebnis")
    assert findings_text(lacks_box).endswith(": der Inhaltsrahmen.")
