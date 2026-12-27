"""Test a plugin before it is used, and say what is wrong."""

import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from importlib.resources import as_file, files
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from pydantic import Field, TypeAdapter

from .client import PluginProcess
from .errors import PluginError
from .manifest import WORDS, Manifest
from .models import Line, Page, PluginModel, Word
from .settings import check_settings

_WORDS_PAGE = "words.tif"
_BLANK_PAGE = "blank.tif"
_SAMPLES = files(__package__) / "samples"
_LINES = TypeAdapter(list[Line])


class Finding(PluginModel):
    """Something to fix or to know about.

    Attributes:
        level: An error stops the plugin from working. A warning may not matter.
        message: What is wrong and how to fix it.
    """

    level: Literal["error", "warning"]
    message: str


class StepReport(PluginModel):
    """The result of one step."""

    name: str
    status: Literal["passed", "failed", "skipped"]
    findings: list[Finding] = Field(default_factory=list)


class CheckReport(PluginModel):
    """The results of every step.

    Attributes:
        steps: The steps in the order they ran. Those after a failure are skipped.
        manifest: The plugin as it described itself, or None when it did not start.
        sample_lines: What the plugin found on the sample page.
    """

    steps: list[StepReport]
    manifest: Manifest | None = None
    sample_lines: list[Line] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Whether no step failed."""
        return all(step.status == "passed" for step in self.steps)


@contextmanager
def sample_page(name: str = _WORDS_PAGE) -> Iterator[Page]:
    """Give access to one of the sample pages.

    Args:
        name (str): Its file name.

    Yields:
        The page, whose image file may be gone afterwards.
    """
    size = json.loads((_SAMPLES / "size.json").read_text(encoding="utf-8"))
    with as_file(_SAMPLES / name) as image:
        yield Page(image=image, **size)


def compare_with_sample(found: list[Line]) -> list[Finding]:
    """Compare a plugin's words with those printed on the sample page.

    Args:
        found (list[Line]): What the plugin returned.

    Returns:
        A warning when words are missing or in the wrong place.
    """
    text = (_SAMPLES / "words.json").read_text(encoding="utf-8")
    expected = [word for line in _LINES.validate_json(text) for word in line.words]
    returned = [word for line in found for word in line.words]
    read = [
        (word, [other for other in returned if other.text.lower() == word.text.lower()])
        for word in expected
    ]
    recognised = [(word, others) for word, others in read if others]
    findings = []
    if len(recognised) < len(expected):
        findings.append(
            _warning(
                f"found {len(recognised)} of the {len(expected)} words on the English "
                "sample page. That is fine for a plugin that reads another language"
            )
        )
    misplaced = [
        word
        for word, others in recognised
        if not any(_same_place(word, other) for other in others)
    ]
    if misplaced:
        findings.append(
            _warning(
                f"{len(misplaced)} words are in the wrong place, such as "
                f"{misplaced[0].text!r}. Boxes are in pixels from the top left corner"
            )
        )
    return findings


def find_crossing_boxes(lines: list[Line], page: Page) -> list[Finding]:
    """Look for boxes that are partly outside the page.

    Args:
        lines (list[Line]): What a plugin found.
        page (Page): The page it read.

    Returns:
        One warning for all of them, if there are any.
    """
    crossing = [
        word.text
        for line in lines
        for word in line.words
        if min(word.box.left, word.box.top) < 0
        or word.box.right > page.width
        or word.box.bottom > page.height
    ]
    if not crossing:
        return []
    count = "1 box crosses" if len(crossing) == 1 else f"{len(crossing)} boxes cross"
    return [
        _warning(
            f"{count} the edge of the page, which is {page.width} by {page.height} "
            f"pixels, such as that of {crossing[0]!r}"
        )
    ]


def check_plugin(
    start: Callable[[], PluginProcess],
    choose_settings: Callable[[Manifest], Mapping[str, Any]],
) -> CheckReport:
    """Start a plugin, send it the sample pages and let it write its book files.

    Args:
        start (Callable[[], PluginProcess]): Starts it and waits until it
            is ready. Called once.
        choose_settings (Callable[[Manifest], Mapping[str, Any]]): Returns the
            settings that should not have their default.

    Returns:
        The report. The step for the book files is there only when the plugin has some.
    """
    manifest: Manifest | None = None
    values: dict[str, Any] = {}
    lines: list[Line] = []

    with ExitStack() as cleanup:
        process: PluginProcess

        def start_plugin() -> list[Finding]:
            nonlocal process, manifest
            process = start()
            cleanup.push(process)
            manifest = process.manifest
            return []

        def accept_settings() -> list[Finding]:
            chosen = choose_settings(process.manifest)
            values.update(check_settings(process.manifest.settings, chosen))
            return []

        def read_samples() -> list[Finding]:
            if process.manifest.kind != WORDS:
                raise PluginError(
                    f"this version cannot run {process.manifest.kind!r} plugins"
                )
            with sample_page() as page:
                lines.extend(process.find_words(page, values))
                findings = find_crossing_boxes(lines, page)
            findings += compare_with_sample(lines)
            with sample_page(_BLANK_PAGE) as page:
                if process.find_words(page, values):
                    findings.append(_warning("found words on a blank page"))
            return findings

        def write_book() -> list[Finding]:
            _write_document(process, lines, values)
            return []

        steps: list[StepReport] = []
        _run_step(steps, "Start", start_plugin)
        _run_step(steps, "Settings", accept_settings)
        _run_step(steps, "Sample pages", read_samples)
        if manifest is not None and manifest.writes_document:
            _run_step(steps, "Book files", write_book)
    return CheckReport(steps=steps, manifest=manifest, sample_lines=lines)


def describe(report: CheckReport) -> str:
    """Write a report for a terminal.

    Args:
        report (CheckReport): The report.

    Returns:
        One line per step, each followed by its findings.
    """
    lines = []
    for step in report.steps:
        lines.append(f"{step.name:<14}{step.status}")
        for finding in step.findings:
            text = f"{finding.level}: {finding.message}"
            lines += [f"  {line}" for line in text.splitlines()]
    return "\n".join(lines)


def _run_step(
    reports: list[StepReport], name: str, step: Callable[[], list[Finding]]
) -> None:
    """Run a step and add its report, or skip it when one before it failed."""
    if any(report.status != "passed" for report in reports):
        reports.append(StepReport(name=name, status="skipped"))
        return
    try:
        reports.append(StepReport(name=name, status="passed", findings=step()))
    except PluginError as error:
        problem = Finding(level="error", message=str(error))
        reports.append(StepReport(name=name, status="failed", findings=[problem]))


def _write_document(
    process: PluginProcess, lines: list[Line], values: dict[str, Any]
) -> None:
    # The page is as near the folder as a project's pages are, on the same drive.
    with TemporaryDirectory(prefix="scantailor-plugin-") as name, sample_page() as page:
        image = Path(name, page.image.name)
        image.write_bytes(page.image.read_bytes())
        folder = Path(name, "plugins", "new")
        folder.mkdir(parents=True)
        moved = page.model_copy(update={"image": image})
        process.write_document([(moved, lines)], folder, values)


def _same_place(expected: Word, found: Word) -> bool:
    across = (found.box.left + found.box.right) / 2
    down = (found.box.top + found.box.bottom) / 2
    box = expected.box
    return box.left <= across <= box.right and box.top <= down <= box.bottom


def _warning(message: str) -> Finding:
    return Finding(level="warning", message=message)
