"""Test a plugin before it is used, and say what to fix."""

import json
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, TypeAdapter

from .client import PluginProcess
from .errors import PluginError
from .imports import (
    Import,
    declared_packages,
    find_imports,
    is_installed,
    is_local,
    local_files,
    packages_by_module,
)
from .manifest import read_manifest
from .models import Line, Page, PluginModel, Word
from .settings import check_settings, parse_settings

_WORDS_PAGE = "words.tif"
_BLANK_PAGE = "blank.tif"
_SAMPLES = files(__package__) / "samples"
_LINES = TypeAdapter(list[Line])


class Finding(PluginModel):
    """Something to fix or to know about.

    Attributes:
        level: An error stops the plugin from working. A warning may not matter.
        message: What is wrong and how to fix it.
        file: The file it is in, if one is known.
        line: The line in that file.
    """

    level: Literal["error", "warning"]
    message: str
    file: Path | None = None
    line: int | None = None


class StepReport(PluginModel):
    """The result of one step."""

    name: str
    status: Literal["passed", "failed", "skipped"]
    findings: list[Finding] = Field(default_factory=list)


class CheckReport(PluginModel):
    """The results of every step.

    Attributes:
        steps: The steps in the order they ran. Those after a failure are skipped.
        sample_lines: What the plugin found on the sample page.
    """

    steps: list[StepReport]
    sample_lines: list[Line] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Whether no step failed."""
        return all(step.status == "passed" for step in self.steps)


def check_files(folder: Path) -> list[Finding]:
    """Check the plugin's files without running them.

    Args:
        folder (Path): The plugin folder.

    Returns:
        What was found.
    """
    findings = []
    try:
        read_manifest(folder)
    except PluginError as error:
        findings.append(_error(str(error)))
    if not (folder / "plugin.py").is_file():
        return [*findings, _error(f"{folder} has no plugin.py")]
    try:
        imports = find_imports(folder)
    except SyntaxError as error:
        file = Path(error.filename) if error.filename else None
        return [*findings, _error(f"syntax error: {error.msg}", file, error.lineno)]
    except (OSError, ValueError) as error:
        return [*findings, _error(f"cannot read the plugin's code: {error}")]
    return findings + [
        _error(
            "a plugin cannot import scantailor. Use scantailor_plugin instead",
            used.file,
            used.line,
        )
        for used in imports
        if used.top == "scantailor"
    ]


def check_imports(folder: Path) -> list[Finding]:
    """Check that this Python has every module the plugin imports.

    Args:
        folder (Path): The plugin folder.

    Returns:
        What was found.
    """
    try:
        declared = declared_packages(folder)
    except (OSError, ValueError) as error:
        return [_error(f"cannot read the plugin's dependencies: {error}")]
    packages = {} if declared is None else packages_by_module()
    findings = [
        _check_import(used, folder, declared, packages) for used in find_imports(folder)
    ]
    return [finding for finding in findings if finding is not None]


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


def check_plugin(folder: Path, assignments: Sequence[str] = ()) -> CheckReport:
    """Run every step in this Python, which must be the plugin's own.

    Args:
        folder (Path): The plugin folder.
        assignments (Sequence[str]): Settings that should not have their default, each
            as NAME=VALUE.

    Returns:
        The report.
    """
    folder = folder.resolve()
    values: dict[str, Any] = {}
    lines: list[Line] = []

    with ExitStack() as cleanup:
        process: PluginProcess

        def start() -> list[Finding]:
            nonlocal process
            manifest = read_manifest(folder)
            chosen = parse_settings(manifest.settings, assignments)
            values.update(check_settings(manifest.settings, chosen))
            process = cleanup.enter_context(
                # Whoever stops this check ends its group, and the plugin with it.
                PluginProcess([sys.executable], folder, own_session=False)
            )
            return []

        def read_samples() -> list[Finding]:
            lines.extend(_find_words(process, _WORDS_PAGE, values))
            findings = compare_with_sample(lines)
            if _find_words(process, _BLANK_PAGE, values):
                findings.append(_warning("found words on a blank page"))
            return findings

        steps = _run_steps(
            {
                "Files": lambda: check_files(folder),
                "Imports": lambda: check_imports(folder),
                "Start": start,
                "Sample pages": read_samples,
            }
        )
    return CheckReport(steps=steps, sample_lines=lines)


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
            place = f"{finding.file}:{finding.line or 1}: " if finding.file else ""
            text = f"{finding.level}: {place}{finding.message}"
            lines += [f"  {line}" for line in text.splitlines()]
    return "\n".join(lines)


def _run_steps(steps: Mapping[str, Callable[[], list[Finding]]]) -> list[StepReport]:
    reports: list[StepReport] = []
    for name, step in steps.items():
        if any(report.status != "passed" for report in reports):
            reports.append(StepReport(name=name, status="skipped"))
            continue
        try:
            findings = step()
        except PluginError as error:
            findings = [_error(str(error))]
        failed = any(finding.level == "error" for finding in findings)
        status = "failed" if failed else "passed"
        reports.append(StepReport(name=name, status=status, findings=findings))
    return reports


def _find_words(
    process: PluginProcess, name: str, values: dict[str, Any]
) -> list[Line]:
    with sample_page(name) as page:
        return process.find_words(page, values)


def _check_import(
    used: Import,
    folder: Path,
    declared: set[str] | None,
    packages: Mapping[str, set[str]],
) -> Finding | None:
    report = _warning if used.optional else _error
    if is_local(folder, used):
        if local_files(folder, used.module) is not None:
            return None
        return report(
            f"cannot find {used.module!r} in the plugin folder", used.file, used.line
        )
    if not is_installed(used.top, folder):
        return report(f"{used.top!r} is not installed", used.file, used.line)
    if not is_installed(used.module, folder):
        return _warning(
            f"cannot find {used.module!r} without running {used.top!r}",
            used.file,
            used.line,
        )
    providers = packages.get(used.top, set())
    if declared is None or not providers or providers & declared:
        return None
    return report(
        f"{used.top!r} is installed but not declared. Add {min(providers)!r} to the "
        "plugin's dependencies",
        used.file,
        used.line,
    )


def _same_place(expected: Word, found: Word) -> bool:
    across = (found.box.left + found.box.right) / 2
    down = (found.box.top + found.box.bottom) / 2
    box = expected.box
    return box.left <= across <= box.right and box.top <= down <= box.bottom


def _error(message: str, file: Path | None = None, line: int | None = None) -> Finding:
    return Finding(level="error", message=message, file=file, line=line)


def _warning(
    message: str, file: Path | None = None, line: int | None = None
) -> Finding:
    return Finding(level="warning", message=message, file=file, line=line)
