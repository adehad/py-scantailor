"""The error that authors and users are meant to read, and plain words for others."""

import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

if TYPE_CHECKING:
    from pydantic_core import ErrorDetails

_MOST_PROBLEMS = 3
_LONGEST_VALUE = 60


class PluginError(Exception):
    """A plugin, its manifest or its settings cannot be used as they are."""


def explain(error: ValidationError) -> str:
    """Say in plain words why pydantic refused a value.

    Args:
        error (ValidationError): The refusal.

    Returns:
        One sentence for each of the first problems.
    """
    problems = error.errors(include_url=False)
    sentences = [_explain_one(error.title, each) for each in problems[:_MOST_PROBLEMS]]
    if left := len(problems) - len(sentences):
        sentences.append(f"and {left} more")
    return "; ".join(sentences)


def _explain_one(title: str, problem: "ErrorDetails") -> str:
    if problem["type"] == "union_tag_invalid" and "settings" in problem["loc"]:
        tag = problem.get("ctx", {}).get("tag")
        return f"this version has no control for {tag!r} settings"
    if problem["type"] == "value_error":
        # A check of this package or of the plugin, whose text says what is wrong.
        return f"{problem.get('ctx', {})['error']}, got {_shorten(problem['input'])}"
    names = [*([title] if title.isidentifier() else []), *map(str, problem["loc"])]
    where = f"{'.'.join(names)}: " if names else ""
    if problem["type"] == "missing":
        return f"{where}{problem['msg']}"
    return f"{where}{problem['msg']}, got {_shorten(problem['input'])}"


def _shorten(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= _LONGEST_VALUE else f"{text[:_LONGEST_VALUE]}..."


def describe_failure(error: Exception, folder: Path) -> str:
    """Say what failed, and where in the plugin's own code.

    Args:
        error (Exception): What the plugin's function raised.
        folder (Path): The plugin folder, resolved.

    Returns:
        The file, line and function if the plugin's code is involved, and the reason.
    """
    if isinstance(error, ValidationError):
        reason = explain(error)
    elif isinstance(error, PluginError):
        reason = str(error)
    else:
        reason = f"{type(error).__name__}: {error}"
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        file = Path(frame.filename)
        # The plugin's environment is often a folder inside the plugin's.
        if file.is_relative_to(folder) and "site-packages" not in file.parts:
            place = file.relative_to(folder).as_posix()
            return f"{place}:{frame.lineno} in {frame.name}: {reason}"
    return reason
