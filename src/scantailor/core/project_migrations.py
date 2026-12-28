"""Upgrades of project JSON written by older versions, and the format number.

Each migration recognises the old shape by its content, so it leaves data that
is already current alone. New ones go at the end of ``_MIGRATIONS``.
"""

from collections.abc import Callable
from typing import Any, Final

ProjectData = dict[str, Any]

# Raise it when older versions must notice that they cannot read the file fully.
PROJECT_FORMAT: Final = 1


def migrate_project_data(data: ProjectData) -> None:
    """Turn the JSON of any older project into the current shape, in place.

    Malformed parts are left as they are for validation to report.

    Args:
        data (dict[str, Any]): Project data as read from the file.
    """
    for migrate in _MIGRATIONS:
        migrate(data)


def _list_the_single_pdf_source(data: ProjectData) -> None:
    """Turn the one ``pdf_source`` into the list ``pdf_sources``."""
    if "pdf_source" not in data:
        return
    source = data.pop("pdf_source")
    if source is not None and not data.get("pdf_sources"):
        data["pdf_sources"] = [source]


def _mark_light_on_dark_as_chosen(data: ProjectData) -> None:
    """Note that a light-on-dark page without the manual flag was set by hand.

    Before Output detected the polarity, only the user could turn
    ``black_on_white`` off, so detection must not turn it back on.
    """
    stage_params = data.get("stage_params")
    entries = stage_params.get("output") if isinstance(stage_params, dict) else None
    for entry in entries if isinstance(entries, list) else ():
        params = entry.get("params") if isinstance(entry, dict) else None
        if isinstance(params, dict) and params.get("black_on_white") is False:
            params.setdefault("black_on_white_set_manually", True)


_MIGRATIONS: Final[tuple[Callable[[ProjectData], None], ...]] = (
    _list_the_single_pdf_source,
    _mark_light_on_dark_as_chosen,
)
