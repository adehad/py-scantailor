"""Upgrades of project JSON written by other versions, and what 1.0.0 needs of it.

A project file holds the number of its format; a file without a number has
format 0. Each entry of :data:`_UPGRADES` takes the data one format further. To change
the format, add a function at the end.
"""

from collections.abc import Callable
from typing import Any, Final

ProjectData = dict[str, Any]

SPLIT_PAGES: Final = "st-split-pages"
"""Id of the stage without which every scan is one page."""

STAGE_PARAMS_KEYS: Final[dict[str, str]] = {
    "st-fix-orientation": "fix_orientation",
    SPLIT_PAGES: "page_split",
    "st-deskew": "deskew",
    "st-select-content": "select_content",
    "st-margins": "page_layout",
    "st-output": "output",
}
"""The key each stage of 1.0.0 has in ``stage_params``, by its id in a stage list.

The stages are in the order 1.0.0 runs them. Any other stage has its id as its key.
"""

_NEEDS_A_LATER_VERSION: Final = "needs ScanTailor 1.1 or later"


def default_stage_list() -> list[ProjectData]:
    """Return the stage list 1.0.0 runs, as a project file holds it."""
    return [{"id": stage, "version": 1} for stage in STAGE_PARAMS_KEYS]


def version_for_1_0_0(stages: list[dict[str, Any]]) -> int | str:
    """Return the ``version`` to write into a project file.

    1.0.0 always runs its own stages and saves the values of no other, so it must
    not open a project that has or had other ones. It refuses a file whose
    ``version`` is not a whole number.

    Args:
        stages (list[dict[str, Any]]): The entries of
            :attr:`~scantailor.core.project.Project.known_stages`.

    Returns:
        int | str: A number 1.0.0 opens, or a text its error message shows.
    """
    listed = [{"id": stage["id"], "version": stage["version"]} for stage in stages]
    return 1 if listed == default_stage_list() else _NEEDS_A_LATER_VERSION


def migrate_project_data(data: ProjectData) -> None:
    """Bring the JSON of a project to :data:`PROJECT_FORMAT`, in place.

    A newer format is left as it is, and so are malformed parts, which validation
    reports.

    Args:
        data (dict[str, Any]): Project data as read from the file.
    """
    # 1.0.0 opens a file only by this number. It says nothing about the format:
    # projects imported from ScanTailor Advanced can have the number of that file.
    data.pop("version", None)
    stored = data.setdefault("format", 0)
    if not isinstance(stored, int) or stored >= PROJECT_FORMAT:
        return
    for upgrade in _UPGRADES[max(stored, 0) :]:
        upgrade(data)
    data["format"] = PROJECT_FORMAT


def _to_format_1(data: ProjectData) -> None:
    _list_the_single_pdf_source(data)
    _mark_light_on_dark_as_chosen(data)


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


def _to_format_2(data: ProjectData) -> None:
    data.setdefault("stages", default_stage_list())


_UPGRADES: Final[tuple[Callable[[ProjectData], None], ...]] = (
    _to_format_1,
    _to_format_2,
)

PROJECT_FORMAT: Final = len(_UPGRADES)
