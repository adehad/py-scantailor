"""Finds what a project file holds that this version does not know.

The stored data is compared with the models it loads into, so a new field,
value or stage is known as soon as its model has it.
"""

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import Enum
from itertools import chain
from typing import Any

from scantailor.core.known_values import Loss, LostPart, read_known_values
from scantailor.core.project import LoadedProject, Project
from scantailor.core.project_migrations import PROJECT_FORMAT, STAGE_PARAMS_KEYS
from scantailor.core.stage_list import kept_stages, missing_name
from scantailor.core.stage_params import (
    STAGE_KEYS,
    StageDefaults,
    params_type,
)
from scantailor.core.stage_sequence import FilterStage, StageSequence

_LONGEST_SHOWN_TEXT = 40


class Place(Enum):
    """Where a project holds an unknown part, unless a known stage does."""

    FILE_FORMAT = "the number of the file format"
    PROJECT = "the data of the project"
    ALL_PAGES = "the settings that hold for all pages"
    UNKNOWN_STAGE = "a stage that this version cannot run"


@dataclass(frozen=True)
class UnknownPart:
    """Something in a project file that this version does not use.

    ``str`` gives a line of text about it.
    """

    place: Place | FilterStage
    """Where it is stored. A stage stands for its settings per page."""
    names: tuple[str, ...]
    """Names that lead to it, outermost first, as words to show.

    For an unknown stage that is the name of the stage.
    """
    loss: Loss = Loss.UNKNOWN_NAME
    """Why it is left out."""
    value: str | None = None
    """The rejected value as JSON, if it is short enough to show."""
    count: int | None = None
    """How many pages have it, or how many places in the data of the project; None where
    that says nothing.
    """
    kept: bool = False
    """Whether saving the project writes the part back as it was stored."""

    def __str__(self) -> str:
        """Describe the part in one line."""
        match self.place:
            case Place.FILE_FORMAT:
                return (
                    f"File format {self.value}. This version reads formats up to "
                    f"{PROJECT_FORMAT}."
                )
            case Place.PROJECT:
                places = "" if self.count is None else f" in {self._counted('place')}"
                return f"Project data {self._what}{places}"
            case Place.ALL_PAGES:
                return f"The project-wide setting {self._what}"
            case Place.UNKNOWN_STAGE:
                pages = (
                    ""
                    if self.count is None
                    else f", with settings for {self._counted('page')}"
                )
                kept = ", kept when saving" if self.kept else ""
                return f"The stage {self._what}{pages}{kept}"
            case stage:
                name = StageSequence().stage_name(stage)
                return f"{name}: the setting {self._what} on {self._counted('page')}"

    @property
    def _what(self) -> str:
        name = f'"{" > ".join(self.names)}"'
        if self.loss is Loss.UNKNOWN_NAME:
            return name
        if self.loss is Loss.REJECTED_ENTRY:
            return f"{name} has an entry this version cannot read"
        if self.value is None:
            return f"{name} has a value this version cannot read"
        return f"{name} has the unknown value {self.value}"

    def _counted(self, noun: str) -> str:
        return f"{self.count} {noun}" if self.count == 1 else f"{self.count} {noun}s"


def find_unknown_parts(loaded: LoadedProject) -> list[UnknownPart]:
    """List what this version does not know in a project.

    Args:
        loaded (LoadedProject): The project as it was read from its file.

    Returns:
        list[UnknownPart]: Each unknown part or value once; empty for a project
            that this version knows whole.
    """
    project = loaded.project
    return [
        *_newer_format(project.format),
        *_unknown_project_parts((*loaded.lost, *_lost_of_known_stages(project))),
        *_kept_stages(project),
        *_unreadable_stages(loaded.unreadable_stages),
        *_unknown_stage_settings(project),
        *_unknown_new_page_params(project),
        *_unknown_stage_defaults(project.stage_defaults),
    ]


def _newer_format(number: int) -> Iterator[UnknownPart]:
    if number > PROJECT_FORMAT:
        yield UnknownPart(
            Place.FILE_FORMAT, (), loss=Loss.REJECTED_VALUE, value=str(number)
        )


def _unknown_project_parts(lost: tuple[LostPart, ...]) -> Iterator[UnknownPart]:
    found = Counter((_unknown(Place.PROJECT, part), _can_repeat(part)) for part in lost)
    for (part, can_repeat), count in found.items():
        yield replace(part, count=count) if can_repeat else part


def _lost_of_known_stages(project: Project) -> Iterator[LostPart]:
    """Yield what saving leaves out of the entries of the stages this version has."""
    for entry in project.known_stages:
        if missing_name(entry) is None:
            for name, value in entry.unknown.items():
                yield LostPart(("stages", name), value, Loss.UNKNOWN_NAME)


def _can_repeat(part: LostPart) -> bool:
    return len(part.path) > 1 or part.loss is Loss.REJECTED_ENTRY


def _kept_stages(project: Project) -> Iterator[UnknownPart]:
    for key, name in kept_stages(project).items():
        entries = project.stage_params.get(key)
        yield UnknownPart(
            Place.UNKNOWN_STAGE,
            (_as_words(name),),
            count=len(entries) if entries else None,
            kept=True,
        )
    for entry in project.known_stages:
        if entry.id in STAGE_PARAMS_KEYS.values():
            yield UnknownPart(Place.UNKNOWN_STAGE, (_as_words(entry.id),), kept=True)


def _unreadable_stages(stages: dict[str, Any]) -> Iterator[UnknownPart]:
    for key in stages:
        yield UnknownPart(Place.UNKNOWN_STAGE, (_as_words(key),))


def _unknown_stage_settings(project: Project) -> Iterator[UnknownPart]:
    kept = kept_stages(project)
    for stage, key in STAGE_KEYS.items():
        if key in kept:
            continue
        model = params_type(stage)
        pages_with: Counter[UnknownPart] = Counter()
        for entry in chain(
            project.stage_params.get(key, ()), project.unlisted_params.get(key, ())
        ):
            lost = read_known_values(model, entry.params).lost
            pages_with.update({_unknown(stage, part) for part in lost})
        for part, count in pages_with.items():
            yield replace(part, count=count)


def _unknown_new_page_params(project: Project) -> Iterator[UnknownPart]:
    kept = kept_stages(project)
    for stage, key in STAGE_KEYS.items():
        if key in kept:
            continue
        values = project.new_page_params.get(key, {})
        for part in read_known_values(params_type(stage), values).lost:
            path = ("new_page_params", key, *part.path)
            yield _unknown(Place.ALL_PAGES, replace(part, path=path))


def _unknown_stage_defaults(defaults: dict[str, Any]) -> Iterator[UnknownPart]:
    lost = read_known_values(StageDefaults, defaults).lost
    yield from dict.fromkeys(_unknown(Place.ALL_PAGES, part) for part in lost)


def _unknown(place: Place | FilterStage, part: LostPart) -> UnknownPart:
    value = None
    if part.loss is Loss.REJECTED_VALUE and not isinstance(part.value, (dict, list)):
        shown = json.dumps(part.value, ensure_ascii=False)
        value = shown if len(shown) <= _LONGEST_SHOWN_TEXT else None
    return UnknownPart(place, tuple(map(_as_words, part.path)), part.loss, value)


def _as_words(name: str) -> str:
    if len(name) > _LONGEST_SHOWN_TEXT:
        name = name[: _LONGEST_SHOWN_TEXT - 1] + "\N{HORIZONTAL ELLIPSIS}"
    return name.replace("_", " ")
