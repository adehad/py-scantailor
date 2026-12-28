"""Reads stored data that may hold parts this version does not know.

A newer version can store a field that a model here lacks, or a value that a
model here rejects, such as another colour mode. Such a field is left out, and
such a value gives way to the default of its field.
"""

import typing
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from scantailor.core.models import Dpi, ImageId, PageId

# They say what the data around them belongs to, which no default can replace.
_IDENTITIES = (ImageId, PageId)


class Loss(Enum):
    """Why a stored part was left out."""

    UNKNOWN_NAME = "no field has this name"
    REJECTED_VALUE = "the default of its field replaced it"
    REJECTED_ENTRY = "it was taken out of its list"


@dataclass(frozen=True)
class LostPart:
    """A stored part that reading left out.

    Attributes:
        path: Names that lead to it, outermost first, without list positions.
        value: What was stored.
        loss: Why it was left out.
    """

    path: tuple[str, ...]
    value: Any
    loss: Loss


@dataclass(frozen=True)
class KnownValues[Model: BaseModel]:
    """Stored data as this version can use it.

    Attributes:
        model: The data read into its model.
        lost: What had to be left out.
    """

    model: Model
    lost: tuple[LostPart, ...] = ()


def read_known_values[Model: BaseModel](
    model: type[Model], data: dict[str, Any], *, required: Collection[str] = ()
) -> KnownValues[Model]:
    """Read data into a model, leaving out what the model does not know.

    A rejected value takes with it the smallest part around it that has a
    default or is an entry of a list that has one.

    No field may be a union that holds a model. Pydantic reports why each member
    fails, so an unknown name would take the whole value with it.

    Args:
        model (type[BaseModel]): The model to read.
        data (dict[str, Any]): The stored data, which is not changed.
        required (Collection[str]): Fields of the model whose default is no
            replacement for what was stored.

    Returns:
        KnownValues: The model and what was left out.

    Raises:
        ValueError: If a rejected value has no usable default.
    """
    lost: list[LostPart] = []
    while True:
        try:
            return KnownValues(model.model_validate(data, extra="forbid"), tuple(lost))
        except ValidationError as error:
            parts = _parts_to_drop(model, data, error, required)
            if not parts:
                raise
            lost += parts.values()
            # From the end, so that the positions of earlier list entries hold.
            for position in reversed(parts):
                data = _without(data, position)


# Dictionary keys and list indexes that lead to a stored part, outermost first.
_Position = tuple[int | str, ...]


def _without(holder: Any, position: _Position) -> Any:
    """Copy a dictionary or list without one part, copying only what holds it."""
    step, *rest = position
    kept = holder.copy()
    if rest:
        kept[step] = _without(holder[step], tuple(rest))
    else:
        del kept[step]
    return kept


def _parts_to_drop(
    model: type[BaseModel],
    data: dict[str, Any],
    error: ValidationError,
    required: Collection[str],
) -> dict[_Position, LostPart]:
    """Find each part to drop once, in stored order; empty if one may not go."""
    parts: dict[_Position, LostPart] = {}
    for detail in error.errors(include_url=False, include_context=False):
        location = detail["loc"]
        if detail["type"] == "extra_forbidden":
            found = _unknown_name(model, data, location)
        else:
            found = _rejected_part(model, data, location, required)
        if found is None:
            return {}
        position, part = found
        parts[position] = part
    return {
        position: part
        for position, part in parts.items()
        if not any(position[:length] in parts for length in range(len(position)))
    }


def _unknown_name(
    model: type[BaseModel], data: dict[str, Any], location: _Position
) -> tuple[_Position, LostPart]:
    """Follow a pydantic error location to a name that its model lacks."""
    annotation: Any = model
    value: Any = data
    path: tuple[str, ...] = ()
    position: _Position = ()
    *steps, name = location
    for step in steps:
        inner = _step_into(annotation, value, step)
        if inner is None:
            # A tag pydantic adds for a union member, which the data lacks.
            continue
        if inner.in_model:
            path = (*path, str(step))
        position = (*position, step)
        annotation, value = inner.annotation, value[step]
    lost = LostPart((*path, str(name)), value[name], Loss.UNKNOWN_NAME)
    return (*position, name), lost


def _rejected_part(
    model: type[BaseModel],
    data: dict[str, Any],
    location: _Position,
    required: Collection[str],
) -> tuple[_Position, LostPart] | None:
    """Follow a pydantic error location to the smallest part that may go.

    Args:
        model (type[BaseModel]): The model that rejected the data.
        data (dict[str, Any]): The data.
        location (_Position): Where pydantic found the error.
        required (Collection[str]): As for ``read_known_values``.

    Returns:
        tuple[_Position, LostPart] | None: The part and where it is, or None when
            nothing around the error may go.
    """
    annotation: Any = model
    value: Any = data
    path: tuple[str, ...] = ()
    part_path = path
    position: _Position = ()
    found: tuple[_Position, LostPart] | None = None
    has_default = False
    for step in location:
        inner = _step_into(annotation, value, step)
        if inner is None:
            # A tag pydantic adds for a union member, which the data lacks.
            continue
        if inner.names_owner:
            return None
        if inner.in_model:
            has_default = inner.has_default and (bool(path) or step not in required)
            path = part_path = (*path, str(step))
        elif isinstance(step, str):
            part_path = (*path, step)
        annotation = inner.annotation
        position = (*position, step)
        try:
            inside = value[step]
        except KeyError, IndexError:
            # Pydantic misses something here, which leaves nothing to drop.
            break
        if has_default and isinstance(step, str):
            found = position, LostPart(part_path, inside, Loss.REJECTED_VALUE)
        elif has_default and _is_model(annotation):
            found = position, LostPart(part_path, inside, Loss.REJECTED_ENTRY)
        if Dpi in _members(annotation):
            # One axis without the other is no resolution.
            break
        value = inside
    return found


def _is_model(annotation: Any) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


@dataclass(frozen=True)
class _Inner:
    annotation: Any
    in_model: bool = False
    has_default: bool = False
    names_owner: bool = False


def _step_into(annotation: Any, value: object, step: int | str) -> _Inner | None:
    for member in _members(annotation):
        arguments = typing.get_args(member)
        if _is_model(member):
            field = member.model_fields.get(str(step))
            if field is not None and isinstance(value, dict):
                return _Inner(
                    field.annotation,
                    in_model=True,
                    has_default=not field.is_required(),
                    names_owner=member in _IDENTITIES
                    or field.annotation in (Path, *_IDENTITIES),
                )
        elif isinstance(value, dict) and typing.get_origin(member) is dict:
            if step in value:
                return _Inner(arguments[1])
        elif isinstance(value, list) and arguments and isinstance(step, int):
            same = len(arguments) == 1 or arguments[1] is Ellipsis
            if same or step < len(arguments):
                return _Inner(arguments[0 if same else step])
    return None


def _members(annotation: Any) -> Iterator[Any]:
    """Yield the types a value of this type can have."""
    if typing.get_origin(annotation) is typing.Union:
        yield from typing.get_args(annotation)
    else:
        yield annotation
