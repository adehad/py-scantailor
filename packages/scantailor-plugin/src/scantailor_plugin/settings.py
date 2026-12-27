"""Settings of a plugin, and how its manifest describes them."""

import json
import math
from collections.abc import Iterable, Mapping
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import annotated_types
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from pydantic.fields import FieldInfo

from .errors import PluginError
from .models import PluginModel


class PluginSettings(BaseModel):
    """Base class for a plugin's settings. Every setting needs a default."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class _Setting(PluginModel):
    name: str
    title: str
    description: str = ""


class BoolSetting(_Setting):
    """A checkbox."""

    type: Literal["bool"] = "bool"
    default: bool

    def problem_with(self, value: object) -> str | None:
        """Say why a value is not accepted, or return None when it is."""
        return None if isinstance(value, bool) else "must be true or false"


class ChoiceSetting(_Setting):
    """A drop-down."""

    type: Literal["choice"] = "choice"
    default: str
    choices: list[str]

    def problem_with(self, value: object) -> str | None:
        """Say why a value is not accepted, or return None when it is."""
        if value in self.choices:
            return None
        return f"must be one of {', '.join(self.choices)}"


class NumberSetting(_Setting):
    """A number box, with a slider when both limits are set."""

    type: Literal["number"] = "number"
    default: int | float
    whole: bool
    minimum: int | float | None = None
    maximum: int | float | None = None

    def problem_with(self, value: object) -> str | None:
        """Say why a value is not accepted, or return None when it is."""
        if isinstance(value, bool) or not isinstance(value, int | float):
            return "must be a number"
        if not math.isfinite(value):
            return "must be a finite number"
        if self.whole and not isinstance(value, int):
            return "must be a whole number"
        if self.minimum is not None and value < self.minimum:
            return f"must be at least {self.minimum}"
        if self.maximum is not None and value > self.maximum:
            return f"must be at most {self.maximum}"
        return None


class TextSetting(_Setting):
    """A text box."""

    type: Literal["text"] = "text"
    default: str

    def problem_with(self, value: object) -> str | None:
        """Say why a value is not accepted, or return None when it is."""
        return None if isinstance(value, str) else "must be text"


class PathSetting(_Setting):
    """A text box with a Browse button."""

    type: Literal["path"] = "path"
    default: str

    def problem_with(self, value: object) -> str | None:
        """Say why a value is not accepted, or return None when it is."""
        return None if isinstance(value, str) else "must be a path"


Setting = Annotated[
    Union[BoolSetting, ChoiceSetting, NumberSetting, TextSetting, PathSetting],  # noqa: UP007
    Field(discriminator="type"),
]


def describe_settings(settings: type[PluginSettings]) -> list[Setting]:
    """List a settings class the way the manifest does.

    Args:
        settings (type[PluginSettings]): The plugin's settings class.

    Returns:
        One entry per setting, in the order the class declares them.

    Raises:
        PluginError: When a setting has no default or ScanTailor has no control
            for its type.
    """
    return [_describe(name, info) for name, info in settings.model_fields.items()]


def check_settings(
    fields: Iterable[Setting], values: Mapping[str, Any]
) -> dict[str, Any]:
    """Check setting values against a manifest and fill in the defaults.

    Args:
        fields (Iterable[Setting]): The manifest's settings.
        values (Mapping[str, Any]): Chosen values by setting name.

    Returns:
        A value for every setting.

    Raises:
        PluginError: When a name is unknown or a value is not accepted.
    """
    known = list(fields)
    for problem in find_problems(known, values).values():
        raise PluginError(problem)
    return {field.name: values.get(field.name, field.default) for field in known}


def find_problems(
    fields: Iterable[Setting], values: Mapping[str, Any]
) -> dict[str, str]:
    """Say which setting values a manifest does not accept.

    Args:
        fields (Iterable[Setting]): The manifest's settings.
        values (Mapping[str, Any]): Chosen values by setting name.

    Returns:
        The reason for each refused value, by setting name.
    """
    known = {field.name: field for field in fields}
    problems: dict[str, str] = {}
    for name, value in values.items():
        if name not in known:
            problems[name] = f"unknown setting {name!r}"
            continue
        problem = known[name].problem_with(value)
        if problem is not None:
            problems[name] = f"setting {name!r} {problem}, got {value!r}"
    return problems


def parse_settings(
    fields: Iterable[Setting], assignments: Iterable[str]
) -> dict[str, Any]:
    """Read setting values typed on a command line.

    Args:
        fields (Iterable[Setting]): The manifest's settings.
        assignments (Iterable[str]): Texts of the form NAME=VALUE.

    Returns:
        The values by setting name, not yet checked.

    Raises:
        PluginError: When a text has no equals sign.
    """
    types = {field.name: field.type for field in fields}
    values: dict[str, Any] = {}
    for assignment in assignments:
        name, equals, text = assignment.partition("=")
        if not equals:
            raise PluginError(f"{assignment!r} is not of the form NAME=VALUE")
        values[name] = _parse(types.get(name), text)
    return values


def _parse(kind: str | None, text: str) -> Any:
    if kind not in ("bool", "number"):
        return text
    try:
        return json.loads(text.lower())
    except ValueError:
        return text


def _describe(name: str, info: FieldInfo) -> Setting:
    if info.is_required() or info.default_factory is not None:
        raise PluginError(f"setting {name!r} needs a default value")
    common: dict[str, Any] = {
        "name": name,
        "title": info.title or name.replace("_", " ").capitalize(),
        "description": info.description or "",
    }
    kind = info.annotation
    _check_type(name, kind, info.default)
    if kind is int or kind is float:
        minimum, maximum = _limits(name, info.metadata)
        field: Setting = NumberSetting(
            **common,
            default=info.default,
            whole=kind is int,
            minimum=minimum,
            maximum=maximum,
        )
    elif info.metadata:
        raise _unsupported_limit(name, info.metadata[0])
    elif kind is bool:
        field = BoolSetting(**common, default=info.default)
    elif kind is str:
        field = TextSetting(**common, default=info.default)
    elif kind is Path:
        field = PathSetting(**common, default=str(info.default))
    else:
        field = _describe_choice(name, kind, info.default, common)
    problem = field.problem_with(field.default)
    if problem is not None:
        raise PluginError(f"the default of setting {name!r} {problem}")
    return field


def _check_type(name: str, kind: Any, default: Any) -> None:
    """Refuse a default that a type checker would refuse, since pydantic does not."""
    try:
        TypeAdapter(kind).validate_python(default, strict=True)
    except ValidationError:
        type_name = kind.__name__ if isinstance(kind, type) else str(kind)
        raise PluginError(
            f"the default of setting {name!r} is {default!r}, which is not of its type "
            f"{type_name.removeprefix('typing.')}"
        ) from None


def _describe_choice(
    name: str, kind: Any, default: Any, common: dict[str, Any]
) -> ChoiceSetting:
    if get_origin(kind) is Literal:
        choices = list(get_args(kind))
    elif isinstance(kind, type) and issubclass(kind, Enum):
        choices = [member.value for member in kind]
        default = default.value
    else:
        raise PluginError(
            f"setting {name!r} has type {kind}, which has no control. Use bool, int, "
            "float, str, Path, a Literal of strings or an Enum with string values"
        )
    if not all(isinstance(choice, str) for choice in choices):
        raise PluginError(f"the choices of setting {name!r} must all be strings")
    return ChoiceSetting(**common, default=default, choices=choices)


def _limits(name: str, metadata: Iterable[Any]) -> tuple[Any, Any]:
    minimum = maximum = None
    for limit in metadata:
        if isinstance(limit, annotated_types.Ge):
            minimum = limit.ge
        elif isinstance(limit, annotated_types.Le):
            maximum = limit.le
        else:
            raise _unsupported_limit(name, limit)
    return _finite(minimum), _finite(maximum)


def _finite(limit: Any) -> Any:
    # JSON has no infinity, and an infinite limit allows everything anyway.
    return None if isinstance(limit, float) and math.isinf(limit) else limit


def _unsupported_limit(name: str, limit: Any) -> PluginError:
    return PluginError(
        f"setting {name!r} uses {limit!r}, which the settings panel cannot apply. "
        "Only ge and le on numbers are supported"
    )
