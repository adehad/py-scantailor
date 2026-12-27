from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

import pytest
from pydantic import Field

from scantailor_plugin import PluginError, PluginSettings
from scantailor_plugin.settings import (
    BoolSetting,
    ChoiceSetting,
    NumberSetting,
    PathSetting,
    TextSetting,
    check_settings,
    describe_settings,
)


class Speed(Enum):
    FAST = "fast"
    BEST = "best"


class EveryType(PluginSettings):
    enabled: bool = True
    language: Literal["eng", "ara"] = "eng"
    speed: Speed = Speed.BEST
    confidence: Annotated[float, Field(ge=0, le=1, title="Lowest confidence")] = 0.6
    passes: int = Field(default=2, ge=1, description="More is slower")
    prefix: str = ""
    model: Path = Path("model.bin")


def test_each_supported_type_becomes_its_own_setting():
    assert describe_settings(EveryType) == [
        BoolSetting(name="enabled", title="Enabled", default=True),
        ChoiceSetting(
            name="language", title="Language", default="eng", choices=["eng", "ara"]
        ),
        ChoiceSetting(
            name="speed", title="Speed", default="best", choices=["fast", "best"]
        ),
        NumberSetting(
            name="confidence",
            title="Lowest confidence",
            default=0.6,
            whole=False,
            minimum=0,
            maximum=1,
        ),
        NumberSetting(
            name="passes",
            title="Passes",
            description="More is slower",
            default=2,
            whole=True,
            minimum=1,
        ),
        TextSetting(name="prefix", title="Prefix", default=""),
        PathSetting(name="model", title="Model", default="model.bin"),
    ]


def test_an_infinite_limit_is_no_limit():
    class Unlimited(PluginSettings):
        scale: float = Field(default=1, ge=float("-inf"), le=5)

    (field,) = describe_settings(Unlimited)

    assert isinstance(field, NumberSetting)
    assert (field.minimum, field.maximum) == (None, 5)


class NoDefault(PluginSettings):
    language: str


class Unsupported(PluginSettings):
    sizes: tuple[int, ...] = ()


class ExclusiveLimit(PluginSettings):
    scale: float = Field(default=1, gt=0)


class LimitedText(PluginSettings):
    prefix: str = Field(default="", max_length=3)


class NumberChoices(PluginSettings):
    level: Literal[1, 2] = 1


class DefaultOutsideLimits(PluginSettings):
    passes: int = Field(default=0, ge=1)


class TextForNumber(PluginSettings):
    confidence: Annotated[float, Field(ge=0, le=1)] = "0.6"  # type: ignore[assignment]


class TextForPath(PluginSettings):
    model: Path = "model.bin"  # type: ignore[assignment]


class DefaultOutsideChoices(PluginSettings):
    language: Literal["eng", "ara"] = "fra"  # type: ignore[assignment]


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (NoDefault, "'language' needs a default"),
        (Unsupported, "'sizes' has type"),
        (ExclusiveLimit, "'scale' uses"),
        (LimitedText, "'prefix' uses"),
        (NumberChoices, "'level' must all be strings"),
        (DefaultOutsideLimits, "'passes' must be at least 1"),
        (TextForNumber, "'confidence' is '0.6', which is not of its type float"),
        (TextForPath, "'model' is 'model.bin', which is not of its type Path"),
        (DefaultOutsideChoices, "'language' is 'fra', which is not of its type Lit"),
    ],
)
def test_a_setting_without_a_matching_control_is_refused_by_name(settings, message):
    with pytest.raises(PluginError, match=message):
        describe_settings(settings)


def test_unset_values_take_their_defaults():
    checked = check_settings(describe_settings(EveryType), {"passes": 5})

    assert checked == {
        "enabled": True,
        "language": "eng",
        "speed": "best",
        "confidence": 0.6,
        "passes": 5,
        "prefix": "",
        "model": "model.bin",
    }


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"colour": "red"}, "unknown setting 'colour'"),
        ({"enabled": 1}, "true or false"),
        ({"language": "fra"}, "one of eng, ara"),
        ({"confidence": 1.5}, "at most 1"),
        ({"confidence": float("nan")}, "finite"),
        ({"confidence": True}, "must be a number"),
        ({"passes": 2.5}, "whole number"),
    ],
)
def test_a_value_the_plugin_would_reject_is_refused(values, message):
    with pytest.raises(PluginError, match=message):
        check_settings(describe_settings(EveryType), values)
