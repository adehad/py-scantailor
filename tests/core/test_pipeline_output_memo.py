"""A render that starts from the page's last one equals a render from scratch."""

from collections.abc import Callable, Iterator
from enum import Enum
from functools import reduce
from operator import attrgetter, getitem
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel, ValidationError

from scantailor.core import pipeline
from scantailor.core.debug_images import DebugImages
from scantailor.core.models import ImageId, OrthogonalRotation, PageId, SubPage
from scantailor.core.pipeline import (
    OutputMemo,
    PipelineOptions,
    PipelineResult,
    process_page,
)
from scantailor.core.stage_sequence import StageSequence
from scantailor.filters.fix_orientation.image_trim import ImageTrim
from scantailor.filters.output import generator, post_deskew
from scantailor.filters.output.params import Params
from scantailor.filters.page_split.layout_type import LayoutType
from scantailor.filters.select_content.content_box import ContentBox

PAGE = PageId(image_id=ImageId(file_path=Path("memo.tif")))
SIZE = 360
_ZONE = {"points": ((150, 60), (320, 60), (320, 130), (150, 130))}
_PICTURE_ZONE = _ZONE | {"properties": {"layer": "painter2"}}
_AUTO_ZONE = _ZONE | {"properties": {"layer": "painter2", "category": "auto"}}

# Settings by dotted name.
type _Values = dict[str, Any]
_SETTINGS: _Values = {
    "output_dpi": {"horizontal": 300, "vertical": 300},
    "black_on_white_set_manually": True,
    "dewarping.mode": "manual",
    "distortion_model": {
        "top": ((20, 40), (180, 58), (340, 56)),
        "bottom": ((20, 320), (340, 336)),
    },
    "color_common.wiener_coef": 0.2,
    "color_common.fill_margins": False,
    "color_common.filling_color": "black",
}
_MIXED: _Values = {"color_mode": "mixed"}
_RECTANGULAR = _MIXED | {
    "picture_shape.shape": "rectangular",
    "auto_picture_zones_shape": {"shape": "rectangular"},
    "picture_zones": (_AUTO_ZONE,),
}
_SPLIT = _MIXED | {"splitting.split_output": True}
_COLOR_FOREGROUND = _SPLIT | {"splitting.color_foreground": True}
_SEGMENTED: _Values = {"binarization.color_segmenter.enabled": True}
# What settings need before they do anything, by the start of their names. The
# first match counts.
_NEEDS: dict[str, _Values] = {
    "binarization.window_size": {"binarization.method": "sauvola"},
    "binarization.sauvola": {"binarization.method": "sauvola"},
    "binarization.wolf": {"binarization.method": "wolf"},
    "binarization.bradley": {"binarization.method": "bradley"},
    "binarization.edge_div": {"binarization.method": "edgediv"},
    "binarization.color_segmenter": _SEGMENTED,
    "black_on_white_set_manually": {"black_on_white": False},
    "color_common.fill_outside_page_box": {"black_on_white": False},
    "color_common.normalize_illumination": _COLOR_FOREGROUND
    | {"picture_zones": (_ZONE | {"properties": {"layer": "background"}},)},
    "color_common.posterization": _SEGMENTED
    | {"color_common.posterization.enabled": True},
    "dewarp_min_span_percent": {"dewarping.mode": "auto"},
    "picture_shape.sensitivity": _RECTANGULAR,
    "picture_shape": _MIXED,
    "picture_zones": _MIXED,
    "auto_picture_zones_shape": _RECTANGULAR,
    "splitting.original_background": _SPLIT,
    "splitting": _COLOR_FOREGROUND,
}
# Settings whose other value has to be spelled out.
_OTHER_VALUES: _Values = {
    "color_mode": "mixed",
    "despeckle_level": "aggressive",
    "despeckle_factor": 2.5,
    "binarization.wolf_lower_bound": 220,
    "dewarp_min_span_percent": 100,
    "distortion_model": {
        "top": ((20, 40), (180, 30), (340, 40)),
        "bottom": ((20, 330), (340, 330)),
    },
    "picture_zones": (_PICTURE_ZONE,),
    "fill_zones": (_ZONE | {"properties": {"color": (200, 9, 9)}},),
    "auto_picture_zones_shape": {"sensitivity": 50},
}
# Output measures this angle anew in every render.
_MEASURED = "dewarping.post_deskew_angle"


def _scan() -> NDArray[np.uint8]:
    """A square unevenly lit colour page with text, specks and a photograph."""
    rng = np.random.default_rng(5)
    light = np.linspace(190, 245, SIZE, dtype=np.float32)
    page = np.stack([np.tile(light, (SIZE, 1)) - tint for tint in (18, 6, 0)], axis=-1)
    page = page.astype(np.uint8)
    inks = ((120, 40, 30), (40, 135, 40), (30, 40, 130))
    for line, top in enumerate(range(60, 210, 24)):
        font, ink = cv2.FONT_HERSHEY_SIMPLEX, inks[line % 3]
        cv2.putText(page, "Reused steps", (40, top), font, 0.9, ink, 2)
    page[240:320, 100:260] = rng.integers(40, 200, (80, 160, 3), dtype=np.uint8)
    for size in range(1, 9):
        page[60 + 20 * size :, 290:][:size, :size] = 40
    return page


SCAN = _scan()


def _stages(**changes: object) -> StageSequence:
    """Stages with settled geometry and settings that leave few others idle.

    The page is trimmed, has margins, is turned a little and dewarped by hand, so
    its outline and its fill colour show.
    """
    stages = StageSequence()
    trim = ImageTrim(enabled=True, left=30, top=50, right=30, bottom=30)
    stages.fix_orientation_filter.set_trim(PAGE.image_id, trim)
    stages.page_split_filter.set_layout_type(PAGE, LayoutType.SINGLE_PAGE_UNCUT)
    stages.deskew_filter.set_manual_angle(PAGE, 1.0)
    stages.select_content_filter.set_manual_content(
        PAGE, ContentBox(x=30, y=30, width=300, height=300)
    )
    stages.page_layout_filter.set_uniform_margins(PAGE, 3.0)
    _change(stages, _SETTINGS | changes)
    return stages


def _change(stages: StageSequence, changes: _Values) -> None:
    """Give settings, by dotted name, other values."""
    values = stages.output_filter.get_params(PAGE).model_dump()
    for setting, value in changes.items():
        *parents, name = setting.split(".")
        reduce(getitem, parents, values)[name] = value
    stages.output_filter.set_params(PAGE, Params.model_validate(values))


@pytest.fixture(autouse=True)
def skew_after_dewarping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Find a skew after dewarping, which the page is too small to show clearly."""
    monkeypatch.setattr(post_deskew, "find_post_deskew_angle", lambda gray: 2.0)


def _render(
    stages: StageSequence, memo: OutputMemo | None, page: PageId = PAGE, **options
) -> PipelineResult:
    settings: dict[str, Any] = {
        "dpi": 300.0,
        "keep_output_extras": True,
        "source_key": "scan",
        "output_memo": memo,
    }
    return process_page(SCAN, page, stages, PipelineOptions(**settings | options))


def _different(one: PipelineResult, other: PipelineResult) -> list[str]:
    """Names of the pictures two renders do not have in common."""
    mine, theirs = _pictures(one), _pictures(other)
    return [name for name in mine if not np.array_equal(mine[name], theirs[name])]


def _pictures(result: PipelineResult) -> _Values:
    extras, split = result.output_extras, result.split
    extra_names = ("page", "despeckle_source", "picture_mask")
    split_names = ("foreground", "background", "original_background")
    return (
        {"image": result.image}
        | {name: getattr(extras, name) for name in extra_names}
        | {name: getattr(split, name, None) for name in split_names}
    )


def _assert_same_as_fresh(stages: StageSequence, memo: OutputMemo) -> PipelineResult:
    """Render with ``memo`` and without, compare, and return the latter."""
    reused, fresh = _render(stages, memo), _render(stages, None)

    assert _different(reused, fresh) == []
    assert reused.metadata["OUTPUT"] == fresh.metadata["OUTPUT"]
    assert reused.distortion_model == fresh.distortion_model
    return fresh


def _settings(model: type[BaseModel], prefix: str = "") -> Iterator[str]:
    """Dotted names of every setting of a model, down to plain values."""
    for name, info in model.model_fields.items():
        kind = info.annotation
        nested = isinstance(kind, type) and issubclass(kind, BaseModel)
        if nested and prefix + name not in _OTHER_VALUES:
            yield from _settings(kind, f"{prefix}{name}.")
        else:
            yield prefix + name


def _change_to_other_value(stages: StageSequence, setting: str) -> None:
    """Give one setting another valid value."""
    current = attrgetter(setting)(stages.output_filter.get_params(PAGE))
    if setting in _OTHER_VALUES:
        candidates = [_OTHER_VALUES[setting]]
    elif isinstance(current, bool):
        candidates = [not current]
    elif isinstance(current, Enum):
        candidates = [member for member in type(current) if member != current]
    else:
        candidates = [current + 30, current + 0.4, current / 2]
    for candidate in candidates:
        try:
            return _change(stages, {setting: candidate})
        except ValidationError:
            continue
    pytest.fail(f"add another value of {setting} to _OTHER_VALUES")


@pytest.mark.parametrize("setting", [s for s in _settings(Params) if s != _MEASURED])
def test_a_render_after_changing_any_setting_equals_a_fresh_one(setting: str) -> None:
    needs = [needed for name, needed in _NEEDS.items() if setting.startswith(name)]
    stages, memo = _stages(**(needs[0] if needs else {})), OutputMemo()
    before = _render(stages, memo)
    # Otherwise the next render starts from the source and proves nothing.
    assert memo.last is not None
    assert memo.last.params == stages.output_filter.get_params(PAGE)
    _change_to_other_value(stages, setting)

    after = _assert_same_as_fresh(stages, memo)

    assert _different(before, after), f"add to _NEEDS what makes {setting} show"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            lambda s: s.fix_orientation_filter.set_rotation(
                PAGE.image_id, OrthogonalRotation(degrees=180)
            ),
            id="turned upside down",
        ),
        pytest.param(
            lambda s: s.page_split_filter.set_manual_split(PAGE, SIZE, SIZE, 200.0),
            id="split",
        ),
        pytest.param(lambda s: s.deskew_filter.set_manual_angle(PAGE, 2.0), id="skew"),
        pytest.param(
            lambda s: s.select_content_filter.set_manual_content(
                PAGE, ContentBox(x=50, y=40, width=250, height=280)
            ),
            id="content",
        ),
        pytest.param(
            lambda s: s.page_layout_filter.set_uniform_margins(PAGE, 3.0), id="margins"
        ),
    ],
)
def test_a_render_after_changing_the_geometry_or_changing_it_back_is_a_fresh_one(
    change: Callable[[StageSequence], object],
) -> None:
    before, after, memo = _stages(), _stages(), OutputMemo()
    change(after)
    _render(before, memo)

    _assert_same_as_fresh(after, memo)
    _assert_same_as_fresh(before, memo)


_NORMALIZE = "normalize_illumination_gray"


class _Calls:
    """Records which of the watched steps ran."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.ran: list[str] = []
        self._watch(monkeypatch, pipeline, "render_transformed")
        for name in (
            _NORMALIZE,
            "_wiener_gray",
            "_smooth_gray",
            "detect_picture_mask",
            "_binarize",
            "_morphological_smooth",
            "despeckle_image",
        ):
            self._watch(monkeypatch, generator, name)

    def _watch(self, monkeypatch: pytest.MonkeyPatch, module: Any, name: str) -> None:
        step = getattr(module, name)

        def watched(*args: Any, **kwargs: Any) -> Any:
            self.ran.append(name)
            return step(*args, **kwargs)

        monkeypatch.setattr(module, name, watched)


_DESPECKLE = {"despeckle_level": "aggressive"}
_THRESHOLD = {"binarization.method": "sauvola"}
_NEW_INK = ["_binarize", "_morphological_smooth", "despeckle_image"]


@pytest.mark.parametrize(
    ("mode", "change", "expected"),
    [
        ("bw", _DESPECKLE, ["despeckle_image"]),
        ("bw", _THRESHOLD, _NEW_INK),
        ("mixed", _DESPECKLE, [_NORMALIZE, "despeckle_image"]),
        ("mixed", _THRESHOLD, [_NORMALIZE, "_wiener_gray", "_smooth_gray", *_NEW_INK]),
    ],
)
def test_an_edit_runs_only_the_steps_it_changes(
    monkeypatch: pytest.MonkeyPatch, mode: str, change: _Values, expected: list[str]
) -> None:
    stages = _stages(**{"color_mode": mode, "dewarping.mode": "off"})
    memo = OutputMemo()
    _render(stages, memo)
    _change(stages, change)
    fresh = _render(stages, None)
    calls = _Calls(monkeypatch)

    reused = _render(stages, memo)

    assert calls.ran == expected
    assert _different(reused, fresh) == []


_RIGHT_HALF = PageId(image_id=PAGE.image_id, sub_page=SubPage.RIGHT_PAGE)


@pytest.mark.parametrize(
    ("page", "source_key"), [(PAGE, "replaced scan"), (_RIGHT_HALF, "scan")]
)
def test_other_pixels_or_another_page_start_from_the_source(
    monkeypatch: pytest.MonkeyPatch, page: PageId, source_key: str
) -> None:
    stages, memo = _stages(), OutputMemo()
    _render(stages, memo)
    calls = _Calls(monkeypatch)

    _render(stages, memo, page, source_key=source_key)

    assert "render_transformed" in calls.ran


@pytest.mark.parametrize("option", ["debug_images", "source_key"])
def test_debug_images_or_no_source_key_neither_read_nor_replace_the_kept_steps(
    monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    stages, memo = _stages(), OutputMemo()
    _render(stages, memo)
    kept = memo.last
    calls = _Calls(monkeypatch)

    with DebugImages() as images:
        value = images if option == "debug_images" else None
        _render(stages, memo, **{option: value})

    assert {"render_transformed", "_smooth_gray", "_binarize"} <= set(calls.ran)
    assert memo.last is kept


def test_kept_arrays_cannot_be_written_to() -> None:
    memo = OutputMemo()

    result = _render(_stages(), memo)

    assert memo.last is not None and result.output_extras is not None
    for array in (memo.last.gray, memo.last.ink, result.output_extras.page):
        assert array is not None and not array.flags.writeable
