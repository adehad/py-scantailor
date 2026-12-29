"""Persistence of per-page filter parameters inside a project file.

Every stage stores parameters that were set explicitly (by the user or by a
previous processing run). Only those are written out, so unset pages keep
following the stage defaults after a project is reopened.
"""

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from pydantic import BaseModel

from scantailor.core.known_values import read_known_values
from scantailor.core.models import Dpi, ImageId, PageId
from scantailor.core.project import StageParamsEntry
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.output.despeckle import DespeckleLevel
from scantailor.filters.page_layout.guide import Guide
from scantailor.filters.page_layout.params import ContentSize
from scantailor.filters.page_split.layout_type import LayoutType

STAGE_KEYS: dict[FilterStage, str] = {
    FilterStage.FIX_ORIENTATION: "fix_orientation",
    FilterStage.PAGE_SPLIT: "page_split",
    FilterStage.DESKEW: "deskew",
    FilterStage.SELECT_CONTENT: "select_content",
    FilterStage.PAGE_LAYOUT: "page_layout",
    FilterStage.OUTPUT: "output",
}

STAGE_DEFAULT_CHOICES: dict[str, tuple[str | bool, ...]] = {
    "page_split_layout_type": tuple(layout.value for layout in LayoutType),
    "output_color_mode": tuple(mode.value for mode in ColorMode),
    "output_despeckle_level": tuple(level.value for level in DespeckleLevel),
    "deskew_auto_oblique": (True, False),
    "deskew_content_based": (True, False),
    "page_layout_middle_rect_shown": (True, False),
}
"""The values each stage-wide default with a fixed set of them accepts."""


class StageDefaults(BaseModel):
    """Stage-wide values of a project; None leaves a stage's own default.

    :func:`collect_stage_defaults` writes them and :func:`apply_stage_defaults` reads
    them.
    """

    page_split_layout_type: LayoutType | None = None
    output_dpi: Dpi | None = None
    output_color_mode: ColorMode | None = None
    output_despeckle_level: DespeckleLevel | None = None
    page_detection_box: tuple[float, float] | None = None
    page_detection_tolerance: float | None = None
    deskew_auto_oblique: bool | None = None
    deskew_content_based: bool | None = None
    page_layout_frozen_aggregate_size: ContentSize | None = None
    page_layout_middle_rect_shown: bool | None = None
    page_layout_guides: list[Guide] | None = None


def params_type(stage: FilterStage) -> type[BaseModel]:
    """Return the model of what a project stores per page for a stage.

    Args:
        stage (FilterStage): The stage; Fix Orientation stores it per image.

    Returns:
        type[BaseModel]: The stage's Params class.
    """
    match stage:
        case FilterStage.FIX_ORIENTATION:
            from scantailor.filters.fix_orientation.params import Params
        case FilterStage.PAGE_SPLIT:
            from scantailor.filters.page_split.params import Params
        case FilterStage.DESKEW:
            from scantailor.filters.deskew.params import Params
        case FilterStage.SELECT_CONTENT:
            from scantailor.filters.select_content.params import Params
        case FilterStage.PAGE_LAYOUT:
            from scantailor.filters.page_layout.params import Params
        case FilterStage.OUTPUT:
            from scantailor.filters.output.params import Params
    return Params


def _dump(model: BaseModel) -> dict[str, Any]:
    """Dump a pydantic model to JSON-compatible data."""
    return model.model_dump(mode="json")


def _distinct_images(pages: Iterable[PageId]) -> list[ImageId]:
    """Return the images of the pages in first-seen order, without repeats."""
    return list(dict.fromkeys(page.image_id for page in pages))


def collect_stage_params(
    stages: StageSequence, pages: list[PageId]
) -> dict[str, list[StageParamsEntry]]:
    """Gather the explicitly set parameters of every stage.

    Args:
        stages (StageSequence): The stages whose settings are read.
        pages (list[PageId]): Pages of the project; parameters of other pages
            are not exported.

    Returns:
        dict[str, list[StageParamsEntry]]: Entries per stage key, omitting
            stages that have none.
    """
    result: dict[str, list[StageParamsEntry]] = {}

    orientation = stages.fix_orientation_filter.settings
    orientations = [
        StageParamsEntry(
            page=PageId(image_id=image_id),
            params=orientation.dump_params(image_id),
        )
        for image_id in _distinct_images(pages)
        if orientation.has_params(image_id)
    ]
    if orientations:
        result[STAGE_KEYS[FilterStage.FIX_ORIENTATION]] = orientations

    for stage in FilterStage:
        if stage is FilterStage.FIX_ORIENTATION:
            continue
        settings: Any = stages.filter_at(stage).settings
        entries = [
            StageParamsEntry(page=page, params=_dump(settings.get_params(page)))
            for page in pages
            if settings.is_params_set(page)
        ]
        if entries:
            result[STAGE_KEYS[stage]] = entries
    return result


def collect_effective_stage_params(
    stages: StageSequence, pages: Sequence[PageId]
) -> dict[str, list[dict[str, Any]]]:
    """Gather the parameters every page and stage would use, defaults included.

    Unlike :func:`collect_stage_params`, pages without explicit parameters are
    included with the values ``Settings.get_params`` falls back to, so a worker
    renders them the way the calling process would.

    Args:
        stages (StageSequence): The stages whose settings are read.
        pages (Sequence[PageId]): Pages to export.

    Returns:
        dict[str, list[dict[str, Any]]]: Entries per stage key, JSON-compatible.
    """
    entries = collect_stage_params(stages, list(pages))
    for stage in FilterStage:
        if stage is FilterStage.FIX_ORIENTATION:
            continue
        settings: Any = stages.filter_at(stage).settings
        entries[STAGE_KEYS[stage]] = [
            StageParamsEntry(
                page=page, params=settings.get_params(page).model_dump(mode="json")
            )
            for page in pages
        ]
    return {
        key: [entry.model_dump(mode="json") for entry in stage_entries]
        for key, stage_entries in entries.items()
    }


def apply_stage_params(
    stages: StageSequence, stage_params: dict[str, list[StageParamsEntry]]
) -> None:
    """Load exported parameters into the stages' settings.

    Args:
        stages (StageSequence): The stages to populate.
        stage_params (dict[str, list[StageParamsEntry]]): Output of
            :func:`collect_stage_params`, typically read from a project file.
            Unknown stage keys are ignored.

    Raises:
        pydantic.ValidationError: If an entry does not match its stage's Params.
    """
    _load_stage_params(
        stages, stage_params, lambda model, data: model.model_validate(data)
    )


def _load_stage_params(
    stages: StageSequence,
    stage_params: dict[str, list[StageParamsEntry]],
    read: Callable[[type[BaseModel], dict[str, Any]], BaseModel],
) -> None:
    """Load exported parameters, turning each entry into its model with ``read``."""
    orientation = stages.fix_orientation_filter.settings
    for entry in stage_params.get(STAGE_KEYS[FilterStage.FIX_ORIENTATION], []):
        params = read(params_type(FilterStage.FIX_ORIENTATION), entry.params)
        orientation.load_params(
            entry.page.image_id, params.model_dump(mode="json", exclude_none=True)
        )

    for stage in FilterStage:
        if stage is FilterStage.FIX_ORIENTATION:
            continue
        entries = stage_params.get(STAGE_KEYS[stage], [])
        if not entries:
            continue
        model = params_type(stage)
        settings: Any = stages.filter_at(stage).settings
        set_params: Callable[[PageId, BaseModel], None] = settings.set_params
        for entry in entries:
            set_params(entry.page, read(model, entry.params))


def restore_stages(
    defaults: dict[str, Any], stage_params: dict[str, list[StageParamsEntry]]
) -> StageSequence:
    """Build stages from saved settings, such as those of a project.

    A value this version does not know gives way to its default.

    Args:
        defaults (dict[str, Any]): As for :func:`apply_stage_defaults`.
        stage_params (dict[str, list[StageParamsEntry]]): As for
            :func:`apply_stage_params`.

    Returns:
        StageSequence: New stages holding the settings.

    Raises:
        ValueError: If a stored value is broken and has no default.
    """
    stages = StageSequence()
    # A changed deskew method marks the angles already there as found by the
    # other one, so the method comes before the angles.
    _set_stage_defaults(stages, read_known_values(StageDefaults, defaults).model)
    _load_stage_params(
        stages, stage_params, lambda model, data: read_known_values(model, data).model
    )
    return stages


def collect_stage_defaults(stages: StageSequence) -> dict[str, Any]:
    """Read the stage-wide values that pages without their own parameters use.

    Returns:
        dict[str, Any]: JSON-compatible values for :func:`apply_stage_defaults`.
    """
    output = stages.output_filter.settings
    select_content = stages.select_content_filter.settings
    layout = stages.page_layout_filter.settings
    frozen = layout.get_frozen_aggregate_hard_size_mm()
    return {
        "page_split_layout_type": (
            stages.page_split_filter.settings.get_default_layout_type().value
        ),
        "output_dpi": output.get_default_dpi().model_dump(mode="json"),
        "output_color_mode": output.get_default_color_mode().value,
        "output_despeckle_level": output.get_default_despeckle_level().value,
        "page_detection_box": list(select_content.get_page_detection_box()),
        "page_detection_tolerance": select_content.get_page_detection_tolerance(),
        "deskew_auto_oblique": stages.deskew_filter.auto_oblique_default,
        "deskew_content_based": stages.deskew_filter.content_based,
        "page_layout_frozen_aggregate_size": (
            None if frozen is None else frozen.model_dump(mode="json")
        ),
        "page_layout_middle_rect_shown": layout.is_middle_rect_shown(),
        "page_layout_guides": [
            guide.model_dump(mode="json") for guide in layout.get_guides()
        ],
    }


def apply_stage_defaults(stages: StageSequence, defaults: dict[str, Any]) -> None:
    """Install stage-wide values into the stages' settings.

    Args:
        stages (StageSequence): The stages to populate.
        defaults (dict[str, Any]): Output of :func:`collect_stage_defaults`. A
            missing key leaves that default as it is, so partial data (from a
            C++ project, or a file saved before a key existed) is accepted.

    Raises:
        ValueError: If a stored value is not valid for its setting.
    """
    _set_stage_defaults(stages, StageDefaults.model_validate(defaults))


def _set_stage_defaults(stages: StageSequence, defaults: StageDefaults) -> None:
    output = stages.output_filter.settings
    select_content = stages.select_content_filter.settings
    layout = stages.page_layout_filter.settings
    if defaults.page_split_layout_type is not None:
        stages.page_split_filter.settings.set_default_layout_type(
            defaults.page_split_layout_type
        )
    if defaults.output_dpi is not None:
        output.set_default_dpi(defaults.output_dpi)
    if defaults.output_color_mode is not None:
        output.set_default_color_mode(defaults.output_color_mode)
    if defaults.output_despeckle_level is not None:
        output.set_default_despeckle_level(defaults.output_despeckle_level)
    if defaults.page_detection_box is not None:
        select_content.set_page_detection_box(*defaults.page_detection_box)
    if defaults.page_detection_tolerance is not None:
        select_content.set_page_detection_tolerance(defaults.page_detection_tolerance)
    if defaults.deskew_auto_oblique is not None:
        stages.deskew_filter.auto_oblique_default = defaults.deskew_auto_oblique
    if defaults.deskew_content_based is not None:
        stages.deskew_filter.content_based = defaults.deskew_content_based
    if defaults.page_layout_frozen_aggregate_size is not None:
        layout.restore_frozen_aggregate_hard_size_mm(
            defaults.page_layout_frozen_aggregate_size
        )
    if defaults.page_layout_middle_rect_shown is not None:
        layout.set_middle_rect_shown(defaults.page_layout_middle_rect_shown)
    if defaults.page_layout_guides is not None:
        layout.set_guides(defaults.page_layout_guides)
