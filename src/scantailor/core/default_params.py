"""Default parameters for all filter stages.

This module provides the DefaultParams class which stores default parameter
values for each stage of the ScanTailor processing pipeline. These defaults
are applied when processing new pages.
"""

from collections.abc import Iterable
from typing import Any, Self

from pydantic import BaseModel, Field

from scantailor.core.models import (
    Dpi,
    ImageId,
    Margins,
    OrthogonalRotation,
    PageId,
    SubPage,
)
from scantailor.core.settings import Units
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.dewarping import DEFAULT_MIN_SPAN_PERCENT
from scantailor.filters.deskew.params import AutoManualMode as DeskewMode
from scantailor.filters.deskew.params import Params as DeskewParams
from scantailor.filters.output.binarization import BinarizationOptions
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.output.color_options import ColorCommonOptions
from scantailor.filters.output.despeckle import DespeckleLevel
from scantailor.filters.output.dewarping_options import DewarpingOptions
from scantailor.filters.output.params import Params as OutputParams
from scantailor.filters.output.picture_shape import PictureShapeOptions
from scantailor.filters.output.splitting_options import SplittingOptions
from scantailor.filters.page_layout.alignment import Alignment
from scantailor.filters.page_layout.params import Params as PageLayoutParams
from scantailor.filters.page_split.layout_type import LayoutType
from scantailor.filters.page_split.params import Params as PageSplitParams
from scantailor.filters.select_content.content_box import PhysicalSize
from scantailor.filters.select_content.detection import (
    ContentDetectionMode,
    PageDetectionMode,
)
from scantailor.filters.select_content.params import Params as SelectContentParams


class FixOrientationDefaults(BaseModel):
    """Default parameters for the Fix Orientation filter."""

    image_rotation: OrthogonalRotation = Field(default_factory=OrthogonalRotation)
    """Default rotation to apply (0, 90, 180, 270 degrees)."""


class DeskewDefaults(BaseModel):
    """Default parameters for the Deskew filter."""

    deskew_angle_deg: float = Field(default=0.0, ge=-45.0, le=45.0)
    """Default deskew angle in degrees."""
    mode: DeskewMode = DeskewMode.AUTO
    """Default mode (AUTO or MANUAL)."""
    auto_oblique: bool = False
    """Whether pages detect their oblique (shear) correction.

    Off leaves new pages unsheared.
    """

    def to_params(self) -> DeskewParams:
        """Convert to filter Params instance."""
        return DeskewParams(
            deskew_angle_deg=self.deskew_angle_deg,
            mode=self.mode,
            oblique_mode=DeskewMode.AUTO if self.auto_oblique else DeskewMode.MANUAL,
            redetect_oblique=self.auto_oblique,
        )


class PageSplitDefaults(BaseModel):
    """Default parameters for the Page Split filter."""

    layout_type: LayoutType = LayoutType.AUTO_LAYOUT_TYPE
    """Default layout type for page splitting."""

    def to_params(self) -> PageSplitParams:
        """Convert to filter Params instance."""
        return PageSplitParams(layout_type=self.layout_type)


class SelectContentDefaults(BaseModel):
    """Default parameters for the Select Content filter."""

    page_rect_size_mm: PhysicalSize = Field(
        default_factory=lambda: PhysicalSize(width_mm=210.0, height_mm=297.0)  # A4
    )
    """Default page size in millimeters (A4 by default)."""
    content_detection_mode: ContentDetectionMode = ContentDetectionMode.AUTO
    """Default content detection mode."""
    page_detection_mode: PageDetectionMode = PageDetectionMode.DISABLED
    """Default page detection mode."""
    fine_tune_corners: bool = False
    """Whether to enable corner fine-tuning."""

    def to_params(self) -> SelectContentParams:
        """Convert to filter Params instance."""
        return SelectContentParams(
            content_detection_mode=self.content_detection_mode,
            page_detection_mode=self.page_detection_mode,
            fine_tune_corners=self.fine_tune_corners,
        )


class PageLayoutDefaults(BaseModel):
    """Default parameters for the Page Layout filter."""

    hard_margins_mm: Margins = Field(
        default_factory=lambda: Margins(left=10.0, right=10.0, top=5.0, bottom=5.0)
    )
    """Default margins in millimeters."""
    alignment: Alignment = Field(default_factory=Alignment.centered)
    """Default content alignment."""
    auto_margins: bool = False
    """Whether to auto-calculate margins."""

    def to_params(self) -> PageLayoutParams:
        """Convert to filter Params instance."""
        return PageLayoutParams(
            hard_margins_mm=self.hard_margins_mm,
            alignment=self.alignment,
            auto_margins=self.auto_margins,
        )


class OutputDefaults(BaseModel):
    """Default parameters for the Output filter."""

    dpi: Dpi = Field(default_factory=lambda: Dpi.uniform(600))
    """Default output resolution."""
    color_mode: ColorMode = ColorMode.BLACK_AND_WHITE
    """Default color mode."""
    binarization: BinarizationOptions = Field(default_factory=BinarizationOptions)
    """Default binarization options."""
    despeckle_level: DespeckleLevel = DespeckleLevel.CAUTIOUS
    """Default despeckling level."""
    black_on_white: bool = True
    """Default text polarity."""
    color_common: ColorCommonOptions = Field(default_factory=ColorCommonOptions)
    """Default options of the grayscale and colour paths."""
    picture_shape: PictureShapeOptions = Field(default_factory=PictureShapeOptions)
    """Default automatic picture detection."""
    splitting: SplittingOptions = Field(default_factory=SplittingOptions)
    """Default layer splitting of mixed output."""
    dewarping: DewarpingOptions = Field(default_factory=DewarpingOptions)
    """Default dewarping options."""
    dewarp_min_span_percent: int = Field(default=DEFAULT_MIN_SPAN_PERCENT, ge=0, le=100)
    """Default minimum span, as a percentage of the content height, below which
    automatic dewarping refuses a model.
    """
    depth_perception: float = Field(default=2.0, ge=1.0, le=3.0)
    """Default dewarping depth perception, 1 to 3."""

    def to_params(self) -> OutputParams:
        """Convert to filter Params instance."""
        return OutputParams(
            output_dpi=self.dpi,
            color_mode=self.color_mode,
            binarization=self.binarization,
            despeckle_level=self.despeckle_level,
            black_on_white=self.black_on_white,
            black_on_white_set_manually=not self.black_on_white,
            color_common=self.color_common,
            picture_shape=self.picture_shape,
            splitting=self.splitting,
            dewarping=self.dewarping,
            dewarp_min_span_percent=self.dewarp_min_span_percent,
            depth_perception=self.depth_perception,
        )


class DefaultParams(BaseModel):
    """Default parameters for all filter stages.

    This class aggregates default parameters for each stage of the
    ScanTailor processing pipeline. When processing a new page, these
    defaults are used as the initial parameter values.

    Example:
        >>> defaults = DefaultParams()
        >>> defaults.output.dpi
        Dpi(horizontal=600, vertical=600)
        >>> defaults.deskew.mode
        <AutoManualMode.AUTO: 'auto'>
    """

    fix_orientation: FixOrientationDefaults = Field(
        default_factory=FixOrientationDefaults
    )
    """Default Fix Orientation parameters."""
    deskew: DeskewDefaults = Field(default_factory=DeskewDefaults)
    """Default Deskew parameters."""
    page_split: PageSplitDefaults = Field(default_factory=PageSplitDefaults)
    """Default Page Split parameters."""
    select_content: SelectContentDefaults = Field(default_factory=SelectContentDefaults)
    """Default Select Content parameters."""
    page_layout: PageLayoutDefaults = Field(default_factory=PageLayoutDefaults)
    """Default Page Layout parameters."""
    output: OutputDefaults = Field(default_factory=OutputDefaults)
    """Default Output parameters."""
    units: Units = Units.MILLIMETERS
    """Measurement units for display."""

    @classmethod
    def source(cls) -> Self:
        """Return the Source profile: leave the scan as it is.

        Pages are not split, deskewed, cropped or given margins, and the output
        stays grayscale.
        """
        return cls(
            deskew=DeskewDefaults(mode=DeskewMode.MANUAL),
            page_split=PageSplitDefaults(layout_type=LayoutType.SINGLE_PAGE_UNCUT),
            select_content=SelectContentDefaults(
                content_detection_mode=ContentDetectionMode.DISABLED
            ),
            page_layout=PageLayoutDefaults(
                hard_margins_mm=Margins(left=0.0, right=0.0, top=0.0, bottom=0.0),
                alignment=Alignment.independent(),
            ),
            output=OutputDefaults(
                color_mode=ColorMode.COLOR_GRAYSCALE,
                color_common=ColorCommonOptions(fill_margins=False),
            ),
        )

    def new_page_params(self) -> dict[FilterStage, BaseModel]:
        """Return what each stage stores for a new page.

        A stage whose defaults are the factory ones is left out, so that it keeps
        detecting by itself. Deskew is there only when manual, as an explicit
        automatic entry would be trusted instead of detected.
        """
        factory = DefaultParams()
        params: dict[FilterStage, BaseModel] = {}
        if self.deskew.mode is DeskewMode.MANUAL:
            params[FilterStage.DESKEW] = self.get_deskew_params()
        if self.select_content != factory.select_content:
            params[FilterStage.SELECT_CONTENT] = self.get_select_content_params()
        if self.page_layout != factory.page_layout:
            params[FilterStage.PAGE_LAYOUT] = self.get_page_layout_params()
        if self.output != factory.output:
            params[FilterStage.OUTPUT] = self.get_output_params()
        return params

    def get_deskew_params(self) -> DeskewParams:
        """Get default Deskew filter parameters."""
        return self.deskew.to_params()

    def get_page_split_params(self) -> PageSplitParams:
        """Get default Page Split filter parameters."""
        return self.page_split.to_params()

    def get_select_content_params(self) -> SelectContentParams:
        """Get default Select Content filter parameters."""
        return self.select_content.to_params()

    def get_page_layout_params(self) -> PageLayoutParams:
        """Get default Page Layout filter parameters."""
        return self.page_layout.to_params()

    def get_output_params(self) -> OutputParams:
        """Get default Output filter parameters."""
        return self.output.to_params()


def apply_default_params(
    stages: StageSequence, images: Iterable[ImageId], defaults: DefaultParams
) -> None:
    """Make the stages of a new project start from ``defaults``.

    Pages that a split will create later (left and right) are seeded together
    with the single page, because the filters keep no default for them.

    Args:
        stages (StageSequence): Stages of the new project.
        images (Iterable[ImageId]): Images of the project.
        defaults (DefaultParams): The selected profile.
    """
    factory = DefaultParams()
    image_list = list(images)

    if defaults.fix_orientation != factory.fix_orientation:
        for image_id in image_list:
            stages.fix_orientation_filter.settings.apply_rotation(
                image_id, defaults.fix_orientation.image_rotation
            )

    if defaults.page_split != factory.page_split:
        stages.page_split_filter.settings.set_default_layout_type(
            defaults.page_split.layout_type
        )

    stages.deskew_filter.auto_oblique_default = defaults.deskew.auto_oblique

    if defaults.select_content != factory.select_content:
        size = defaults.select_content.page_rect_size_mm
        stages.select_content_filter.settings.set_page_detection_box(
            size.width_mm, size.height_mm
        )

    stages.new_page_params = defaults.new_page_params()
    for stage, params in stages.new_page_params.items():
        settings: Any = stages.filter_at(stage).settings
        for image_id in image_list:
            for sub_page in SubPage:
                settings.set_params(
                    PageId(image_id=image_id, sub_page=sub_page), params
                )
