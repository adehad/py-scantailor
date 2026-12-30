"""Pipeline execution for the ScanTailor filter chain.

This module provides functions to execute the filter pipeline on images,
processing them through each stage in sequence. The built-in stages are
functions here, declared with :func:`~scantailor.core.stages.stage`.

The built-in stages, in the order a new project runs them:

- Fix Orientation - Apply orthogonal rotation
- Page Split - Crop to the selected sub-page
- Deskew - Rotate by the detected or manual skew angle
- Select Content - Detect content and page boundaries
- Page Layout - Apply margins and alignment, fixing the final page size
- Output - Generate final output with binarization

:attr:`PipelineOptions.stages` lists the stages that run and their order. A
stage that places the page returns a
:class:`~scantailor.core.stages.Transformation`, which goes into the page's
geometry. After each, the page's transformation is composed again from all the
numbers so far (see :mod:`scantailor.core.page_geometry`). Pixels are resampled
from the oriented source image through it, either to give a later stage
something to detect on or to produce the result.
"""

import pickle
import time
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from loguru import logger
from numpy.typing import NDArray
from pydantic import ConfigDict, Field

from scantailor.core.black_on_white_estimator import is_black_on_white
from scantailor.core.debug_images import DebugImages
from scantailor.core.estimate_background import working_size
from scantailor.core.models import (
    Dpi,
    ImageId,
    OrthogonalDegrees,
    PageId,
    SubPage,
    page_name,
)
from scantailor.core.page_geometry import (
    PageGeometry,
    page_crop_area,
    transformation_dpi,
)
from scantailor.core.settings import BlackOnWhiteDetection
from scantailor.core.sheet_area import SheetArea, SheetCut
from scantailor.core.stage_findings import (
    QT_TRANSLATE_NOOP,
    Finding,
    Rule,
    StageListError,
)
from scantailor.core.stage_summary import summarize_stage
from scantailor.core.stages import (
    ContentArea,
    OutputPage,
    PageRun,
    Polygon,
    Prefers,
    Scan,
    Scope,
    Sheet,
    Skew,
    SplitLine,
    Stage,
    StageOutput,
    Transformation,
    Turn,
    arguments,
    in_run_order,
    plan,
)
from scantailor.core.stages import stage as declared_stage
from scantailor.core.text_geometry import SourceArea
from scantailor.core.transformation import (
    ImageTransformation,
    Rect,
    _whiten_outside,
    render_transformed,
    warp_area_averaged,
)
from scantailor.core.zones import PictureZoneProperties, Zone, ZoneSpline
from scantailor.dewarping.auto_model import detect_distortion_model
from scantailor.dewarping.dewarper import CylindricalSurfaceDewarper
from scantailor.dewarping.distortion_model import Curve, DistortionModel
from scantailor.dewarping.marginal_model import build_marginal_model
from scantailor.dewarping.metrics import DewarpMetrics
from scantailor.dewarping.page_dewarper import (
    dewarper_from_model,
    dewarper_from_polylines,
)
from scantailor.filters.deskew.dependencies import Dependencies as DeskewDependencies
from scantailor.filters.fix_orientation.filter import turned_upright
from scantailor.filters.fix_orientation.image_trim import merge_with_trim
from scantailor.filters.output.dewarping_options import DewarpingMode
from scantailor.filters.output.generator import (
    DewarperSource,
    OutputResult,
    OutputSteps,
)
from scantailor.filters.output.params import (
    AutoPictureZones,
    DistortionModelSpec,
    FillZoneSpec,
    Params,
    PictureZoneSpec,
)
from scantailor.filters.output.post_deskew import measure_post_deskew
from scantailor.filters.output.raster import encloses_no_pixel
from scantailor.filters.output.render_params import RenderParams
from scantailor.filters.output.split_output import SplitImages
from scantailor.filters.page_layout.page_rect import (
    adapt_content_rect,
    calc_margins_mm,
    rect_size_mm,
)
from scantailor.filters.page_layout.params import ContentRect, ContentSize
from scantailor.filters.page_split.page_layout import PageLayout
from scantailor.filters.select_content.content_box_finder import (
    PROCESSING_DPI as SELECT_CONTENT_DPI,
)
from scantailor.imageproc.filters import bgr_to_gray
from scantailor.imageproc.packed_mask import PackedMask

from .stage_sequence import (
    FilterStage,
    StageSequence,
    stages_above,
    stages_through,
)

DETECTION_DPI = 300.0
"""The finest resolution any detection step reads.

Deskew's view is capped at it, Page Split reduces to it and below, Select Content to 150
dpi. A source shrunk to it still holds every detail detection looks at.
"""

_HALVED_FROM = 4.0
"""Source pixels along a pixel of the small sheet at which halving starts.

From there the source is halved before it is resampled, and at least 2 of the halved
pixels still go into one of the sheet's.
"""


class PipelineCancelled(Exception):
    """Raised between stages when :attr:`PipelineOptions.should_cancel` says to stop."""


@dataclass(frozen=True)
class OutputExtras:
    """What the Output view's tabs show besides the output page."""

    page: NDArray[np.uint8]
    """The page at output resolution, in the pixels the output image has.

    It is as it was before dewarping and binarisation.
    """
    despeckle_source: PackedMask | None
    """The page just before despeckling, not set where there is text ink.

    None when the output is not binarised.
    """
    despeckle_dpi: int
    """Resolution of :attr:`despeckle_source`, the smaller axis."""
    picture_mask: PackedMask | None = None
    """True where the output keeps the original.

    Only for mixed output whose pixels are those of :attr:`page` (not dewarped).
    """
    dewarp_metrics: DewarpMetrics | None = None
    """What automatic dewarping found on the page.

    None unless the page is dewarped automatically.
    """


@dataclass(frozen=True)
class MeasuredPolarity:
    """A page's polarity and what it was measured on."""

    black_on_white: bool
    """True for dark content on a light background."""
    measured_on: Hashable
    """Everything the measurement reads, by value.

    A run with equal inputs would measure the same.
    """


@dataclass
class PipelineResult:
    """Result of processing an image through the pipeline."""

    image: NDArray[np.uint8]
    """The processed output image."""
    page_id: PageId
    """The page ID that was processed."""
    stages_completed: list[FilterStage] = field(default_factory=list)
    """List of stages that were executed."""
    metadata: dict = field(default_factory=dict)
    """Additional metadata from processing."""
    dpi: Dpi | None = None
    """Resolution of :attr:`image` once the output stage has run. None before."""
    split: SplitImages | None = None
    """Foreground and background layers when the output splits them."""
    transformation: ImageTransformation | None = None
    """Source pixels to output pixels as composed from the geometry stages.

    None only when no stage ran.
    """
    distortion_model: DistortionModelSpec | None = None
    """Page edges that automatic or marginal dewarping found.

    They are in the coordinates :attr:`Params.distortion_model
    <scantailor.filters.output.params.Params.distortion_model>` uses. None when the
    output stage did not build one.
    """
    output_extras: OutputExtras | None = None
    """What the Output view's tabs show.

    Only when :attr:`PipelineOptions.keep_output_extras` asks for it and the output
    stage ran.
    """
    dewarp_metrics: DewarpMetrics | None = None
    """What automatic dewarping found on the page, whether or not it built a model.

    None unless the output stage dewarped the page automatically.
    """
    auto_picture_zones: AutoPictureZones | None = None
    """The auto picture zones the output stage settled for the page.

    They are already stored in its parameters. None when they stayed as they were.
    """
    polarity: MeasuredPolarity | None = None
    """The polarity a stage measured.

    It is for :attr:`PipelineOptions.polarity` of a later run. None when no stage did or
    the options have no :attr:`~PipelineOptions.source_key`.
    """
    kept_areas: tuple[SourceArea, ...] = ()
    """Areas of the source, in source pixels, that bound what the output shows.

    The output shows the source only inside all of them.
    """


@dataclass
class OutputMemo:
    """The steps of the last Output render, for the page on screen.

    Overlapping renders can share one, because each replaces :attr:`last` as a whole
    and none changes a record that is there.
    """

    last: OutputSteps | None = None


@dataclass(kw_only=True)
class PipelineOptions:
    """Options for pipeline execution."""

    stages: tuple[Stage, ...] = field(default_factory=lambda: DEFAULT_STAGES)
    """The stages that run, first to last.

    A list that :func:`~scantailor.core.stages.plan` refuses raises :class:`ValueError`.
    A stage left out stores nothing and its stored values are not applied.
    """
    start_stage: FilterStage = FilterStage.FIX_ORIENTATION
    """First stage to report."""
    end_stage: FilterStage = FilterStage.OUTPUT
    """Last stage to execute.

    When :attr:`stages` leaves this or :attr:`start_stage` out, its place is that of the
    next listed stage the built-in order puts after it, so a left-out end stage stops
    the run before that stage. That is no error, because the defaults name stages a list
    may drop.
    """
    dpi: Dpi | float = 300.0
    """Resolution of the image as decoded, before Fix Orientation.

    A number means the same on both axes. The views after Fix Orientation are resampled
    to square pixels at the smaller axis's.
    """
    dewarper: CylindricalSurfaceDewarper | None = None
    """Dewarper to use for every page.

    It takes the place of the one the output parameters describe.
    """
    detect_only: bool = False
    """If True, only run detection without applying transforms."""
    keep_output_extras: bool = False
    """Also return the pictures the Output view's tabs show.

    They are in :attr:`PipelineResult.output_extras`.
    """
    should_cancel: Callable[[], bool] | None = None
    """Asked before each stage, on the thread that runs the pipeline.

    When it returns True the run stops with :class:`PipelineCancelled`.
    """
    render_image: bool = True
    """Whether the run has to give a picture.

    False when a run that ends before Output is only wanted for its parameters and
    transformation. :attr:`PipelineResult.image` is then the source instead of a
    resampled view, or the source's gray when the source was handed over.
    """
    black_on_white_detection: BlackOnWhiteDetection = field(
        default_factory=BlackOnWhiteDetection
    )
    """Which stages take the polarity measured on the page.

    It says whether Deskew and Select Content invert a page of light content on a dark
    background before detecting on it, and whether Output takes that polarity.
    """
    debug_images: DebugImages | None = None
    """Receives the intermediate images of :attr:`end_stage` only.

    Upstream's debug mode also records just the stage on screen. A detecting stage whose
    parameters are already stored detects once more without storing the result, so that
    its images are recorded.
    """
    orient: (
        Callable[[NDArray[np.uint8], OrthogonalDegrees], NDArray[np.uint8]] | None
    ) = None
    """Turns the image clockwise by Fix Orientation's rotation.

    It takes the place of :func:`~scantailor.imageproc.geometry.rotate_orthogonal`, so
    that a caller can hand out a turned copy it keeps. It must return what that function
    would, read-only.
    """
    output_memo: OutputMemo | None = None
    """Where Output takes over steps from and leaves its own.

    The steps then stay in memory. None does neither.
    """
    source_key: Hashable = None
    """Names the pixels of the image by value.

    Without it, and with :attr:`dewarper` or :attr:`debug_images`, :attr:`output_memo`
    is ignored.
    """
    polarity: MeasuredPolarity | None = None
    """What an earlier run measured.

    Output takes it in place of measuring when this run would measure on the same
    inputs, among them :attr:`source_key`.
    """

    def debug_images_for(self, stage: FilterStage) -> DebugImages | None:
        """Return where ``stage`` records its intermediate images, or None."""
        return self.debug_images if stage == self.end_stage else None

    @property
    def order(self) -> list[FilterStage]:
        """The listed stages in the order they run.

        See :func:`run_order`.

        Raises:
            ValueError: If the pipeline cannot run a listed stage.
        """
        return run_order(self.stages)

    @property
    def running(self) -> list[FilterStage]:
        """The stages of :attr:`order` up to :attr:`end_stage`."""
        return list(stages_through(self.order, self.end_stage))


class _PageState:
    """Oriented source pixels plus the geometry the stages stored so far.

    The transformed view is rendered on demand and cached until the
    transformation changes, and so are the views detection works on, which are
    rendered from the source's gray straight at the size a finder needs.
    The gray is converted once per source, as upstream's ``FilterData`` does.

    The pixels may be a shrunk copy of the decoded image, as long as no step
    asks for more detail than they hold: the transformation, and every
    coordinate the stages store, still refer to the full-size image.

    A state that was handed its source lets go of it in :meth:`drop_source`; from
    then on reading :attr:`source` raises.

    The source can also be a function giving the pixels, which is called when a
    step first reads them. A page whose parameters are all stored never does.
    """

    def __init__(
        self,
        source: NDArray[np.uint8] | Callable[[], NDArray[np.uint8]],
        dpi: Dpi | float,
        rotation_degrees: int = 0,
        full_size: tuple[int, int] | None = None,
        owns_source: bool = False,
    ) -> None:
        """Start from pixels that Fix Orientation turned by ``rotation_degrees``.

        Args:
            source (NDArray[np.uint8] | Callable[[], NDArray[np.uint8]]): The
                pixels, or a function giving them, which needs ``full_size``.
            dpi (Dpi | float): Resolution of the full-size image as decoded,
                unturned.
            rotation_degrees (int): Orthogonal rotation already applied.
            full_size (tuple[int, int] | None): Width and height of the image
                ``source`` was shrunk from, turned as ``source`` is; None when
                ``source`` is that image.
            owns_source (bool): No one else refers to ``source``, so
                :meth:`drop_source` frees it.
        """
        self._set_source(source)
        turned = rotation_degrees % 180 != 0
        width, height = full_size or self._source_size
        self._decoded_size = (height, width) if turned else (width, height)
        self._decoded_dpi = dpi
        self._rotation_degrees = rotation_degrees
        self._view: NDArray[np.uint8] | None = None
        self._gray_view: NDArray[np.uint8] | None = None
        self._gray_cut: SheetCut | None = None
        self._detection_views: dict[
            tuple[bool, tuple[int, int]], NDArray[np.uint8]
        ] = {}
        self._outside_masks: dict[tuple[int, int], NDArray[np.bool_]] = {}
        self._source_gray: NDArray[np.uint8] | None = None
        self._black_on_white: bool | None = None
        self._polarity_recorded = False
        self._owns_source = owns_source
        self.stored = PageGeometry(
            (width, height), transformation_dpi(dpi, rotation_degrees)
        )
        self._xform: ImageTransformation | None = None
        self.outputs: dict[str, tuple[StageOutput, ...]] = {}
        """What each stage that ran returned, by stage id, in the order they ran."""

    @property
    def xform(self) -> ImageTransformation:
        """The transformation :attr:`stored` composes, built when first read."""
        if self._xform is None:
            self._xform = self.stored.compose()
        return self._xform

    @property
    def full_size(self) -> tuple[int, int]:
        """Width and height of the full-size image, turned as :attr:`source` is."""
        return self.stored.oriented_size

    def _set_source(
        self, source: NDArray[np.uint8] | Callable[[], NDArray[np.uint8]]
    ) -> None:
        self._source: NDArray[np.uint8] | None = None
        self._deferred: Callable[[], NDArray[np.uint8]] | None = None
        self._source_size = (0, 0)
        if callable(source):
            self._deferred = source
        else:
            self._source = source
            self._source_size = (source.shape[1], source.shape[0])

    def _make_source(self) -> None:
        """Call the function the source was given as, if it was not called yet."""
        if self._deferred is not None:
            self._set_source(_read_only(self._deferred()))

    @property
    def source(self) -> NDArray[np.uint8]:
        """The oriented source pixels.

        Raises:
            RuntimeError: If :meth:`drop_source` let go of them.
        """
        self._make_source()
        if self._source is None:
            msg = "the page's source was handed over and has been freed"
            raise RuntimeError(msg)
        return self._source

    @property
    def awaits_source(self) -> bool:
        """Whether the source is a function that no step has needed to call."""
        return self._deferred is not None

    def drop_source(self, keep_gray: bool = False) -> None:
        """Free the source, if it is this state's alone, and what was made from it.

        Nothing can render a view of the page after, so every view still
        wanted must exist by then. A source that the caller still holds stays
        as it is.

        Args:
            keep_gray (bool): Keep :attr:`source_gray`, for a step that still reads it.
        """
        if not self._owns_source:
            return
        if keep_gray:
            _ = self.source_gray
        else:
            self._source_gray = None
        self._detection_views.clear()
        self._source = self._deferred = None

    @property
    def source_scale(self) -> tuple[float, float]:
        """Width and height of :attr:`source` over those of the full-size image."""
        self._make_source()
        width, height = self._source_size
        return width / self.full_size[0], height / self.full_size[1]

    @property
    def source_dpi(self) -> Dpi:
        """Resolution of the full-size image of :attr:`source`; its axes may differ."""
        return self.stored.dpi

    @property
    def dpi(self) -> Dpi:
        """Resolution of the view, whose pixels are square."""
        return self.xform.pre_scaled_dpi

    def turn_source(
        self,
        turn: Callable[[NDArray[np.uint8]], NDArray[np.uint8]],
        rotation_degrees: int,
    ) -> None:
        """Turn the decoded image and discard the geometry stored so far.

        Args:
            turn (Callable[[NDArray[np.uint8]], NDArray[np.uint8]]): Returns
                the pixels turned by ``rotation_degrees``. Called once the
                source is made.
            rotation_degrees (int): Orthogonal rotation ``turn`` applies.
        """
        deferred = self._deferred
        if deferred is None:
            self._set_source(turn(self.source))
        else:
            self._set_source(lambda: turn(deferred()))
        self._rotation_degrees = rotation_degrees
        width, height = self._decoded_size
        self._source_gray = None
        self._forget_polarity()
        self.store(
            PageGeometry(
                (height, width) if rotation_degrees % 180 else (width, height),
                transformation_dpi(self._decoded_dpi, rotation_degrees),
            )
        )

    def geometry(self) -> bytes:
        """Return everything the state holds except pixels, by value.

        The stored numbers are left out: the transformation is all that later
        steps see of them.
        """
        views = {"_view", "_gray_view", "_gray_cut", "_detection_views"}
        pixels = {"_source", "_deferred", "_source_gray"} | views
        measured = {"_outside_masks", "_black_on_white", "_polarity_recorded"}
        skipped = pixels | measured | {"_owns_source", "stored", "_xform", "outputs"}
        held = {k: v for k, v in vars(self).items() if k not in skipped}
        return pickle.dumps((self.xform, held))

    @property
    def source_gray(self) -> NDArray[np.uint8]:
        """:attr:`source` in gray, converted on first use and kept for the source."""
        if self._source_gray is None:
            self._source_gray = bgr_to_gray(self.source)
        return self._source_gray

    def view(self) -> NDArray[np.uint8]:
        """Return the source resampled through the current transformation.

        Raises:
            ValueError: If :attr:`source` is a shrunk copy, which lacks the detail.
        """
        self._require_full_size()
        if self._view is None:
            self._view = render_transformed(self.source, self.xform)
        return self._view

    def gray_view(self, area: SheetArea | None = None) -> NDArray[np.uint8]:
        """Return :attr:`source_gray` resampled as :meth:`view` resamples the source.

        This is :meth:`view` itself when all of it is wanted and the source is
        gray.

        Args:
            area (SheetArea | None): The part of the view to resample; None for
                all of it.

        Raises:
            ValueError: If :attr:`source` is a shrunk copy, which lacks the detail,
                or the state holds a gray view of another part.
        """
        if self._gray_view is None:
            self._require_full_size()
            if area is not None:
                self._gray_cut = SheetCut(area, self._small_sheet(area.sheet))
                self._gray_view = render_transformed(
                    self.source_gray, self.xform, area=area
                )
            elif self.source_gray is self.source:
                self._gray_view = self.view()
            else:
                self._gray_view = render_transformed(self.source_gray, self.xform)
        elif area != self._gray_area:
            msg = f"the gray view held is of {self._gray_area}, not {area}"
            raise ValueError(msg)
        return self._gray_view

    @property
    def gray_cut(self) -> SheetCut | None:
        """The sheet :meth:`gray_view` was cut from; None when it is whole."""
        return self._gray_cut

    @property
    def _gray_area(self) -> SheetArea | None:
        return None if self._gray_cut is None else self._gray_cut.area

    def _small_sheet(self, sheet: tuple[int, int]) -> NDArray[np.uint8]:
        """Resample the source's gray to the size illumination is estimated at."""
        size = working_size(sheet)
        gray, scale = self.source_gray, 1.0
        sheet_pixel = np.linalg.norm(self.xform.transform_back[:2, :2], axis=0).min()
        if sheet_pixel * min(sheet[0] / size[1], sheet[1] / size[0]) >= _HALVED_FROM:
            # OpenCV halves an image for a fraction of what filtering it costs.
            scale = 0.5
            halved = cv2.resize(
                gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            gray = np.asarray(halved, dtype=np.uint8)
        return render_transformed(gray, self.xform, size, source_scale=(scale, scale))

    def _require_full_size(self) -> None:
        if self.source_scale != (1.0, 1.0):
            msg = "a shrunk source cannot give the full-size view"
            raise ValueError(msg)

    def take_view(self, color: bool) -> NDArray[np.uint8]:
        """Return a view and forget both, so that the state keeps neither alive.

        Args:
            color (bool): Return :meth:`view`, otherwise :meth:`gray_view`.
        """
        view = self.view() if color else self.gray_view(self._gray_area)
        self._view = self._gray_view = self._gray_cut = None
        return view

    def adopt_polarity(self, black_on_white: bool | None) -> None:
        """Take over a polarity measured on the same pixels and geometry."""
        self._black_on_white = black_on_white

    def measured_polarity(self, source_key: Hashable) -> MeasuredPolarity | None:
        """Return the polarity measured so far with its inputs, or None."""
        if self._black_on_white is None or source_key is None:
            return None
        return MeasuredPolarity(self._black_on_white, self.polarity_inputs(source_key))

    def polarity_inputs(self, source_key: Hashable) -> Hashable:
        """Return by value everything the measurement of the polarity reads.

        See :func:`~scantailor.core.black_on_white_estimator.is_black_on_white`.

        Args:
            source_key (Hashable): Names the pixels of the decoded image.
        """
        return (
            source_key,
            self.source_scale,
            self._rotation_degrees,
            self.source_dpi,
            self.xform.pre_crop_area.tobytes(),
        )

    def adopt_views(self, steps: OutputSteps) -> None:
        """Take over the views ``steps`` holds, which show the same geometry."""
        self._view, self._gray_view = steps.view, steps.gray_view
        self._gray_cut = steps.cut

    def leave_views(self, steps: OutputSteps) -> None:
        """Leave the views made so far and the measured polarity in ``steps``."""
        steps.view, steps.gray_view = self._view, self._gray_view
        steps.cut = self._gray_cut
        steps.black_on_white = self._black_on_white

    def _forget_views(self) -> None:
        """Drop every view rendered through the transformation, which changed."""
        self._view = self._gray_view = self._gray_cut = None
        self._detection_views.clear()
        self._outside_masks.clear()

    def size_at(self, dpi: float | None) -> tuple[int, int]:
        """Return the (width, height) of :meth:`view` resampled to ``dpi``.

        Sizes round as the finders round theirs, so that a view of this size
        reaches a finder already at the resolution it works at. The view's
        resolution is ``xform.pre_scaled_dpi``, which holds only until
        Output's resolution is stored.

        Args:
            dpi (float | None): Resolution wanted; None, or one at or above the
                view's, keeps the view's size.
        """
        width, height = self.view_size()
        view_dpi = float(self.dpi.horizontal)
        if dpi is None or dpi >= view_dpi:
            return width, height
        return (
            max(1, round(width * dpi / view_dpi)),
            max(1, round(height * dpi / view_dpi)),
        )

    def is_black_on_white(self, dbg: DebugImages | None = None) -> bool:
        """Tell whether the page inside the pre-crop area has dark content on light.

        Args:
            dbg (DebugImages | None): Receives the estimator's images. The
                answer is cached, so the first call given a collector measures
                again to record them; later ones reuse the answer.

        Returns:
            bool: True for dark content on a light background.
        """
        record = dbg is not None and not self._polarity_recorded
        if self._black_on_white is None or record:
            self._black_on_white = is_black_on_white(
                self.source_gray, self.xform, dbg, self.source_scale
            )
            self._polarity_recorded = self._polarity_recorded or record
        return self._black_on_white

    def dpi_at(self, dpi: float | None) -> Dpi:
        """Return the resolution of a view of ``size_at(dpi)``."""
        if dpi is None or dpi >= self.dpi.horizontal:
            return self.dpi
        return Dpi.uniform(round(dpi))

    def detection_view(
        self,
        detection: BlackOnWhiteDetection,
        dbg: DebugImages | None = None,
        dpi: float | None = None,
    ) -> NDArray[np.uint8]:
        """Return the gray of :meth:`view`, inverted for light content on dark.

        The gray source is resampled as if inverted first, so the area with no
        source pixel stays white, as it is in :meth:`view`; the renderer inverts as
        it filters, so no full-size inverted gray is built. The result is
        read-only and kept until the transformation changes.

        Args:
            detection (BlackOnWhiteDetection): Whether to measure the polarity.
            dbg (DebugImages | None): Receives the polarity estimator's images.
            dpi (float | None): Resolution to resample to, never above the
                view's; None for the view's. See :meth:`size_at`.

        Returns:
            NDArray[np.uint8]: (H, W) gray of ``size_at(dpi)``.
        """
        invert = detection.enabled and not self.is_black_on_white(dbg)
        key = (invert, self.size_at(dpi))
        if key not in self._detection_views:
            view = render_transformed(
                self.source_gray,
                self.xform,
                key[1],
                invert=invert,
                source_scale=self.source_scale,
            )
            view.flags.writeable = False
            self._detection_views[key] = view
        return self._detection_views[key]

    def outside_source_mask(self, dpi: float | None = None) -> NDArray[np.bool_]:
        """Mark the pixels of a view that have no source pixel (deskew corners, crops).

        Read-only and kept until the transformation changes.

        Args:
            dpi (float | None): Resolution of the view; see :meth:`size_at`.

        Returns:
            NDArray[np.bool_]: (H, W) mask of ``size_at(dpi)``, True where a
            pixel's centre lies outside the source or the pre-crop area, which
            is where resampling leaves more white than source in it.
        """
        size = self.size_at(dpi)
        if size not in self._outside_masks:
            self._outside_masks[size] = self._outside_polygons(size)
        return self._outside_masks[size]

    def _outside_polygons(self, size: tuple[int, int]) -> NDArray[np.bool_]:
        width, height = size
        full_width, full_height = self.view_size()
        rect = self.xform.resulting_rect
        to_pixels = np.array([width / full_width, height / full_height])
        source_outline = self.xform.map_polygon(
            Rect.from_size(*self.full_size).to_polygon()
        )
        painted = np.zeros((height, width), dtype=np.uint8)
        for polygon in (source_outline, self.xform.resulting_pre_crop_area):
            _whiten_outside(painted, (polygon - [rect.x, rect.y]) * to_pixels)
        mask = painted > 127
        mask.flags.writeable = False
        return mask

    def view_size(self) -> tuple[int, int]:
        """Return the (width, height) of :meth:`view` without resampling."""
        if self._view is not None:
            height, width = self._view.shape[:2]
            return width, height
        rect = self.xform.resulting_rect
        return max(1, round(rect.width)), max(1, round(rect.height))

    def store(self, geometry: PageGeometry) -> None:
        """Take the page's numbers, from which :attr:`xform` is composed again.

        Args:
            geometry (PageGeometry): :attr:`stored` with a stage's numbers replaced.
        """
        if not geometry.keeps_same_area_as(self.stored):
            self._forget_polarity()
        self.stored = geometry
        self._xform = None
        self._forget_views()

    def _forget_polarity(self) -> None:
        self._black_on_white = None
        self._polarity_recorded = False

    def to_view(self, polygon: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map a polygon from source coordinates to the view's pixel grid."""
        rect = self.xform.resulting_rect
        return self.xform.map_polygon(polygon) - [rect.x, rect.y]


def _read_only(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Return a view of an image that cannot be written through."""
    view = image.view()
    view.flags.writeable = False
    return view


class ScanViews(Scan, provided=True):
    """The scan as the pipeline holds it for one page.

    It gives a stage the scan's pixels and the views of the page as the stages
    above placed it. It holds no array itself, so the pixels are freed when the
    pipeline lets go of them.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    state: _PageState = Field(exclude=True, repr=False)
    """The pixels and the views."""


class _Rendered(OutputPage):
    """The page Output rendered, with what the render found out on the way."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    content: NDArray[np.float64] | None = Field(default=None, exclude=True)
    """The outline Output took as the content, in the scan's pixels."""
    result: OutputResult | None = Field(default=None, exclude=True)
    """The rendered page; None when the run only detects."""
    distortion_model: DistortionModelSpec | None = None
    extras: OutputExtras | None = Field(default=None, exclude=True)
    dewarp_metrics: DewarpMetrics | None = None
    auto_zones: AutoPictureZones | None = None


def hand_over(image: NDArray[np.uint8]) -> Callable[[], NDArray[np.uint8]]:
    """Wrap an image so that :func:`process_page` can free it during the render.

    An array lives while anything refers to it, and a caller that passes one
    still refers to it. The function returned here gives the image up when
    called, so that the pipeline is left with the only reference once the
    caller has dropped its own.

    Args:
        image (NDArray[np.uint8]): The decoded image. Drop every other
            reference to it before the render, or it is freed no sooner.

    Returns:
        Callable[[], NDArray[np.uint8]]: Returns the image, once.
    """
    held = [image]
    return held.pop


def process_page(
    image: NDArray[np.uint8] | Callable[[], NDArray[np.uint8]],
    page_id: PageId,
    sequence: StageSequence,
    options: PipelineOptions | None = None,
) -> PipelineResult:
    """Process an image through the filter pipeline.

    This function executes the specified stages of the pipeline in order.
    Geometry stages store numbers that compose an ImageTransformation; the
    returned image is the source resampled once through it (and binarized etc.
    by OUTPUT).

    Args:
        image: Input image to process, which stays the caller's and is only
            read; or the function :func:`hand_over` made of it, in which case
            Output frees the image as soon as it has resampled it, and a run
            that renders nothing as soon as it has the image's gray.
        page_id: The page ID for parameter lookup.
        sequence: The stage sequence with configured filters.
        options: Pipeline execution options.

    Returns:
        PipelineResult with the processed image and metadata.

    Example:
        >>> import numpy as np
        >>> from scantailor.core import PageId, ImageId, SubPage, StageSequence
        >>> from scantailor.core.pipeline import (
        ...     process_page, PipelineOptions, FilterStage,
        ... )
        >>> from pathlib import Path
        >>>
        >>> # Create a test image and page ID
        >>> image = np.zeros((300, 200), dtype=np.uint8)
        >>> page_id = PageId(
        ...     image_id=ImageId(file_path=Path("test.tiff")),
        ...     sub_page=SubPage.SINGLE_PAGE,
        ... )
        >>>
        >>> # Process through all stages
        >>> sequence = StageSequence()
        >>> result = process_page(image, page_id, sequence)
    """
    if options is None:
        options = PipelineOptions()
    return _run_stages(
        image,
        page_id,
        sequence,
        options,
        detect_from=options.start_stage,
        render=options.render_image,
    )


def render_from_reduced_source(
    source: NDArray[np.uint8],
    full_size: tuple[int, int],
    page_id: PageId,
    sequence: StageSequence,
    options: PipelineOptions,
    fit: tuple[int, int],
) -> tuple[NDArray[np.uint8], tuple[int, int]] | None:
    """Render a stage before Output from a downscaled copy of the source.

    The geometry is built as :func:`process_page` builds it for the full-size
    source, from stored parameters only: no stage detects, so the caller must
    know that every stage up to ``options.end_stage`` already holds what a full
    run would settle on. Only the final resampling reads pixels, from ``source``.

    Args:
        source (NDArray[np.uint8]): The decoded image shrunk evenly, before Fix
            Orientation; ``(H, W)`` gray or ``(H, W, 3)`` BGR. Only read.
        full_size (tuple[int, int]): Width and height of the full-size decode
            that ``source`` was shrunk from.
        page_id (PageId): The page.
        sequence (StageSequence): Stages holding the page's parameters. Page
            Layout records the page's content size, as a full run does.
        options (PipelineOptions): ``end_stage`` must come before Output;
            ``dpi`` is the full-size source's resolution.
        fit (tuple[int, int]): Width and height of a box; the view, scaled
            to fit it, needs at least this much detail.

    Returns:
        tuple[NDArray[np.uint8], tuple[int, int]] | None: The stage's view
            shrunk as ``source`` is, in the channel layout of ``source``, and
            the width and height the view has at full size; None when ``source``
            is coarser than ``fit`` needs.

    Raises:
        ValueError: If ``options.end_stage`` is Output.
    """
    running = checked_stages([page_id], sequence, options)
    if FilterStage.OUTPUT in running:
        msg = "a reduced source cannot render the Output stage"
        raise ValueError(msg)
    orientation = sequence.fix_orientation_filter
    oriented, rotation = source, 0
    if FilterStage.FIX_ORIENTATION in running:
        oriented = orientation.process_image(source, page_id.image_id)
        rotation = orientation.get_rotation(page_id.image_id).degrees
    full_width, full_height = full_size
    if rotation % 180:
        full_width, full_height = full_height, full_width
    # Zero strides: the geometry only reads the full-size source's shape.
    turned = np.broadcast_to(np.uint8(0), (full_height, full_width))
    state = _PageState(np.broadcast_to(np.uint8(0), full_size[::-1]), options.dpi)
    stored_only = replace(
        options, detect_only=False, orient=lambda _image, _degrees: turned
    )
    for stage in running:
        _process_stage(state, page_id, sequence, stage, stored_only, detect=False)
    source_scale = (oriented.shape[1] / full_width, oriented.shape[0] / full_height)
    return _resample_reduced(oriented, source_scale, state.xform, fit)


def _resample_reduced(
    source: NDArray[np.uint8],
    source_scale: tuple[float, float],
    xform: ImageTransformation,
    fit: tuple[int, int],
) -> tuple[NDArray[np.uint8], tuple[int, int]] | None:
    """Resample a shrunk source through a full-size transformation, shrunk too.

    Like :func:`~scantailor.core.transformation.render_transformed`, areas with no
    source pixel or outside the pre-crop area are white. The view is shrunk as the
    source is, so that the resampling neither blurs nor drops detail the source still
    has.

    Returns:
        The view and its full-size width and height, or None when the view
        scaled to fit ``fit`` needs more detail than the source has.
    """
    rect = xform.resulting_rect
    full_size = (max(1, round(rect.width)), max(1, round(rect.height)))
    view_width, view_height = max(1.0, rect.width), max(1.0, rect.height)
    scale = min(source_scale)
    if min(fit[0] / view_width, fit[1] / view_height, 1.0) > scale * (1 + 1e-9):
        return None
    out_width = max(1, round(view_width * scale))
    out_height = max(1, round(view_height * scale))
    # OpenCV addresses pixel centres at integer coordinates while the
    # transformation addresses pixel corners, hence the half pixel shifts.
    result_to_view = np.array(
        [
            [1 / scale, 0.0, rect.x + 0.5 / scale],
            [0.0, 1 / scale, rect.y + 0.5 / scale],
            [0.0, 0.0, 1.0],
        ]
    )
    full_to_reduced = np.array(
        [[source_scale[0], 0.0, -0.5], [0.0, source_scale[1], -0.5], [0.0, 0.0, 1.0]]
    )
    dst_to_src = full_to_reduced @ xform.transform_back @ result_to_view
    result = warp_area_averaged(
        np.ascontiguousarray(source), dst_to_src, (out_width, out_height)
    )
    if result.ndim < source.ndim:
        result = result.reshape(out_height, out_width, 1)
    _whiten_outside(result, (xform.resulting_pre_crop_area - [rect.x, rect.y]) * scale)
    return result, full_size


def turned_scans(
    images: Iterable[ImageId], sequence: StageSequence
) -> tuple[ImageId, ...]:
    """Return the scans with a turn or a trim, for :func:`~scantailor.core.stages.plan`.

    Args:
        images (Iterable[ImageId]): The scans, which can repeat.
        sequence (StageSequence): Stages holding their turns and trims.

    Returns:
        tuple[ImageId, ...]: Each of them once, in the order given.
    """
    turns_or_trims = sequence.fix_orientation_filter.turns_or_trims
    return tuple(filter(turns_or_trims, dict.fromkeys(images)))


def checked_stages(
    pages: Iterable[PageId], sequence: StageSequence, options: PipelineOptions
) -> list[FilterStage]:
    """Check a stage list for the pages about to run and return what runs.

    The stages are those of :attr:`PipelineOptions.running`.

    Args:
        pages (Iterable[PageId]): Every page the caller is about to run.
        sequence (StageSequence): Stages holding the pages' turns and trims.
        options (PipelineOptions): The stage list and where the run ends.

    Raises:
        StageListError: If :func:`~scantailor.core.stages.plan` refuses the list
            for these pages, or the pipeline cannot run a listed stage.
    """
    turned = turned_scans((page.image_id for page in pages), sequence)
    refusals = plan(options.stages, turned_scans=turned).refusals
    if refusals:
        raise StageListError(*refusals)
    return options.running


def _run_stages(
    image: NDArray[np.uint8] | Callable[[], NDArray[np.uint8]],
    page_id: PageId,
    sequence: StageSequence,
    options: PipelineOptions,
    detect_from: FilterStage,
    render: bool = True,
    full_size: tuple[int, int] | None = None,
    quiet: bool = False,
) -> PipelineResult:
    """Run every stage up to options.end_stage, detecting only from detect_from on.

    Stages before detect_from still shape the transformation, but only from
    parameters already stored; they never run detection. Only stages from
    options.start_stage on are reported.

    Args:
        image: Input image, or the function that hands it over; see
            :func:`process_page`. With ``full_size`` the function is called when a
            stage first reads pixels, and otherwise at once.
        page_id: The page ID.
        sequence: The stage sequence.
        options: Pipeline options.
        detect_from: First stage allowed to run detection.
        render: If False, skip resampling; the result image is the source,
            or its gray when the source was handed over, or empty when no
            stage read a source given with ``full_size``.
        full_size: Width and height of the decoded image ``image`` was shrunk
            from; None when ``image`` is that image. Only a run that stops
            before Output and does not render can take a shrunk image.
        quiet: Log no line per stage.

    Returns:
        PipelineResult for the stages from options.start_stage on.

    Raises:
        ValueError: If :func:`~scantailor.core.stages.plan` refuses
            ``options.stages`` for this page.
    """
    running = checked_stages([page_id], sequence, options)
    # ``running`` may end above the start stage and then says nothing of its place.
    first_detecting = len(stages_above(options.order, detect_from))
    first_reported = len(stages_above(options.order, options.start_stage))
    # The stages that only detect read the gray alone; a rendered view and
    # Output read the colour source.
    only_detects = not render and FilterStage.OUTPUT not in running
    # Stages read the source and never write it, so a read-only view stands in
    # for a copy of the caller's page.
    source = image
    if callable(image) and only_detects:

        def source() -> NDArray[np.uint8]:
            return bgr_to_gray(image())

    if not callable(source):
        source = _read_only(source)
    elif full_size is None:
        source = _read_only(source())
    state = _PageState(
        source, options.dpi, full_size=full_size, owns_source=callable(image)
    )
    # The state's reference has to be the last one for it to free the source.
    del source
    stages_completed: list[FilterStage] = []
    metadata: dict = {}
    output_image: NDArray[np.uint8] | None = None
    output_dpi: Dpi | None = None
    split: SplitImages | None = None
    rendered = _Rendered()
    kept_areas: tuple[SourceArea, ...] = ()

    with logger.contextualize(page=page_name(page_id)):
        for position, stage in enumerate(running):
            detect = position >= first_detecting
            if options.should_cancel is not None and options.should_cancel():
                raise PipelineCancelled

            with logger.contextualize(stage=stage.name.lower()):
                started = time.perf_counter()
                stage_meta = _process_stage(
                    state, page_id, sequence, stage, options, detect
                )
                for value in state.outputs[_listed(stage, options).id]:
                    if isinstance(value, _Rendered):
                        rendered = value
                if rendered.result is not None and output_image is None:
                    output_image = rendered.result.image
                    split = rendered.result.split
                    params = sequence.output_filter.get_params(page_id)
                    output_dpi = params.output_dpi
                    kept_areas = _kept_areas(state, params, rendered.content)
                if position < first_reported:
                    continue
                if not quiet and (not render or stage == options.end_stage):
                    _log_stage(
                        stage,
                        stage_meta,
                        rendered.dewarp_metrics,
                        time.perf_counter() - started,
                    )
            stages_completed.append(stage)
            if stage_meta:
                metadata[stage.name] = stage_meta

    if output_image is None:
        if render and not options.detect_only:
            output_image = state.view()
        elif state.awaits_source:
            output_image = np.empty((0, 0), dtype=np.uint8)
        else:
            output_image = state.source

    return PipelineResult(
        image=output_image,
        page_id=page_id,
        stages_completed=stages_completed,
        metadata=metadata,
        dpi=output_dpi,
        split=split,
        transformation=state.xform,
        distortion_model=rendered.distortion_model,
        output_extras=rendered.extras,
        dewarp_metrics=rendered.dewarp_metrics,
        auto_picture_zones=rendered.auto_zones,
        polarity=state.measured_polarity(options.source_key),
        kept_areas=kept_areas,
    )


def _kept_areas(
    state: _PageState, params: Params, content: NDArray[np.float64] | None
) -> tuple[SourceArea, ...]:
    """Return the areas the output shows the source inside of, in source pixels."""
    # Resampling whitens what lies outside the page's outline, whatever Output fills.
    outline = state.xform.resulting_pre_crop_area
    areas = [state.xform.map_polygon_back(outline)]
    if RenderParams.from_params(params).fill_margins and content is not None:
        blank = encloses_no_pixel(state.to_view(content))
        areas.append(content[:0] if blank else content)
    return tuple(tuple(_polygon_points(area)) for area in areas)


def _log_stage(
    stage: FilterStage,
    stage_meta: dict,
    dewarp_metrics: DewarpMetrics | None,
    seconds: float,
) -> None:
    """Log what a stage settled on for the page in the current log context.

    A run that renders only reports its last stage: the stages before it were
    decided, and reported, by the geometry pass or the earlier view that
    detected them, and repeating them would multiply the lines per page.
    """
    logger.info(
        "{}; {:.2f} s",
        summarize_stage(stage, stage_meta, dewarp_metrics),
        seconds,
    )


def _process_stage(
    state: _PageState,
    page_id: PageId,
    sequence: StageSequence,
    stage: FilterStage,
    options: PipelineOptions,
    detect: bool,
) -> dict:
    """Run one stage: call its function and take what it returns.

    The function's parameters get the values the stages above returned. A
    :class:`~scantailor.core.stages.Transformation` it returns is placed on the
    page's geometry, and every value is kept for the stages below.

    Args:
        state: Source pixels and the geometry stored so far.
        page_id: The page ID.
        sequence: The stage sequence.
        stage: The stage to execute.
        options: Pipeline options.
        detect: Whether the stage may detect parameters that are not stored.

    Returns:
        Stage metadata.
    """
    declared = _listed(stage, options)
    run = PageRun(
        page_id=page_id,
        settings=sequence,
        options=options,
        detect=detect,
        geometry=state.stored,
    )
    returned = declared(
        **arguments(declared, run, ScanViews(state=state), state.outputs)
    )
    values = returned if isinstance(returned, tuple) else (returned,)
    state.outputs[declared.id] = tuple(v for v in values if isinstance(v, StageOutput))
    for value in state.outputs[declared.id]:
        if isinstance(value, Turn):
            if options.detect_only:
                continue
            _turn_pixels(state, value, options)
        if isinstance(value, Transformation):
            placed = value.place(state.stored)
            if placed is not state.stored:
                state.store(placed)
    return run.metadata


def _listed(stage: FilterStage, options: PipelineOptions) -> Stage:
    """Return the listed stage that a built-in stage's number stands for."""
    return next(each for each in options.stages if FILTER_STAGES[each.id] == stage)


def _turn_pixels(state: _PageState, turn: Turn, options: PipelineOptions) -> None:
    """Turn the scan's pixels, which loses nothing.

    Every later stage then works in the upright image's coordinates.
    """
    orient = options.orient or turned_upright
    state.turn_source(lambda source: orient(source, turn.degrees), turn.degrees)


@declared_stage(
    id="st-fix-orientation",
    name="Fix Orientation",
    scope=Scope.SCAN,
    left_out=QT_TRANSLATE_NOOP("StageFinding", "Scans stay as they were scanned."),
)
def fix_orientation(run: PageRun) -> Turn:
    """Return the turn and the trim stored for the page's scan.

    The trim becomes the transformation's first crop, which Split Pages narrows
    further.
    """
    filter_ = run.settings.fix_orientation_filter
    image_id = run.page_id.image_id
    rotation = filter_.get_rotation(image_id)
    run.metadata["rotation_degrees"] = rotation.degrees
    width, height = rotation.rotate_dimensions(*run.geometry.oriented_size)
    trim_area = filter_.trim_crop_area(image_id, (round(width), round(height)))
    if trim_area is None:
        return Turn(degrees=rotation.degrees)
    if not run.options.detect_only:
        run.metadata["trim_area"] = trim_area.tolist()
    return Turn(degrees=rotation.degrees, trim=_polygon(trim_area))


@declared_stage(
    id="st-split-pages",
    name="Split Pages",
    scope=Scope.SCAN,
    left_out=QT_TRANSLATE_NOOP("StageFinding", "Each scan becomes one page."),
)
def split_pages(run: PageRun, scan: ScanViews, turn: Turn | None) -> SplitLine:
    """Find or read the scan's layout and return this page's region of it."""
    state, page_id, detect = scan.state, run.page_id, run.detect
    filter_ = run.settings.page_split_filter
    dbg = run.options.debug_images_for(FilterStage.PAGE_SPLIT)
    rotation_degrees = 0 if turn is None else turn.degrees

    width, height = state.full_size
    trim_area = run.geometry.trim_area
    detected = False
    if detect and not filter_.keeps_stored_layout(
        page_id, (width, height), rotation_degrees, trim_area
    ):
        detected = filter_.settle(
            state.source_gray,
            page_id,
            dpi=state.source_dpi,
            rotation_degrees=rotation_degrees,
            trim_area=trim_area,
            dbg=dbg,
            full_size=state.full_size,
        ).detected
    if dbg is not None and not detected:
        filter_.detect_split(
            state.source_gray,
            page_id,
            dpi=state.source_dpi,
            store_result=False,
            rotation_degrees=rotation_degrees,
            trim_area=trim_area,
            dbg=dbg,
            full_size=state.full_size,
        )

    params = filter_.get_params(page_id)
    metadata = run.metadata
    metadata["layout_type"] = params.layout_type.value
    metadata["is_manual"] = params.is_manual()

    if params.page_layout is None:
        return SplitLine()

    metadata["num_sub_pages"] = params.page_layout.num_sub_pages
    metadata["page_layout"] = params.page_layout.layout_type.value
    metadata["cutters_x"] = _cutters_x(params.page_layout)
    metadata["image_width"] = width
    area = page_crop_area(params.page_layout, page_id.sub_page, (width, height))
    if area is None:
        logger.debug(
            "No usable {} region in layout {}; keeping the whole image",
            page_id.sub_page,
            params.page_layout.layout_type,
        )
        return SplitLine()

    metadata["crop_area"] = merge_with_trim(area, trim_area).tolist()
    return SplitLine(page_area=_polygon(area))


def _cutters_x(layout: PageLayout) -> list[tuple[float, float]]:
    """Return the x of each cutter of a layout at its top and its bottom end."""
    spans = []
    for cutter in (layout.cutter1, layout.cutter2)[: layout.num_cutters]:
        if cutter is not None:
            top, bottom = sorted(cutter, key=lambda point: point[1])
            spans.append((top[0], bottom[0]))
    return spans


@declared_stage(
    id="st-deskew",
    name="Deskew",
    scope=Scope.PAGE,
    left_out=QT_TRANSLATE_NOOP("StageFinding", "Pages keep their skew."),
)
def deskew(run: PageRun, scan: ScanViews, turn: Turn | None) -> Skew:
    """Find or read the angles that straighten the page."""
    state, page_id, options, detect = scan.state, run.page_id, run.options, run.detect
    filter_ = run.settings.deskew_filter
    dependencies = DeskewDependencies.of(
        state.xform.pre_crop_area,
        0 if turn is None else turn.degrees,
        dpi=state.dpi.horizontal,
        measures_polarity=options.black_on_white_detection.enabled,
    )

    dbg = options.debug_images_for(FilterStage.DESKEW)
    skew = None
    if detect and filter_.needs_detection(page_id, dependencies):
        skew = filter_.detect_skew(
            state.detection_view(options.black_on_white_detection, dbg, DETECTION_DPI),
            page_id,
            dependencies=dependencies,
            dpi=state.dpi_at(DETECTION_DPI),
            dbg=dbg,
        )
    elif dbg is not None:
        filter_.detect_skew(
            state.detection_view(options.black_on_white_detection, dbg, DETECTION_DPI),
            page_id,
            store_result=False,
            dpi=state.dpi_at(DETECTION_DPI),
            dbg=dbg,
        )

    params = filter_.get_params(page_id)
    detected_from = (
        dependencies
        if params.is_manual()
        else params.dependencies.filled_from(dependencies)
    )
    if detect and params.dependencies != detected_from:
        recorded = params.model_copy(update={"dependencies": detected_from})
        if filter_.settings.replace_params(page_id, params, recorded):
            params = recorded
        else:
            params = filter_.get_params(page_id)
    run.metadata.update(
        {
            "skew_angle": params.deskew_angle_deg,
            "oblique_angle": params.oblique_angle_deg,
            "is_manual": params.is_manual(),
            "detected_by": None if skew is None else skew.method,
            "confident": skew is None or skew.is_confident(),
        }
    )
    return Skew(
        rotation_deg=params.deskew_angle_deg, oblique_deg=params.oblique_angle_deg
    )


def _outside_source_key(state: _PageState) -> tuple:
    """Identify the mask :meth:`_PageState.outside_source_mask` makes for this state."""
    xform = state.xform
    rect = xform.resulting_rect
    return (
        state.full_size,
        xform.transform.tobytes(),
        np.asarray(xform.resulting_pre_crop_area).tobytes(),
        (rect.x, rect.y, rect.width, rect.height),
    )


@declared_stage(
    id="st-select-content",
    name="Select Content",
    scope=Scope.PAGE,
    prefers=(
        Prefers(
            deskew,
            reason=QT_TRANSLATE_NOOP(
                "StageFinding",
                "The content box comes out looser when the page is not straight yet.",
            ),
        ),
    ),
    left_out=QT_TRANSLATE_NOOP("StageFinding", "The whole page counts as content."),
)
def select_content(run: PageRun, scan: ScanViews) -> ContentArea:
    """Find or read the page's boxes, in the view the stages above leave.

    Without detection the stored boxes are used as they are.
    """
    state, page_id, sequence, options = (
        scan.state,
        run.page_id,
        run.settings,
        run.options,
    )
    filter_ = sequence.select_content_filter
    dbg = options.debug_images_for(FilterStage.SELECT_CONTENT)
    page_detected = content_detected = False
    if run.detect:
        params, page_detected, content_detected = filter_.settle(
            lambda: state.detection_view(
                options.black_on_white_detection, dbg, SELECT_CONTENT_DPI
            ),
            page_id,
            dpi=float(state.dpi.horizontal),
            outside=lambda: state.outside_source_mask(SELECT_CONTENT_DPI),
            outside_key=_outside_source_key(state),
            page_outline=_polygon_points(state.xform.resulting_pre_crop_area),
            view_transform=state.xform.transform,
            image_size=state.view_size(),
            dbg=dbg,
        )
    else:
        params = filter_.get_params(page_id)
    if dbg is not None and not (page_detected and content_detected):
        _debug_select_content(
            state,
            page_id,
            sequence,
            options,
            dbg,
            page=not page_detected,
            content=not content_detected,
        )

    box = params.content_box
    page_box = params.page_box
    run.metadata.update(
        {
            "content_detection_mode": params.content_detection_mode.value,
            "page_detection_mode": params.page_detection_mode.value,
            "content_box": {
                "x": box.x,
                "y": box.y,
                "width": box.width,
                "height": box.height,
            },
            "page_box": {
                "x": page_box.x,
                "y": page_box.y,
                "width": page_box.width,
                "height": page_box.height,
            },
        }
    )
    return ContentArea(selection=params, view=_matrix(state.xform.transform))


def _debug_select_content(
    state: _PageState,
    page_id: PageId,
    sequence: StageSequence,
    options: PipelineOptions,
    dbg: DebugImages,
    *,
    page: bool,
    content: bool,
) -> None:
    """Run the finders that did not run for their images, storing nothing."""
    filter_ = sequence.select_content_filter
    view = state.detection_view(
        options.black_on_white_detection, dbg, SELECT_CONTENT_DPI
    )
    dpi = float(state.dpi.horizontal)
    outside = state.outside_source_mask(SELECT_CONTENT_DPI)
    frame = state.view_size()
    if page:
        filter_.detect_page(
            view,
            page_id,
            dpi=dpi,
            store_result=False,
            outside=outside,
            dbg=dbg,
            frame_size=frame,
        )
    if content:
        filter_.detect_content(
            view,
            page_id,
            dpi=dpi,
            store_result=False,
            outside=outside,
            page_box=filter_.get_params(page_id).page_box.to_content_box(),
            dbg=dbg,
            frame_size=frame,
        )


@declared_stage(
    id="st-margins",
    name="Margins",
    scope=Scope.PAGE,
    left_out=QT_TRANSLATE_NOOP(
        "StageFinding", "Pages get no margins and keep their own sizes."
    ),
)
def margins(run: PageRun, area: ContentArea | None) -> Sheet:
    """Lay the page out around its content.

    Margins and alignment decide the sheet around the content box, which the
    transformation is then cropped to. Without a content box the whole page is
    the content.
    """
    page_id = run.page_id
    filter_ = run.settings.page_layout_filter
    xform = run.geometry.compose()

    view = xform.resulting_rect
    page_rect, content_rect = (view, view) if area is None else area.seen_in(xform)
    adapted_content = adapt_content_rect(xform, content_rect)

    content_width_mm, content_height_mm = rect_size_mm(xform, content_rect)
    auto_margins_mm = (
        calc_margins_mm(xform, page_rect, content_rect)
        if filter_.get_params(page_id).auto_margins
        else None
    )
    update = filter_.settings.update_content_size_and_get_aggregate(
        page_id,
        _as_content_rect(page_rect),
        _as_content_rect(content_rect),
        ContentSize(width_mm=content_width_mm, height_mm=content_height_mm),
        auto_margins_mm,
    )
    params = update.params
    aggregate = update.aggregate_after
    sheet = Sheet(
        content=(
            content_rect.x,
            content_rect.y,
            content_rect.width,
            content_rect.height,
        ),
        margins=params,
        shared_size_mm=(aggregate.width_mm, aggregate.height_mm),
        content_outline=_polygon(xform.map_polygon_back(adapted_content.to_polygon())),
    )

    hard_margins = params.hard_margins_mm
    final_rect = sheet.place(run.geometry).compose().resulting_rect
    run.metadata.update(
        {
            "aggregate_size_changed": update.aggregate_changed,
            "margins": {
                "left": hard_margins.left,
                "right": hard_margins.right,
                "top": hard_margins.top,
                "bottom": hard_margins.bottom,
            },
            "alignment": {
                "horizontal": params.alignment.horizontal.value,
                "vertical": params.alignment.vertical.value,
            },
            "page_size_px": (round(final_rect.width), round(final_rect.height)),
        }
    )
    return sheet


def _polygon(points: NDArray[np.float64]) -> Polygon:
    return tuple((float(x), float(y)) for x, y in points)


def _matrix(matrix: NDArray[np.float64]) -> tuple[tuple[float, float, float], ...]:
    return tuple((float(a), float(b), float(c)) for a, b, c in matrix)


def _as_content_rect(rect: Rect) -> ContentRect:
    return ContentRect(x=rect.x, y=rect.y, width=rect.width, height=rect.height)


@declared_stage(
    id="st-output",
    name="Output",
    scope=Scope.PAGE,
    left_out=QT_TRANSLATE_NOOP(
        "StageFinding", "No stage writes the page, so there is nothing to export."
    ),
)
def output(
    run: PageRun, scan: ScanViews, selected: ContentArea | None, sheet: Sheet | None
) -> OutputPage:
    """Render the page.

    The view is resampled at the output resolution through the page's
    transformation, in gray when the output takes no colour from the page, and
    then only in the area
    :func:`~scantailor.filters.output.generator.black_and_white_area` gives. The page
    for the view's tabs is whole and has the scan's colours. Content, page outline and
    zones are mapped into the whole view's pixels. Auto picture zones the render settles
    are stored in the page's parameters. The content is what Margins laid the
    page out around, or the content box when no Margins handed it on. With
    neither, the whole page is content.
    """
    from scantailor.filters.output.generator import (
        black_and_white_area,
        generate_output,
    )

    state, page_id, sequence, options = (
        scan.state,
        run.page_id,
        run.settings,
        run.options,
    )
    polygon = None
    if sheet is not None:
        polygon = np.array(sheet.content_outline, dtype=np.float64)
    elif selected is not None:
        _, content_rect = selected.seen_in(state.xform)
        polygon = state.xform.map_polygon_back(
            adapt_content_rect(state.xform, content_rect).to_polygon()
        )
    memo = options.output_memo
    # A run that records debug images has to go through every step, and a
    # dewarper has no value to compare.
    if (
        options.source_key is None
        or options.debug_images is not None
        or options.dewarper is not None
    ):
        memo = None
    inputs = kept = None
    if memo is not None:
        content_key = None if polygon is None else polygon.tobytes()
        inputs = (page_id, options.source_key, state.geometry(), content_key)
        # Another thread's render can replace ``last`` at any time.
        last = memo.last
        if last is not None and last.inputs == inputs:
            kept = last
    if kept is not None:
        state.adopt_polarity(kept.black_on_white)
    elif options.polarity is not None and (
        options.polarity.measured_on == state.polarity_inputs(options.source_key)
    ):
        state.adopt_polarity(options.polarity.black_on_white)
    params = _settled_polarity(state, page_id, sequence, options)

    metadata = run.metadata
    metadata.update(
        {
            "black_on_white": params.black_on_white,
            "color_mode": params.color_mode.value,
            "despeckle_level": params.despeckle_level.value,
            "despeckle_strength": params.despeckle_strength,
            "binarization_method": params.binarization.method.value,
            "dewarping_mode": params.dewarping.mode.value,
        }
    )

    if options.detect_only:
        return _Rendered(content=polygon)

    # The resolution of the render is Output's own, so it is set here and not
    # returned for the stages below.
    state.store(replace(state.stored, output_dpi=params.output_dpi))
    content_polygon = (
        None if polygon is None else _polygon_points(state.to_view(polygon))
    )
    width, height = state.view_size()
    area = black_and_white_area(params, content_polygon, (height, width))
    steps = None
    if memo is not None:
        steps = (
            OutputSteps(inputs, params) if kept is None else kept.start(params, area)
        )
        state.adopt_views(steps)
    takes_color = RenderParams.from_params(params).takes_color
    view = state.view() if takes_color else state.gray_view(area)
    cut = state.gray_cut
    extras_page = state.view() if options.keep_output_extras else None
    if steps is not None:
        state.leave_views(steps)
    rect = state.xform.resulting_rect
    page_outline = _polygon_points(
        state.xform.resulting_pre_crop_area - [rect.x, rect.y]
    )
    width, height = state.full_size
    source_outline = _polygon_points(
        state.to_view(
            np.array([(0, 0), (width, 0), (width, height), (0, height)], dtype=float)
        )
    )
    found = _FoundModel()
    source = _dewarper_source(
        state, view, page_id, params, options, found, steps, polygon
    )
    post_deskew_angle = None if steps is None else steps.post_deskew_angle
    if post_deskew_angle is None:
        post_deskew_angle, source = measure_post_deskew(
            view, params, source, page_outline
        )
        if steps is not None:
            steps.post_deskew_angle = post_deskew_angle
    if (
        params.needs_dewarping()
        and post_deskew_angle != params.dewarping.post_deskew_angle
    ):
        params = params.with_dewarping(
            params.dewarping.model_copy(update={"post_deskew_angle": post_deskew_angle})
        )
        sequence.output_filter.settings.set_post_deskew_angle(
            page_id, post_deskew_angle
        )
    # Black and white output frees the view before it binarises the page,
    # which it can only do while no other reference to it is left.
    del view
    # Only automatic dewarping reads the source again: its gray, for the page's
    # edges. It drops that itself once it has the model.
    finds_edges = params.dewarping.is_auto() and callable(source)
    state.drop_source(keep_gray=finds_edges)
    result = generate_output(
        state.take_view(takes_color),
        params,
        dewarper=source,
        color_options=params.color_common,
        content_polygon=content_polygon,
        page_outline=page_outline,
        picture_zones=_view_zones(state, params.picture_zones),
        fill_zones=_view_zones(state, params.fill_zones),
        source_outline=source_outline,
        keep_despeckle_source=options.keep_output_extras,
        dbg=options.debug_images_for(FilterStage.OUTPUT),
        steps=steps,
        cut=cut,
    )
    if memo is not None and steps is not None:
        steps.freeze()
        # Rendering settles the angle that levels a dewarped page.
        steps.params, memo.last = params, steps

    metadata["is_binary"] = result.is_binary
    metadata["was_dewarped"] = result.was_dewarped
    metadata["output_dpi"] = (params.output_dpi.horizontal, params.output_dpi.vertical)
    metadata["post_deskew_angle"] = post_deskew_angle

    extras = (
        OutputExtras(
            page=extras_page,
            despeckle_source=result.despeckle_source,
            despeckle_dpi=round(
                min(params.output_dpi.horizontal, params.output_dpi.vertical)
            ),
            picture_mask=_mask_on_page(result.picture_mask, extras_page),
            dewarp_metrics=found.metrics,
        )
        if extras_page is not None
        else None
    )
    auto_zones = None
    if result.auto_picture_zones is not None:
        auto_zones = AutoPictureZones(
            zones=tuple(
                _source_picture_zone(state, zone) for zone in result.auto_picture_zones
            ),
            picture_shape=params.picture_shape,
        )
        sequence.output_filter.settings.replace_auto_picture_zones(page_id, auto_zones)
    return _Rendered(
        content=polygon,
        result=result,
        distortion_model=found.as_source_spec(state),
        extras=extras,
        dewarp_metrics=found.metrics,
        auto_zones=auto_zones,
    )


DEFAULT_STAGES = (fix_orientation, split_pages, deskew, select_content, margins, output)
"""The built-in stages in the order a new project runs them."""

FILTER_STAGES = {
    declared.id: stage
    for declared, stage in zip(DEFAULT_STAGES, FilterStage, strict=True)
}
"""The stage number each built-in id stands for.

:data:`DEFAULT_STAGES` lists the built-in stages in the order of
:class:`~scantailor.core.stage_sequence.FilterStage`.
"""


def run_order(stage_list: Sequence[Stage]) -> list[FilterStage]:
    """Return the built-in stages a stage list names, in the order they run.

    That is the order of :func:`~scantailor.core.stages.in_run_order`. Lists with the
    same run order give the same pages.

    Args:
        stage_list (Sequence[Stage]): The stages, first to last.

    Raises:
        StageListError: If the list has a stage that is not one of
            :data:`DEFAULT_STAGES` as declared there.
            The code that runs is picked by id, so another declaration under a
            built-in id would be checked as one stage and run as another.
    """
    unknown = [stage for stage in stage_list if stage not in DEFAULT_STAGES]
    if unknown:
        raise StageListError(
            *(Finding(Rule.NOT_IN_THE_PIPELINE, (each.named,)) for each in unknown)
        )
    return [FILTER_STAGES[stage.id] for stage in in_run_order(stage_list)]


def _settled_polarity(
    state: _PageState,
    page_id: PageId,
    sequence: StageSequence,
    options: PipelineOptions,
) -> Params:
    """Return the page's output parameters with the polarity Output works in.

    When Output takes the measured polarity and the user has not chosen one,
    a measured polarity that differs from the stored one is stored.
    """
    settings = sequence.output_filter.settings
    if options.black_on_white_detection.output and not options.detect_only:
        dbg = options.debug_images_for(FilterStage.OUTPUT)
        settings.set_detected_black_on_white(page_id, state.is_black_on_white(dbg))
    return settings.get_params(page_id)


def _mask_on_page(
    mask: NDArray[np.bool_] | None, page: NDArray[np.uint8]
) -> PackedMask | None:
    """Return the picture mask if it lies on the pixels of ``page``."""
    if mask is None or mask.shape != page.shape[:2]:
        return None
    return PackedMask.of(mask)


@dataclass
class _FoundModel:
    """The distortion model detection gave the page, in view pixels."""

    model: DistortionModel | None = None
    """The model, once one worked."""
    metrics: DewarpMetrics | None = None
    """What automatic detection found, whether or not it gave a model.

    None for the other modes.
    """

    def dewarper_for(
        self,
        detected: tuple[DistortionModel | None, DewarpMetrics | None],
        depth: float,
    ) -> CylindricalSurfaceDewarper | None:
        """Build the dewarper for a detected model, remembering it if it works."""
        model, self.metrics = detected
        dewarper = dewarper_from_model(model, depth)
        if dewarper is not None:
            self.model = model
        return dewarper

    def as_source_spec(self, state: _PageState) -> DistortionModelSpec | None:
        """Return the model as page edges in source coordinates, or None."""
        model = self.model
        if model is None or model.top_curve is None or model.bottom_curve is None:
            return None
        rect = state.xform.resulting_rect
        origin = np.array([rect.x, rect.y])

        def edge(polyline: NDArray[np.float64]) -> tuple[tuple[float, float], ...]:
            return tuple(
                (float(x), float(y))
                for x, y in state.xform.map_polygon_back(polyline + origin)
            )

        return DistortionModelSpec(
            top=edge(model.top_curve.polyline),
            bottom=edge(model.bottom_curve.polyline),
        )


def _detected_model(
    gray: NDArray[np.uint8],
    dpi: tuple[float, float],
    content: tuple[float, float, float, float],
    spine_on_right: bool,
    params: Params,
    state: _PageState,
    dbg: DebugImages | None,
) -> tuple[DistortionModel | None, DewarpMetrics]:
    """Fit the page curvature to its text lines and page edges.

    Text lines are traced on ``gray``, the page as laid out for output. The
    page edges are traced on the source image, where the paper still meets its
    surroundings; the view shows margins only. The model comes back in the
    view's pixels, with what the detection found. The model is None when the
    curves give no valid model or the model is refused; the page is then left
    undewarped.
    """
    rect = state.xform.resulting_rect
    view_to_resulting = np.array(
        [[1.0, 0.0, rect.x], [0.0, 1.0, rect.y], [0.0, 0.0, 1.0]]
    )
    to_source = state.xform.transform_back @ view_to_resulting
    source_gray = state.source_gray
    detected = detect_distortion_model(
        gray,
        dpi,
        content,
        spine_on_right,
        edge_gray=source_gray if params.black_on_white else 255 - source_gray,
        to_edge_image=to_source[:2],
        min_span_percent=params.dewarp_min_span_percent,
        dbg=dbg,
    )
    model = detected.model
    if model is None or model.top_curve is None or model.bottom_curve is None:
        return None, detected.metrics
    return (
        DistortionModel(
            top_curve=Curve.from_polyline(state.to_view(model.top_curve.polyline)),
            bottom_curve=Curve.from_polyline(
                state.to_view(model.bottom_curve.polyline)
            ),
        ),
        detected.metrics,
    )


def _polygon_points(polygon: NDArray[np.float64]) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y in polygon]


def _view_zones(
    state: _PageState, specs: Sequence[PictureZoneSpec | FillZoneSpec]
) -> list[Zone]:
    """Zones from the output parameters, moved into the view's pixels."""
    return [
        Zone(
            spline=ZoneSpline(
                points=state.to_view(np.asarray(spec.points, dtype=np.float64)),
                is_smooth=spec.is_smooth,
            ),
            properties=spec.properties,
        )
        for spec in specs
        if spec.points
    ]


def _source_picture_zone(state: _PageState, zone: Zone) -> PictureZoneSpec:
    """A picture zone in the view's pixels, moved back into source coordinates."""
    rect = state.xform.resulting_rect
    points = state.xform.map_polygon_back(
        zone.spline.points + np.array([rect.x, rect.y])
    )
    assert isinstance(zone.properties, PictureZoneProperties)
    return PictureZoneSpec(
        points=tuple((float(x), float(y)) for x, y in points),
        properties=zone.properties,
    )


def _dewarper_source(
    state: _PageState,
    view: NDArray[np.uint8],
    page_id: PageId,
    params: Params,
    options: PipelineOptions,
    found: _FoundModel,
    steps: OutputSteps | None,
    polygon: NDArray[np.float64] | None,
) -> DewarperSource | None:
    """Pick how the page is dewarped, as the output parameters ask.

    Automatic and marginal models are detected on the illumination-normalised
    gray page that the output generator hands to the returned function; the
    automatic one also reads the page edges off the source. A model that
    ``steps`` holds is used instead, and a detected one is left there. The model
    that works is left in ``found``.
    """
    if options.dewarper is not None:
        return options.dewarper
    mode = params.dewarping.mode
    depth = params.depth_perception

    if mode == DewarpingMode.MANUAL:
        spec = params.distortion_model
        if not spec.is_defined():
            return None
        return dewarper_from_polylines(
            state.to_view(np.asarray(spec.top, dtype=np.float64)),
            state.to_view(np.asarray(spec.bottom, dtype=np.float64)),
            depth,
        )
    if mode == DewarpingMode.OFF:
        return None
    if steps is not None and steps.detected is not None:
        return found.dewarper_for(steps.detected, depth)

    if polygon is None:
        content = (0.0, 0.0, float(view.shape[1]), float(view.shape[0]))
    else:
        corners = state.to_view(polygon)
        low, high = corners.min(axis=0), corners.max(axis=0)
        content = (
            float(low[0]),
            float(low[1]),
            float(high[0] - low[0]),
            float(high[1] - low[1]),
        )

    dbg = options.debug_images_for(FilterStage.OUTPUT)
    spine_on_right = page_id.sub_page != SubPage.RIGHT_PAGE

    def detect(gray: NDArray[np.uint8]) -> CylindricalSurfaceDewarper | None:
        if mode == DewarpingMode.AUTO:
            dpi = (params.output_dpi.horizontal, params.output_dpi.vertical)
            detected = _detected_model(
                gray, dpi, content, spine_on_right, params, state, dbg
            )
            state.drop_source()
        else:
            model = build_marginal_model(gray, content, spine_on_right, dbg=dbg)
            detected = model, None
        if steps is not None:
            steps.detected = detected
        return found.dewarper_for(detected, depth)

    return detect


def process_batch(
    images: list[tuple[NDArray[np.uint8], PageId]],
    sequence: StageSequence,
    options: PipelineOptions | None = None,
) -> list[PipelineResult]:
    """Process multiple images through the pipeline.

    When the run reaches Page Layout, every page's geometry is computed first so
    that all pages are sized against the same aggregate, whatever their order.

    Args:
        images: List of (image, page_id) tuples.
        sequence: The stage sequence with configured filters.
        options: Pipeline execution options.

    Returns:
        List of PipelineResult for each input image.

    Raises:
        ValueError: If :func:`~scantailor.core.stages.plan` refuses
            ``options.stages`` for one of the pages. No page has run by then.

    Example:
        >>> results = process_batch(
        ...     [(image1, page_id1), (image2, page_id2)],
        ...     sequence,
        ... )
    """
    if options is None:
        options = PipelineOptions()

    running = checked_stages([page_id for _, page_id in images], sequence, options)
    if FilterStage.PAGE_LAYOUT in running:
        fix_aggregate_page_size(images, sequence, options)
        detect_from = FilterStage.OUTPUT
    else:
        detect_from = options.start_stage

    return [
        _run_stages(image, page_id, sequence, options, detect_from)
        for image, page_id in images
    ]


def fix_aggregate_page_size(
    images: list[tuple[NDArray[np.uint8], PageId]],
    sequence: StageSequence,
    options: PipelineOptions,
) -> None:
    """Run every page's geometry so the page layout settings know all content sizes.

    The final page size depends on the largest aligned page, which is only
    known once every page has been measured. Pixels from this pass are discarded.
    Detection stops at ``options.end_stage`` when it is not Output.
    """
    for image, page_id in images:
        detect_geometry(image, page_id, sequence, options)


def detect_geometry(
    image: NDArray[np.uint8] | Callable[[], NDArray[np.uint8]],
    page_id: PageId,
    sequence: StageSequence,
    options: PipelineOptions,
    full_size: tuple[int, int] | None = None,
    quiet: bool = False,
) -> MeasuredPolarity | None:
    """Run one page's stages above Output, storing what detection settles.

    Nothing is rendered, so ``image`` may be the decoded image shrunk to
    :data:`DETECTION_DPI`: every stage then settles as it does on the full-size
    image, within the difference the shrinking makes to the pixels.

    A page is settled when no stage reads its pixels: each has parameters that
    its own rule keeps for the page as it is now, and none records debug
    images. Given ``image`` as a function and ``full_size``, a settled page
    never has the function called, so the caller can put the decode in it.

    Args:
        image (NDArray[np.uint8] | Callable[[], NDArray[np.uint8]]): The
            decoded image, before Fix Orientation, or a function giving it, such
            as :func:`hand_over` makes. The function is called at most once, and
            what it returns is freed once the page's gray is made.
        page_id (PageId): The page.
        sequence (StageSequence): Stages that store the page's parameters.
        options (PipelineOptions): ``dpi`` is the full-size image's resolution;
            detection stops at ``end_stage`` when it is not Output.
        full_size (tuple[int, int] | None): Width and height of the decoded
            image ``image`` was shrunk from, or has when it was not shrunk;
            None takes it from ``image``, which is then read at once.
        quiet (bool): Log no line per stage.

    Returns:
        MeasuredPolarity | None: As in :attr:`PipelineResult.polarity`.

    Raises:
        ValueError: If :func:`~scantailor.core.stages.plan` refuses
            ``options.stages`` for this page.
    """
    end_stage = options.end_stage
    if end_stage == FilterStage.OUTPUT:
        order = checked_stages([page_id], sequence, options)
        measuring = stages_above(order, FilterStage.OUTPUT)
        if not measuring:
            return None
        end_stage = measuring[-1]
    return _run_stages(
        image,
        page_id,
        sequence,
        replace(options, end_stage=end_stage),
        detect_from=options.start_stage,
        render=False,
        full_size=full_size,
        quiet=quiet,
    ).polarity


class _PixelsWantedError(Exception):
    """A stage asked for the pixels of a page that was to be judged without them."""


def is_settled(
    page_id: PageId,
    sequence: StageSequence,
    options: PipelineOptions,
    full_size: tuple[int, int],
) -> bool:
    """Tell whether :func:`detect_geometry` would leave a page's pixels unread.

    It runs the same stages, and stops at the first one that has something to detect.
    Nothing is logged per stage.

    Args:
        page_id (PageId): The page.
        sequence (StageSequence): Stages holding the page's parameters. What a run
            stores without looking at the page is stored in them.
        options (PipelineOptions): As for :func:`detect_geometry`, without debug
            images.
        full_size (tuple[int, int]): As for :func:`detect_geometry`.
    """

    def pixels() -> NDArray[np.uint8]:
        raise _PixelsWantedError

    try:
        detect_geometry(pixels, page_id, sequence, options, full_size, quiet=True)
    except _PixelsWantedError:
        return False
    return True
