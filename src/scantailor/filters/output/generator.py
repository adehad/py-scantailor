"""Output image generator for the output filter.

This module provides functions for generating final output images
with binarization, despeckling, dewarping, and other processing.
"""

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, replace
from typing import Self

import cv2
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from scantailor.core.debug_images import DebugImages
from scantailor.core.estimate_background import normalize_illumination_gray
from scantailor.core.models import Dpi
from scantailor.core.sheet_area import SheetArea, SheetCut
from scantailor.core.zones import (
    FillZoneProperties,
    PictureZoneProperties,
    Zone,
    ZoneCategory,
)
from scantailor.dewarping.dewarper import CylindricalSurfaceDewarper
from scantailor.dewarping.distortion_model import DistortionModel
from scantailor.dewarping.metrics import DewarpMetrics
from scantailor.dewarping.raster_dewarper import (
    InterpolationMethod,
    compute_dewarp_maps,
    output_model_domain,
    remap_with_maps,
)
from scantailor.imageproc.background_color import dominant_background_color
from scantailor.imageproc.binarize import (
    binarize_bradley,
    binarize_edge_div,
    binarize_fox,
    binarize_grad,
    binarize_otsu,
    binarize_sauvola,
    binarize_window,
    binarize_wolf,
)
from scantailor.imageproc.binary_morphology import all_directions, hit_miss_replace
from scantailor.imageproc.despeckle import despeckle as despeckle_image
from scantailor.imageproc.filters import (
    bgr_to_gray,
    replace_brightness,
    savgol_filter_2d,
    wiener_color_filter,
    wiener_filter,
)
from scantailor.imageproc.packed_mask import PackedMask
from scantailor.imageproc.posterizer import posterize
from scantailor.imageproc.row_bands import RowBand, map_row_strips

from .binarization import BinarizationMethod, BinarizationOptions
from .color_mode import ColorMode
from .color_options import ColorCommonOptions, FillingColor
from .dewarping_options import DewarpingMode
from .mixed import (
    PictureLayers,
    apply_picture_layers,
    build_mixed_layer,
    colorize_ink,
    compose_mixed,
    compose_mixed_colored,
    compose_over_original,
    detect_picture_mask,
    find_auto_picture_zones,
    rasterize_picture_zones,
)
from .params import Params
from .picture_shape import PictureShape
from .raster import (
    Area,
    Polygon,
    PolygonArea,
    draw_area,
    draw_outside,
    encloses_no_pixel,
    fill_masked,
    paint_masked,
    polygon_mask,
)
from .render_params import RenderParams
from .split_output import SplitImages, split_mixed_output

# Receives the illumination-normalised gray page and returns the page's
# dewarper, or None when no usable distortion model can be built from it.
DewarperFactory = Callable[[NDArray[np.uint8]], CylindricalSurfaceDewarper | None]
DewarperSource = CylindricalSurfaceDewarper | DewarperFactory
_DEWARPING_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError, IndexError)
_POST_DESKEW_MODES = frozenset({DewarpingMode.MANUAL, DewarpingMode.MARGINAL})
_MASK_ON = 255
_WHITE = 255

# Window side and polynomial degree of the smoothing before binarisation, by the
# smaller output DPI: (largest DPI of the band, window, degree).
_SMOOTHING_BANDS = ((200, 5, 3), (400, 7, 4), (800, 11, 4))
_SMOOTHING_ABOVE_BANDS = (11, 2)
# Least paper kept around the content for black and white output, in pixels.
_CONTENT_MARGIN = 40
# Upstream morphologicalSmoothInPlace, in its order, each applied in all four
# directions: X black, space white, ? either, - black made white, + white made
# black. The first three remove bumps one pixel high and one to three long,
# shortest first; the rest fill notches of the same size.
_EDGE_SMOOTHING_PATTERNS = (
    ("XXX", " - ", "   "),
    ("X ?", "X  ", "X- ", "X- ", "X  ", "X ?"),
    ("X ?", "X ?", "X  ", "X- ", "X- ", "X- ", "X  ", "X ?", "X ?"),
    ("XX?", "XX?", "XX ", "X+ ", "X+ ", "X+ ", "XX ", "XX?", "XX?"),
    ("XX?", "XX ", "X+ ", "X+ ", "XX ", "XX?"),
    ("   ", "X+X", "XXX"),
)
_BILEVEL_GRAY_SPLIT = 128
_COLOR_CHANNELS = 3
# Bytes per pixel a strip of a mixed page takes while its text is drawn: the
# composed strip and the masks of each colour change. No less than the kernels
# in ``mixed`` take for strips of their own, or these would be cut up again on
# further threads.
_COMPOSE_BYTES_PER_PIXEL = 9

# Settings that do not change the ink after despeckling, the ink before it, the
# gray page and picture mask before binarising, the skew left after dewarping,
# and the page curves. Leaving one out only costs a recomputation, while listing
# one that matters shows the user a stale page. Each step's list holds all of the
# list of the step after it, so a kept result always comes with the ones it was
# made from. Only the picture mask reads ``picture_shape``, which ``start``
# compares for it separately.
_UNREAD_THROUGH_DESPECKLING = {
    "picture_shape": True,
    "picture_zones": True,
    "auto_picture_zones_shape": True,
    "fill_zones": True,
}
_UNREAD_BEFORE_DESPECKLING = {
    **_UNREAD_THROUGH_DESPECKLING,
    "despeckle_level": True,
    "despeckle_factor": True,
}
_UNREAD_BEFORE_BINARISING = {
    **_UNREAD_BEFORE_DESPECKLING,
    "binarization": {
        "method",
        "threshold_adjustment",
        "window_size",
        "sauvola_coef",
        "wolf_coef",
        "wolf_lower_bound",
        "wolf_upper_bound",
        "bradley_coef",
        "edge_div_kep",
        "edge_div_kbd",
        "morphological_smoothing",
    },
}
# ``fill_margins`` is not here, because with it on a page without content is
# left blank before its curves are looked for.
_UNREAD_BY_POST_DESKEW = {
    **_UNREAD_BEFORE_DESPECKLING,
    "binarization": {
        **dict.fromkeys(_UNREAD_BEFORE_BINARISING["binarization"], True),
        "savitzky_golay_smoothing": True,
        # ``enabled`` decides which view the gray they are measured on is from.
        "color_segmenter": {
            "noise_reduction",
            "red_threshold_adjustment",
            "green_threshold_adjustment",
            "blue_threshold_adjustment",
        },
    },
    "color_common": {
        "fill_offcut",
        "filling_color",
        "wiener_coef",
        "wiener_window_size",
        "posterization",
    },
    "dewarping": {"post_deskew_angle"},
}
_UNREAD_BY_DETECTION = {**_UNREAD_BY_POST_DESKEW, "depth_perception": True}


@dataclass
class OutputSteps:
    """What a render works out on the way, for a later render to start from.

    Attributes:
        inputs: Names the page, its pixels and its geometry by value.
        params: The output parameters.
        black_on_white: The measured polarity; None when it was not needed.
        view: The page at output resolution in the scan's colours, before Output
            changes it. None when neither the output nor the view's tabs took it.
        gray_view: The same resampled from the scan's gray; None when the output
            takes the colours. It is all of the sheet, or the part ``cut`` names.
        cut: The sheet ``gray_view`` was cut from; None when it is whole.
        detected: The page curves automatic or marginal dewarping found, None in
            place of the model when there are none, with the metrics of
            automatic dewarping. None when nothing was detected.
        post_deskew_angle: The skew measured after dewarping; None before that.
        gray: Black and white output only: the gray page that is binarised, of
            the size of ``gray_view``.
        was_dewarped: True when ``gray`` and ``ink`` are dewarped.
        keep: The dewarped mask of the kept area that goes with ``gray``; None
            when it was not dewarped or all is kept.
        picture: Mixed output only: the detected picture mask.
        ink: The binary page before despeckling, not set where there is ink.
        despeckled: The same after despeckling; None when despeckling is off.
    """

    inputs: Hashable
    params: Params
    black_on_white: bool | None = None
    view: NDArray[np.uint8] | None = None
    gray_view: NDArray[np.uint8] | None = None
    cut: SheetCut | None = None
    detected: tuple[DistortionModel | None, DewarpMetrics | None] | None = None
    post_deskew_angle: float | None = None
    gray: NDArray[np.uint8] | None = None
    was_dewarped: bool = False
    keep: PackedMask | None = None
    picture: PackedMask | None = None
    ink: PackedMask | None = None
    despeckled: PackedMask | None = None

    def start(self, params: Params, area: SheetArea | None = None) -> OutputSteps:
        """Return the steps a render of the same inputs with ``params`` can skip.

        Args:
            params (scantailor.filters.output.params.Params): Output parameters.
            area (scantailor.core.sheet_area.SheetArea | None): The part of the sheet
                the render works on; None for all of it.

        Returns:
            OutputSteps: A new record without the results that would differ, or
            that the render does not read.
        """
        # A render stores the curves it detects in ``distortion_model``, where
        # only manual dewarping reads them.
        curves = {} if params.dewarping.is_manual() else {"distortion_model": True}

        def same(unread: dict) -> bool:
            mine, theirs, unread = self.params, params, unread | curves
            return mine.model_dump(exclude=unread) == theirs.model_dump(exclude=unread)

        steps = replace(self, params=params)
        if self.params.output_dpi != params.output_dpi:
            steps.view = None
        kept_area = None if self.cut is None else self.cut.area
        moved = self.params.output_dpi != params.output_dpi or kept_area != area
        if moved or RenderParams.from_params(params).takes_color:
            steps.gray_view = steps.cut = None
        if not same(_UNREAD_BY_DETECTION):
            steps.detected = None
        if not same(_UNREAD_BY_POST_DESKEW):
            steps.post_deskew_angle = None
        if moved or not same(_UNREAD_BEFORE_BINARISING):
            steps.gray = steps.keep = steps.picture = None
        if self.params.picture_shape != params.picture_shape:
            steps.picture = None
        if not same(_UNREAD_BEFORE_DESPECKLING):
            steps.ink = None
        if not same(_UNREAD_THROUGH_DESPECKLING):
            steps.despeckled = None
        return steps

    def freeze(self) -> None:
        """Make the arrays read-only, because later renders share them."""
        for array in (self.view, self.gray_view, self.gray):
            if array is not None:
                array.flags.writeable = False


@dataclass
class OutputResult:
    """Result of output generation.

    Attributes:
        image: The output image, uint8, 2-D gray or BGR(A) like the input.
        is_binary: True when every pixel is 0 or 255 in a single channel.
        was_dewarped: True when the dewarper was applied.
        picture_mask: Mixed mode only; True where the output keeps the original
            gray levels or colours instead of black and white. None otherwise.
        ink_mask: Mixed mode with binarisation only; True where text ink is
            drawn. None otherwise.
        split: Layers of the page when split output is on, always with black
            text on a white page whatever ``black_on_white`` says; None otherwise.
        despeckle_source: Only when asked for with ``keep_despeckle_source`` and
            the page is binarised: the page just before despeckling, whatever
            the despeckle level, not set where there is text ink. None otherwise.
        auto_picture_zones: Mixed mode only: the auto picture zones that replace
            the page's stored ones, in the coordinates of the input image; empty
            when the page should have none. None when the stored ones stay.
    """

    image: NDArray[np.uint8]
    is_binary: bool = False
    was_dewarped: bool = False
    picture_mask: NDArray[np.bool_] | None = None
    ink_mask: NDArray[np.bool_] | None = None
    split: SplitImages | None = None
    despeckle_source: PackedMask | None = None
    auto_picture_zones: tuple[Zone, ...] | None = None


@dataclass(frozen=True)
class _PageLayout:
    """Where the page and its kept content lie in the image.

    Attributes:
        page_outline: The page outline as given, or None.
        page: The page, or None when it covers the image.
        keep: The pixels that are kept; everything else gets the margin colour.
            None when nothing is to be filled.
        normalized: Illumination-normalised gray of the page, already computed
            (for instance before dewarping); None to compute it when needed.
        cut: The sheet the image was cut from; None when it is a whole sheet.
    """

    page_outline: Polygon | None
    page: Area | None
    keep: Area | None
    normalized: NDArray[np.uint8] | None = None
    cut: SheetCut | None = None

    def draw_page(self) -> NDArray[np.bool_] | None:
        """Return the mask of the page, or None when it covers the image."""
        return None if self.page is None else draw_area(self.page)

    @classmethod
    def build(
        cls,
        shape: tuple[int, int],
        render: RenderParams,
        content_polygon: Polygon | None,
        page_outline: Polygon | None,
        source_outline: Polygon | None = None,
        cut: SheetCut | None = None,
    ) -> _PageLayout:
        """Describe the page and the area to keep by their polygons.

        The polygons are given in the sheet's pixels.

        Args:
            shape (tuple[int, int]): (height, width) of the image.
            render (RenderParams): Decides which fills are on.
            content_polygon (Sequence[tuple[float, float]] | None): Content area.
            page_outline (Sequence[tuple[float, float]] | None):
                Page outline; ignored when
                ``render.fill_outside_page_box`` is set, so that nothing is
                taken from the page area alone.
            source_outline (Sequence[tuple[float, float]] | None):
                Where the input has source pixels.
                Everything outside it is filled with the margin colour, and the
                background colour is sampled inside it. None means the whole
                image.
            cut (SheetCut | None): The sheet the image was cut from; None when
                the image is a whole sheet.

        Returns:
            _PageLayout: The layout.
        """
        if cut is not None:
            content_polygon, page_outline, source_outline = (
                None if polygon is None else cut.area.localized(polygon)
                for polygon in (content_polygon, page_outline, source_outline)
            )
        if render.fill_outside_page_box:
            page_outline = None
        page: tuple[Polygon, ...] = () if page_outline is None else (page_outline,)
        keep = page if render.fill_offcut else ()
        if render.fill_margins and content_polygon is not None:
            keep = (*keep, content_polygon)
        if source_outline is not None and not polygon_mask(shape, source_outline).all():
            keep = (*keep, source_outline)
            page = (*page, source_outline)
        return cls(
            page_outline,
            PolygonArea(shape, page) if page else None,
            PolygonArea(shape, keep) if keep else None,
            cut=cut,
        )


def black_and_white_area(
    params: Params, content_polygon: Polygon | None, sheet: tuple[int, int]
) -> SheetArea | None:
    """Return the part of the sheet whose pixels a page's output depends on.

    That is the content and a margin, for plain black and white output that
    fills its margins. The margin holds every pixel that the smoothing and the
    threshold read for a pixel of the content. Any other output reads pixels
    from the whole sheet: colours and pictures, dewarping, or margins it keeps.

    Args:
        params (scantailor.filters.output.params.Params): Output parameters.
        content_polygon (Sequence[tuple[float, float]] | None): Content area in
            the sheet's pixels; None when all of the sheet is content.
        sheet (tuple[int, int]): (height, width) of the sheet.

    Returns:
        scantailor.core.sheet_area.SheetArea | None: The part, or None for the
        whole sheet.
    """
    render = RenderParams.from_params(params)
    if (
        render.takes_color
        or params.needs_dewarping()
        or not render.fill_margins
        or content_polygon is None
    ):
        return None
    margin = max(_CONTENT_MARGIN, _binarization_reach(params, render))
    area = SheetArea.around(content_polygon, margin, sheet)
    return None if area.shape == sheet or 0 in area.shape else area


def _binarization_reach(params: Params, render: RenderParams) -> int:
    """Return how far from a pixel lie the gray levels that decide its ink.

    Each filter reads up to half its window away, from the result of the one
    before it. Levels a threshold takes from the whole image do not count.
    """
    options = params.color_common
    reach = 0
    if options.wiener_coef > 0.0:
        reach += options.wiener_window_size // 2
    if render.savitzky_golay_smoothing:
        reach += _smoothing_window(params.output_dpi)[0] // 2
    if params.binarization.method != BinarizationMethod.OTSU:
        reach += params.binarization.window_size // 2
    return reach


def generate_output(
    image: NDArray[np.uint8],
    params: Params,
    dewarper: DewarperSource | None = None,
    *,
    color_options: ColorCommonOptions | None = None,
    content_polygon: Polygon | None = None,
    page_outline: Polygon | None = None,
    picture_zones: Sequence[Zone] = (),
    fill_zones: Sequence[Zone] = (),
    keep_despeckle_source: bool = False,
    source_outline: Polygon | None = None,
    dbg: DebugImages | None = None,
    steps: OutputSteps | None = None,
    cut: SheetCut | None = None,
) -> OutputResult:
    """Generate the output image according to parameters.

    Polygons and zones are in the coordinates of the sheet, which is ``image``
    unless ``cut`` says otherwise. When the page is dewarped, the masks they
    produce are dewarped with it.

    Args:
        image (numpy.ndarray of numpy.uint8):
            Input image, 2-D gray or BGR(A) colour. Not modified. Its gray is
            all that is read unless ``RenderParams.takes_color``.
        params (scantailor.filters.output.params.Params): Output parameters.
        dewarper (Any): The page's dewarper, or a function
            that builds it from the illumination-normalised gray page. Used
            when ``params`` enable dewarping; None skips dewarping. A function
            that returns None skips it too.
        color_options (ColorCommonOptions | None): Options for the grayscale and
            colour paths; margin filling also applies to bilevel output.
            Defaults to ``params.color_common``.
        content_polygon (Sequence[tuple[float, float]] | None):
            Content area as (x, y) vertices.
            Margins outside it are filled when ``fill_margins`` is set, and then
            an area too small to cover a pixel, which Page Layout gives a page
            without content, makes the page blank, as in upstream. None means
            the whole image is content.
        page_outline (Sequence[tuple[float, float]] | None):
            Outline of the page as (x, y) vertices.
            What lies outside it is filled when ``fill_offcut`` is set. None
            means the whole image is page.
        picture_zones (Sequence[Zone]): Picture zones, used by mixed mode. Auto
            zones count only while ``params`` say they are up to date; see
            ``OutputResult.auto_picture_zones``.
        fill_zones (Sequence[Zone]): Fill zones, painted with their own colour
            after everything else.
        keep_despeckle_source (bool): Also return the page as it was before
            despeckling, for the despeckling preview.
        source_outline (Sequence[tuple[float, float]] | None):
            Outline of the source image in the
            coordinates of ``image``. Pixels outside it have nothing behind
            them and are always filled with the margin colour. None means
            ``image`` is all source.
        dbg (DebugImages | None): Receives the intermediate images of the
            generation, the illumination estimate and the despeckling.
        steps (OutputSteps | None): Results to take over where they are set, and
            the place to leave this render's. They stay in memory with it.
        cut (scantailor.core.sheet_area.SheetCut | None): The sheet when ``image``
            is only the part of it that ``black_and_white_area`` gives; None when
            ``image`` is all of it.

    Returns:
        OutputResult with the processed image.
    """
    color_options = color_options or params.color_common
    params = params.with_color_common(color_options)
    render = RenderParams.from_params(params)
    sheet = image.shape[:2] if cut is None else cut.area.sheet
    if (
        render.fill_margins
        and content_polygon is not None
        and encloses_no_pixel(content_polygon)
    ):
        return _blank_output(sheet, render)

    layout = _PageLayout.build(
        image.shape[:2], render, content_polygon, page_outline, source_outline, cut
    )
    drawn_zones, auto_zones, layout = _picture_zones_to_draw(
        image, params, render, layout, picture_zones, dbg
    )
    page = _PageGeometry.build(image, params, layout, drawn_zones, fill_zones, sheet)
    # Python frees an array only once no frame refers to it, and the names
    # here would keep the page as it was before dewarping to the end.
    del image, layout
    # Colour segmentation needs the page's colours besides its gray.
    gray = None if steps is None or render.color_segmentation else steps.gray
    if params.needs_dewarping() and dewarper is not None:
        if steps is None or gray is None:
            page = _dewarp_page(page, params, render, dewarper, dbg)
        elif steps.was_dewarped:
            page = _dewarp_masks(page, params, dewarper, steps)

    zones_to_fill, was_dewarped = page.fill_zones, page.was_dewarped
    if params.color_mode == ColorMode.BLACK_AND_WHITE:
        ink_colors = None
        if gray is None:
            gray, ink_colors = _binarization_gray(
                page.image, params, render, page.layout, dbg
            )
            if steps is not None:
                steps.gray, steps.was_dewarped = gray, was_dewarped
                keep = page.layout.keep
                steps.keep = keep if isinstance(keep, PackedMask) else None
        ink = None if steps is None else steps.ink
        keep = page.layout.keep if ink is None else None
        # The steps from here on set a page's memory peak, and the page's own
        # pixels and masks would only add to it.
        del page
        if ink is None:
            area = None if cut is None else cut.area
            # Equalised paper is as white as what lies past the outlines, and in
            # light text on dark that is black, which must not move the level.
            white = params.black_on_white and not render.normalize_illumination
            outlines = (page_outline, source_outline) if white else ()
            around = _pixels_around(area, [o for o in outlines if o is not None])
            binary = _binarized_and_cropped(gray, keep, params, dbg, area, around)
            del gray, keep
            if render.morphological_smoothing:
                binary = _morphological_smooth(binary, dbg)
            if steps is not None or keep_despeckle_source:
                ink = PackedMask.of(binary)
        else:
            binary = ink.bilevel()
        if steps is not None:
            steps.ink = ink
        # Despeckling stays the last step that changes which pixels are ink.
        binary = _despeckle(binary, params, dbg, steps)
        result = _binary_result(binary, ink_colors, params, render, dbg)
        result.despeckle_source = ink if keep_despeckle_source else None
    elif params.color_mode == ColorMode.COLOR_GRAYSCALE:
        result = _generate_grayscale_output(
            page.image, params, render, page.layout, dbg
        )
        del page
    else:
        parts = _mixed_parts(page, params, render, dbg, steps)
        layout = replace(page.layout, normalized=None)
        # Despeckling sets the memory peak, as above.
        del page
        result = _composed_mixed(
            parts, params, render, layout, keep_despeckle_source, dbg, steps
        )
        del parts
        _finish_mixed(result.image, params, render, layout)

    if zones_to_fill:
        result = _apply_fill_zones(result, zones_to_fill)
    if dbg is not None:
        _record_filled(result, params, render, dbg)
    if render.posterize and not render.need_binarization:
        result.image = _posterize(result.image, color_options)
        if dbg is not None:
            dbg.add(result.image, "posterized")
    result.was_dewarped = was_dewarped
    result.auto_picture_zones = auto_zones
    if render.split_output and result.picture_mask is not None:
        result.split = _split_layers(result, params, render)
    return result


def _blank_output(shape: tuple[int, int], render: RenderParams) -> OutputResult:
    """A white page, as upstream writes when no content is kept.

    Args:
        shape (tuple[int, int]): (height, width) of the page.
        render (RenderParams): Decides whether the page is split into layers.

    Returns:
        OutputResult: The page, binary, and split into white layers when split
            output is on.
    """
    blank = np.full(shape, _WHITE, dtype=np.uint8)
    result = OutputResult(image=blank, is_binary=True)
    if render.split_output:
        result.split = split_mixed_output(
            blank,
            render,
            np.ones(shape, dtype=np.bool_),
            np.zeros(shape, dtype=np.bool_),
        )
    return result


def _record_filled(
    result: OutputResult, params: Params, render: RenderParams, dbg: DebugImages
) -> None:
    """Record the page with its fill zones painted, under upstream's label.

    Upstream records nothing here for black and white output without colour
    segmentation.
    """
    if params.color_mode != ColorMode.BLACK_AND_WHITE:
        dbg.add(result.image, "fillZones")
    elif render.color_segmentation:
        dbg.add(result.image, "segmented_with_fill_zones")


def _split_layers(
    result: OutputResult, params: Params, render: RenderParams
) -> SplitImages:
    """Split a finished mixed page into its layers, with black text on white."""
    assert result.picture_mask is not None
    text_region = ~result.picture_mask
    image = result.image if params.black_on_white else _invert_polarity(result.image)
    ink = result.ink_mask
    if ink is None:
        ink = np.zeros(text_region.shape, dtype=bool)
    return split_mixed_output(image, render, text_region, ink)


@dataclass(frozen=True)
class _FillArea:
    """A fill zone on the output's pixel grid."""

    area: Area
    properties: FillZoneProperties


@dataclass(frozen=True)
class _PageGeometry:
    """The page's pixels and every mask derived from its geometry.

    All of it is on one pixel grid: the input image's, or the dewarped one.

    Attributes:
        image: Pixels the output stages work on.
        layout: Page and fill areas.
        picture_layers: Manual picture zones by layer; None unless the output is
            mixed.
        fill_zones: Fill zones to paint on the result.
        was_dewarped: True once the grid is the dewarped one.
    """

    image: NDArray[np.uint8]
    layout: _PageLayout
    picture_layers: PictureLayers | None
    fill_zones: tuple[_FillArea, ...]
    was_dewarped: bool = False

    @classmethod
    def build(
        cls,
        image: NDArray[np.uint8],
        params: Params,
        layout: _PageLayout,
        picture_zones: Sequence[Zone],
        fill_zones: Sequence[Zone],
        sheet: tuple[int, int],
    ) -> _PageGeometry:
        """Place the zones on the sheet, which only black and white output cuts."""
        return cls(
            image=image,
            layout=layout,
            picture_layers=(
                rasterize_picture_zones(picture_zones, sheet)
                if params.color_mode == ColorMode.MIXED
                else None
            ),
            fill_zones=_fill_areas(fill_zones, sheet),
        )


def _is_auto_zone(zone: Zone) -> bool:
    properties = zone.properties
    return (
        isinstance(properties, PictureZoneProperties)
        and properties.category is ZoneCategory.AUTO
    )


def _picture_zones_to_draw(
    image: NDArray[np.uint8],
    params: Params,
    render: RenderParams,
    layout: _PageLayout,
    zones: Sequence[Zone],
    dbg: DebugImages | None = None,
) -> tuple[list[Zone], tuple[Zone, ...] | None, _PageLayout]:
    """Pick the picture zones a render draws, detecting auto zones when due.

    Auto zones count only in mixed mode with rectangular pictures, and only
    when they were detected with the current picture shape options. Otherwise
    detection runs again on ``image``, before any dewarping, so that the zones
    share the coordinates of the other zones.

    Args:
        image (numpy.ndarray of numpy.uint8): Input image, 2-D gray or BGR(A).
        params (scantailor.filters.output.params.Params): Output parameters.
        render (RenderParams): Flags derived from ``params``.
        layout (_PageLayout): Page and fill areas of ``image``.
        zones (Sequence[Zone]): The page's picture zones, auto ones included.
        dbg (DebugImages | None): Receives the illumination estimate and the
            picture detector's steps when detection runs.

    Returns:
        tuple[list[Zone], tuple[Zone, ...] | None, _PageLayout]: The zones to
            draw; the auto zones that replace the stored ones, or None when
            those stay; and ``layout``, holding the illumination-normalised
            gray when detection made it.
    """
    if params.color_mode != ColorMode.MIXED:
        return list(zones), None, layout
    manual = [zone for zone in zones if not _is_auto_zone(zone)]
    options = params.picture_shape
    if options.shape != PictureShape.RECTANGULAR:
        outdated = params.auto_picture_zones_shape is not None or len(manual) < len(
            zones
        )
        return manual, () if outdated else None, layout
    if params.auto_picture_zones_shape == options:
        return list(zones), None, layout

    gray = bgr_to_gray(image if params.black_on_white else _invert_polarity(image))
    if render.normalize_illumination:
        gray = _normalized_gray(gray, layout, dbg)
        layout = replace(layout, normalized=gray)
    dpi = params.output_dpi
    found = tuple(
        find_auto_picture_zones(
            _wiener_gray(gray, params.color_common),
            (dpi.horizontal, dpi.vertical),
            options,
            dbg,
        )
    )
    return manual + list(found), found, layout


def _fill_areas(zones: Sequence[Zone], shape: tuple[int, int]) -> tuple[_FillArea, ...]:
    """The areas of the valid fill zones; other zones are skipped."""
    return tuple(
        _FillArea(PolygonArea(shape, (zone.spline.to_polygon(),)), zone.properties)
        for zone in zones
        if isinstance(zone.properties, FillZoneProperties) and zone.is_valid()
    )


@dataclass(frozen=True)
class _Warp:
    """The dewarping of a page and the rotation after it, for its pixels and masks.

    Attributes:
        maps: Where each output pixel comes from, for ``remap_with_maps``.
        angle: Rotation after dewarping in degrees, positive clockwise.
    """

    maps: tuple[NDArray[np.float32], NDArray[np.float32]]
    angle: float

    @classmethod
    def build(
        cls,
        dewarper: CylindricalSurfaceDewarper,
        shape: tuple[int, int],
        params: Params,
    ) -> Self | None:
        """Work out the maps; None when the distortion model is unusable."""
        size = (shape[1], shape[0])
        try:
            maps = compute_dewarp_maps(
                dewarper, size, output_model_domain(dewarper, size)
            )
        except _DEWARPING_ERRORS as error:
            logger.warning(
                "Dewarping skipped, the distortion model is unusable: {}", error
            )
            return None
        return cls(maps, applied_post_deskew_angle(params))

    def pixels(self, array: NDArray[np.uint8], background: int) -> NDArray[np.uint8]:
        """Warp an image, giving pixels from outside it the level ``background``."""
        warped = remap_with_maps(array, self.maps, background)
        if not self.angle:
            return warped
        return _apply_post_deskew(warped, self.angle, background)

    def mask(self, mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
        """Warp a mask; pixels from outside it are False."""
        warped = remap_with_maps(
            mask.astype(np.uint8) * _MASK_ON, self.maps, 0, InterpolationMethod.NEAREST
        )
        if self.angle:
            warped = _apply_post_deskew(warped, self.angle, 0)
        return warped == _MASK_ON

    def area(self, area: Area) -> PackedMask:
        """Warp an area. Its outline bends, so the result is a mask."""
        return PackedMask.of(self.mask(draw_area(area)))

    def fill_zones(self, zones: Sequence[_FillArea]) -> tuple[_FillArea, ...]:
        """Warp the areas of fill zones."""
        return tuple(replace(zone, area=self.area(zone.area)) for zone in zones)


def _dewarp_masks(
    page: _PageGeometry,
    params: Params,
    source: DewarperSource,
    steps: OutputSteps,
) -> _PageGeometry:
    """Dewarp what a page still needs once its gray page is dewarped already.

    Args:
        page (_PageGeometry): The page on the input image's grid.
        params (scantailor.filters.output.params.Params): Output parameters.
        source (Any): The page's dewarper, already built.
        steps (OutputSteps): Holds the dewarped gray page, and the ink if that
            can be reused, which then needs no kept area.

    Returns:
        _PageGeometry: The page with its fill zones and kept area dewarped, but
            not its pixels.
    """
    keep = steps.keep if steps.ink is None else None
    zones = page.fill_zones
    if zones:
        assert isinstance(source, CylindricalSurfaceDewarper)
        warp = _Warp.build(source, page.image.shape[:2], params)
        assert warp is not None
        zones = warp.fill_zones(zones)
    return replace(
        page,
        layout=_PageLayout(page_outline=None, page=None, keep=keep),
        fill_zones=zones,
        was_dewarped=True,
    )


def _dewarp_page(
    page: _PageGeometry,
    params: Params,
    render: RenderParams,
    source: DewarperSource,
    dbg: DebugImages | None = None,
) -> _PageGeometry:
    """Dewarp the page with its masks, normalising illumination first.

    Illumination is estimated on the warped page, where the page outline still
    describes the paper, then dewarped with the pixels so that the background
    surface is not distorted.

    Args:
        page (_PageGeometry): The page on the input image's grid.
        params (scantailor.filters.output.params.Params): Output parameters.
        render (RenderParams): Flags derived from ``params``.
        source (Any): A dewarper, or a function that builds one from
            the normalised gray page.
        dbg (DebugImages | None): Receives the illumination estimate and the
            dewarped page.

    Returns:
        _PageGeometry: The dewarped page, or ``page`` with its illumination
            already normalised when no usable dewarper exists.
    """
    oriented = page.image if params.black_on_white else _invert_polarity(page.image)
    gray = bgr_to_gray(oriented)
    normalized: NDArray[np.uint8] | None = None
    if render.normalize_illumination or render.normalize_illumination_color:
        normalized = _normalized_gray(gray, page.layout, dbg)
        gray = normalized

    dewarper = (
        source if isinstance(source, CylindricalSurfaceDewarper) else source(gray)
    )
    warp = None
    if dewarper is not None:
        warp = _Warp.build(dewarper, page.image.shape[:2], params)
    if warp is None:
        return replace(page, layout=replace(page.layout, normalized=normalized))

    layout = page.layout
    layers = page.picture_layers
    dewarped = warp.pixels(page.image, _WHITE if params.black_on_white else 0)
    if dbg is not None:
        dbg.add(dewarped, "dewarped")
    return _PageGeometry(
        image=dewarped,
        layout=_PageLayout(
            page_outline=None,
            page=None if layout.page is None else warp.area(layout.page),
            keep=None if layout.keep is None else warp.area(layout.keep),
            normalized=None if normalized is None else warp.pixels(normalized, _WHITE),
        ),
        picture_layers=None if layers is None else layers.each_mask_through(warp.mask),
        fill_zones=warp.fill_zones(page.fill_zones),
        was_dewarped=True,
    )


def applied_post_deskew_angle(params: Params) -> float:
    """Return the rotation a dewarped page gets after dewarping, in degrees.

    Args:
        params (scantailor.filters.output.params.Params): Output parameters.

    Returns:
        float: The angle; positive turns the page clockwise. Zero unless the
            dewarping mode and options ask for it.
    """
    options = params.dewarping
    if options.post_deskew and options.mode in _POST_DESKEW_MODES:
        return options.post_deskew_angle
    return 0.0


def _apply_post_deskew(
    image: NDArray[np.uint8],
    angle: float,
    border: int,
) -> NDArray[np.uint8]:
    """Rotate a dewarped image about its centre, keeping its size.

    Args:
        image (numpy.ndarray of numpy.uint8): Dewarped image.
        angle (float): Rotation in degrees; positive turns the page clockwise.
        border (int): Gray level of the newly exposed pixels, in every channel.

    Returns:
        numpy.ndarray of numpy.uint8: Rotated image of the same shape.
    """
    h, w = image.shape[:2]
    # cv2 counts positive angles counter-clockwise.
    rotation_matrix = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (w, h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(border,) * image.shape[2] if image.ndim == 3 else border,
    )
    return np.asarray(rotated, dtype=np.uint8)


@dataclass(frozen=True)
class _InkColors:
    """What colour segmentation paints a binarised page's ink from.

    Attributes:
        page: Colour page from ``_segmentation_source``.
        layout: Page and fill areas of that page.
    """

    page: NDArray[np.uint8]
    layout: _PageLayout


def _binarization_gray(
    image: NDArray[np.uint8],
    params: Params,
    render: RenderParams,
    layout: _PageLayout,
    dbg: DebugImages | None = None,
) -> tuple[NDArray[np.uint8], _InkColors | None]:
    """Prepare the gray page that binarisation thresholds.

    Args:
        image (numpy.ndarray of numpy.uint8): Input image, 2-D gray or BGR(A).
        params (scantailor.filters.output.params.Params): Output parameters.
        render (RenderParams): Flags derived from ``params``.
        layout (_PageLayout): Page and fill areas.
        dbg (DebugImages | None): Receives the gray page before Wiener filtering.

    Returns:
        tuple[numpy.ndarray of numpy.uint8, _InkColors | None]: The gray page
            in black-on-white polarity, illumination normalised, Wiener filtered
            and smoothed as ``params`` ask, and what the ink takes its colours
            from, None without colour segmentation.
    """
    if not params.black_on_white:
        image = _invert_polarity(image)
        if layout.cut is not None:
            small_sheet = _invert_polarity(layout.cut.small_sheet)
            layout = replace(layout, cut=replace(layout.cut, small_sheet=small_sheet))
    gray = bgr_to_gray(image)
    if render.normalize_illumination:
        gray = _normalized_gray(gray, layout, dbg)
    if dbg is not None:
        dbg.add(gray, "maybeNormalized")
    gray = _wiener_gray(gray, params.color_common)
    color_page = _segmentation_source(image, gray, params, render)
    gray = _smoothed(gray, params, render, dbg)
    return gray, None if color_page is None else _InkColors(color_page, layout)


def _pixels_around(
    area: SheetArea | None, outlines: Sequence[Polygon]
) -> tuple[int, int]:
    """Count a sheet's pixels around an area, inside all outlines and past them."""
    if area is None or not outlines:
        return (0 if area is None else area.pixels_around), 0
    page = draw_area(PolygonArea(area.sheet, tuple(outlines)))
    within = page[area.rows, area.columns]
    paper = int(np.count_nonzero(page) - np.count_nonzero(within))
    return paper, area.pixels_around - paper


def _binarized_and_cropped(
    gray: NDArray[np.uint8],
    keep: Area | None,
    params: Params,
    dbg: DebugImages | None = None,
    area: SheetArea | None = None,
    around: tuple[int, int] = (0, 0),
) -> NDArray[np.uint8]:
    """Binarise a gray page and fill what lies outside the kept area.

    Args:
        gray (numpy.ndarray of numpy.uint8): Page from ``_binarization_gray``.
        keep (PolygonArea | PackedMask | None): The pixels that are
            kept; None keeps them all.
        params (scantailor.filters.output.params.Params): Output parameters.
        dbg (DebugImages | None): Receives the binary page.
        area (SheetArea | None): Where ``gray`` lies on the sheet; None when it
            is all of it.
        around (tuple[int, int]): As for ``_binarize``.

    Returns:
        numpy.ndarray of numpy.uint8: Binary sheet, 0 is ink and 255 background.
    """
    binary = _binarize(gray, params.binarization, around)
    margin = 0 if params.color_common.filling_color == FillingColor.BLACK else 255
    if keep is not None:
        binary = fill_masked(binary, draw_outside(keep), margin)
    if area is not None:
        binary = area.on_sheet(binary, margin)
    if dbg is not None:
        dbg.add(binary, "binarized_and_cropped")
    return binary


def _binary_result(
    binary: NDArray[np.uint8],
    ink_colors: _InkColors | None,
    params: Params,
    render: RenderParams,
    dbg: DebugImages | None = None,
) -> OutputResult:
    """Give a despeckled binary page its final polarity or colours.

    Args:
        binary (numpy.ndarray of numpy.uint8): Binary page, 0 is ink. Not modified.
        ink_colors (_InkColors | None): What the ink takes its colours from;
            None for plain black and white.
        params (scantailor.filters.output.params.Params): Output parameters.
        render (RenderParams): Flags derived from ``params``.
        dbg (DebugImages | None): Receives the coloured page's steps.

    Returns:
        OutputResult: The page, binary unless ``ink_colors`` colour it.
    """
    if ink_colors is None:
        image = binary if params.black_on_white else 255 - binary
        return OutputResult(image=image, is_binary=True)
    return _colored_binary_output(
        ink_colors.page, binary, params, render, ink_colors.layout, dbg
    )


def _segmentation_source(
    image: NDArray[np.uint8],
    gray: NDArray[np.uint8],
    params: Params,
    render: RenderParams,
) -> NDArray[np.uint8] | None:
    """Colour page whose colours the segmented text takes; None without segmentation.

    Args:
        image (numpy.ndarray of numpy.uint8):
            Page in black-on-white polarity. Not modified.
        gray (numpy.ndarray of numpy.uint8): Its illumination-normalised gray, when
            ``render`` normalises illumination.
        params (scantailor.filters.output.params.Params): Output parameters.
        render (RenderParams): Flags derived from ``params``.

    Returns:
        numpy.ndarray of numpy.uint8 | None:
            The page, normalised and Wiener filtered like
            the binarisation input; None unless colour segmentation is on.
    """
    if not render.color_segmentation:
        return None
    options = params.color_common
    return wiener_color_filter(
        image,
        options.wiener_window_size,
        options.wiener_coef,
        brightness=gray if render.normalize_illumination else None,
    )


def _colored_binary_output(
    color_page: NDArray[np.uint8],
    binary: NDArray[np.uint8],
    params: Params,
    render: RenderParams,
    layout: _PageLayout,
    dbg: DebugImages | None = None,
) -> OutputResult:
    """Colour the ink of a binarised page with the colours of the original.

    Args:
        color_page (numpy.ndarray of numpy.uint8):
            Colour source from ``_segmentation_source``.
        binary (numpy.ndarray of numpy.uint8): Despeckled binary page in black-on-white
            polarity, 0 is ink.
        params (scantailor.filters.output.params.Params): Output parameters.
        render (RenderParams): Flags derived from ``params``.
        layout (_PageLayout): Page and fill areas.
        dbg (DebugImages | None): Receives the coloured text.

    Returns:
        OutputResult: Coloured text on white, inverted for white-on-black output.
    """
    background = dominant_background_color(color_page, layout.draw_page())
    if layout.keep is not None:
        color_page = fill_masked(
            color_page, draw_outside(layout.keep), _per_channel(_WHITE, color_page)
        )
    dpi = params.output_dpi
    text = colorize_ink(
        color_page,
        binary == 0,
        (dpi.horizontal, dpi.vertical),
        params.binarization.color_segmenter,
        params.color_common.posterization if render.posterize else None,
        background,
    )
    if dbg is not None:
        dbg.add(text, "segmented")
    if not params.black_on_white:
        text = _invert_polarity(text)
    return OutputResult(image=text, is_binary=False)


def _generate_grayscale_output(
    image: NDArray[np.uint8],
    params: Params,
    render: RenderParams,
    layout: _PageLayout,
    dbg: DebugImages | None = None,
) -> OutputResult:
    """Generate grayscale or colour output.

    With illumination normalisation on, the background is estimated from the
    gray version of the page and, for colour input, the normalised brightness is
    transferred back onto the original colour differences. The Wiener colour
    filter runs next, then margins and offcut are filled, the result is
    inverted for white-on-black output. Posterizing is left to the caller so that
    fill zones are posterized too.

    Args:
        image (numpy.ndarray of numpy.uint8): Input image, 2-D gray or BGR(A).
        params (scantailor.filters.output.params.Params): Output parameters.
        render (RenderParams): Flags derived from ``params``.
        layout (_PageLayout): Page and fill areas.
        dbg (DebugImages | None): Receives the illumination estimate and the
            normalised page.

    Returns:
        OutputResult: New uint8 array with the shape of the input.
    """
    color_options = params.color_common
    page = image
    if not params.black_on_white:
        image = _invert_polarity(image)
    brightness = None
    if render.normalize_illumination:
        brightness = _normalized_gray(bgr_to_gray(image), layout, dbg)
    if dbg is not None:
        dbg.add(
            image if brightness is None else replace_brightness(image, brightness),
            "maybeNormalized",
        )
    result = image
    if color_options.wiener_coef > 0.0:
        result = wiener_color_filter(
            image,
            color_options.wiener_window_size,
            color_options.wiener_coef,
            brightness=brightness,
        )
    elif brightness is not None:
        result = replace_brightness(image, brightness)
    del image, brightness

    # The margin colour is read before the page is copied, since reading it
    # takes three masks of the page.
    fill = None if layout.keep is None else _margin_color(result, params, layout)
    if result is page:
        result = page.copy()
    if layout.keep is not None and fill is not None:
        paint_masked(result, draw_outside(layout.keep), fill)

    if not params.black_on_white:
        _invert_in_place(result)

    return OutputResult(image=result, is_binary=False)


@dataclass(frozen=True)
class _MixedParts:
    """What a mixed page is composed from.

    Attributes:
        layer: Picture layer from ``build_mixed_layer``.
        binary: The whole page binarised, pictures included, 0 is ink; not
            despeckled.
        text_region: True where the output is binarised.
    """

    layer: NDArray[np.uint8]
    binary: NDArray[np.uint8]
    text_region: NDArray[np.bool_]


def _mixed_parts(
    page: _PageGeometry,
    params: Params,
    render: RenderParams,
    dbg: DebugImages | None = None,
    steps: OutputSteps | None = None,
) -> _MixedParts:
    """Binarise a mixed page and find its pictures.

    Picture regions come from free-form detection (see ``PictureShapeOptions``)
    and from picture zones, whose layers add to, remove from or invert the
    detected picture mask; rectangular detection arrives as auto zones.

    Args:
        page (_PageGeometry): The page with its rasterised picture zones.
        params (scantailor.filters.output.params.Params): Output parameters.
        render (RenderParams): Flags derived from ``params``.
        dbg (DebugImages | None): Receives each step's image.
        steps (OutputSteps | None): As for ``generate_output``.

    Returns:
        _MixedParts: The parts, in black-on-white polarity.
    """
    assert page.picture_layers is not None
    color_options = params.color_common
    image, layout = page.image, page.layout
    if not params.black_on_white:
        image = _invert_polarity(image)

    gray = bgr_to_gray(image)
    if render.normalize_illumination:
        gray = _normalized_gray(gray, layout, dbg)
    if dbg is not None:
        dbg.add(
            replace_brightness(image, gray) if render.normalize_illumination else image,
            "maybeNormalized",
        )

    binary, picture = _binary_and_pictures(gray, params, render, layout, dbg, steps)
    if dbg is not None:
        dbg.add(~picture, "bwMask")
    text_region = apply_picture_layers(~picture, binary == 0, page.picture_layers)
    del picture
    if layout.keep is not None:
        text_region |= draw_outside(layout.keep)
    if dbg is not None:
        dbg.add(text_region, "bwMask with zones")
    layer = build_mixed_layer(
        image, gray if render.normalize_illumination else None, render, color_options
    )
    return _MixedParts(layer, binary, text_region)


def _binary_and_pictures(
    gray: NDArray[np.uint8],
    params: Params,
    render: RenderParams,
    layout: _PageLayout,
    dbg: DebugImages | None,
    steps: OutputSteps | None,
) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
    """Binarise a mixed page's gray and detect its pictures, or take both over.

    Args:
        gray (numpy.ndarray of numpy.uint8): Gray page, illumination normalised
            if ``render`` says so. Not modified.
        params (scantailor.filters.output.params.Params): Output parameters.
        render (RenderParams): Flags derived from ``params``.
        layout (_PageLayout): Page and fill areas.
        dbg (DebugImages | None): Receives each step's image.
        steps (OutputSteps | None): As for ``generate_output``.

    Returns:
        tuple[numpy.ndarray of numpy.uint8, numpy.ndarray of numpy.bool]: The
            page before despeckling, 0 is ink, and True where a picture was
            detected.
    """
    # A kept picture mask stays packed while the page is binarised again, where
    # memory peaks.
    ink, pictures = (None, None) if steps is None else (steps.ink, steps.picture)
    binary = None if ink is None else ink.bilevel()
    if binary is None or pictures is None:
        text_gray = _wiener_gray(gray, params.color_common)
        if binary is None:
            smoothed = _smoothed(text_gray, params, render, dbg)
            binary = _binarize(smoothed, params.binarization)
            del smoothed
            if layout.keep is not None:
                binary = fill_masked(binary, draw_outside(layout.keep), 255)
            if dbg is not None:
                dbg.add(binary, "binarized_and_cropped")
            if render.morphological_smoothing:
                binary = _morphological_smooth(binary, dbg)
        if pictures is None:
            dpi = params.output_dpi
            picture = detect_picture_mask(
                text_gray, (dpi.horizontal, dpi.vertical), params.picture_shape, dbg
            )
            pictures = PackedMask.of(picture)
            del picture
    if steps is not None:
        steps.ink = PackedMask.of(binary) if ink is None else ink
        steps.picture = pictures
    return binary, pictures.unpacked()


def _composed_mixed(
    parts: _MixedParts,
    params: Params,
    render: RenderParams,
    layout: _PageLayout,
    keep_despeckle_source: bool,
    dbg: DebugImages | None,
    steps: OutputSteps | None,
) -> OutputResult:
    """Put the despeckled text of a mixed page over its pictures.

    Args:
        parts (_MixedParts): The page's parts.
        params (scantailor.filters.output.params.Params): Output parameters.
        render (RenderParams): Flags derived from ``params``.
        layout (_PageLayout): Page area, for the background colour.
        keep_despeckle_source (bool): Keep the text before despeckling in the
            result.
        dbg (DebugImages | None): Receives the coloured ink and the page.
        steps (OutputSteps | None): As for ``generate_output``.

    Returns:
        OutputResult: The page in black-on-white polarity, its margins not
            filled yet. The image is a new array.
    """
    text_region = parts.text_region
    if not render.need_binarization:
        return OutputResult(image=parts.layer, picture_mask=~text_region)
    before: PackedMask | None = None
    if keep_despeckle_source:
        before = PackedMask.of(~((parts.binary == 0) & text_region))
    ink = _despeckle(parts.binary, params, dbg, steps) == 0
    image = _compose_text(parts.layer, ink, text_region, params, render, layout, dbg)
    if dbg is not None:
        dbg.add(image, "combined")
    ink &= text_region
    return OutputResult(
        image=image,
        picture_mask=~text_region,
        ink_mask=ink,
        despeckle_source=before,
    )


def _finish_mixed(
    image: NDArray[np.uint8],
    params: Params,
    render: RenderParams,
    layout: _PageLayout,
) -> None:
    """Fill a composed mixed page's margins and give it its polarity, in place.

    Everything outside the kept area is filled with white, or with black when
    the filling colour says so.

    Args:
        image (numpy.ndarray of numpy.uint8): Page from ``_composed_mixed``.
        params (scantailor.filters.output.params.Params): Output parameters.
        render (RenderParams): Flags derived from ``params``.
        layout (_PageLayout): Page and fill areas.
    """
    if layout.keep is not None:
        color = _mixed_margin_color(image, params, render, layout)
        paint_masked(image, draw_outside(layout.keep), color)
    if not params.black_on_white:
        _invert_in_place(image)


def _compose_text(
    layer: NDArray[np.uint8],
    ink: NDArray[np.bool_],
    text_region: NDArray[np.bool_],
    params: Params,
    render: RenderParams,
    layout: _PageLayout,
    dbg: DebugImages | None = None,
) -> NDArray[np.uint8]:
    """Put the page's ink, black or coloured, over the picture layer.

    Args:
        layer (numpy.ndarray of numpy.uint8): Picture layer from ``build_mixed_layer``.
        ink (numpy.ndarray of numpy.bool): Despeckled ink of the whole page, pictures
            included; colour segmentation sees all of it and the text region
            then limits where it is drawn.
        text_region (numpy.ndarray of numpy.bool): True where the output is binarised.
        params (scantailor.filters.output.params.Params): Output parameters.
        render (RenderParams): Flags derived from ``params``.
        layout (_PageLayout): Page area, for the background colour.
        dbg (DebugImages | None): Receives the coloured ink.

    Returns:
        numpy.ndarray of numpy.uint8: The composed page, a new array.
    """
    colored = None
    if render.color_segmentation:
        dpi = params.output_dpi
        colored = colorize_ink(
            layer,
            ink,
            (dpi.horizontal, dpi.vertical),
            params.binarization.color_segmenter,
            params.color_common.posterization if render.posterize else None,
            dominant_background_color(layer, layout.draw_page()),
        )
        if dbg is not None:
            dbg.add(colored, "segmented")
    composed = np.empty(layer.shape, dtype=np.uint8)

    def compose(strip: RowBand) -> None:
        rows = strip.rows
        text = None if colored is None else colored[rows]
        if render.original_background:
            composed[rows] = compose_over_original(layer[rows], ink[rows], text)
        elif text is None:
            composed[rows] = compose_mixed(layer[rows], text_region[rows], ink[rows])
        else:
            composed[rows] = compose_mixed_colored(layer[rows], text_region[rows], text)

    map_row_strips(layer.shape, _COMPOSE_BYTES_PER_PIXEL, compose)
    return composed


def _mixed_margin_color(
    result: NDArray[np.uint8],
    params: Params,
    render: RenderParams,
    layout: _PageLayout,
) -> int | tuple[int, ...]:
    """Margin colour of a mixed page, before any white-on-black inversion."""
    if render.need_binarization and not render.original_background:
        black = params.color_common.filling_color == FillingColor.BLACK
        return _per_channel(0 if black else 255, result)
    return _margin_color(result, params, layout)


def _normalized_gray(
    gray: NDArray[np.uint8], layout: _PageLayout, dbg: DebugImages | None = None
) -> NDArray[np.uint8]:
    """Illumination-normalise a gray page, unless that was already done."""
    if layout.normalized is not None:
        return layout.normalized
    return normalize_illumination_gray(gray, layout.page_outline, dbg, layout.cut)


def _apply_fill_zones(
    result: OutputResult,
    zones: Sequence[_FillArea],
) -> OutputResult:
    """Paint fill zones over an output.

    Text pixels of bilevel output are painted black or white by the zone
    colour's gray level; gray and colour pixels take the colour itself.

    Args:
        result (OutputResult): Output to paint. Not modified.
        zones (Sequence[_FillArea]): Zones on the output's grid.

    Returns:
        OutputResult: A painted copy.
    """
    image = result.image.copy()
    pictures = result.picture_mask
    for zone in zones:
        red, green, blue = zone.properties.color
        level = (11 * red + 16 * green + 5 * blue) // 32
        exact = _match_channels(
            (level, level, level) if image.ndim == 2 else (blue, green, red), image
        )
        snapped = _per_channel(0 if level < _BILEVEL_GRAY_SPLIT else 255, image)
        inside = draw_area(zone.area)
        if pictures is None:
            paint_masked(image, inside, snapped if result.is_binary else exact)
            continue
        on_picture = inside & pictures
        paint_masked(image, on_picture, exact)
        inside ^= on_picture
        paint_masked(image, inside, snapped)
    return replace(result, image=image)


def _match_channels(
    color: tuple[int, ...],
    image: NDArray[np.uint8],
) -> int | tuple[int, ...]:
    """Shape a BGR (or gray triple) colour for ``image``; alpha is opaque."""
    if image.ndim == 2:
        return color[0]
    return color if image.shape[2] == len(color) else (*color, 255)


def _per_channel(level: int, image: NDArray[np.uint8]) -> int | tuple[int, ...]:
    """A gray level as a value for each channel of ``image``; alpha stays opaque."""
    if image.ndim == 2:
        return level
    return (level,) * _COLOR_CHANNELS + (255,) * (image.shape[2] - _COLOR_CHANNELS)


def _wiener_gray(
    gray: NDArray[np.uint8],
    options: ColorCommonOptions,
) -> NDArray[np.uint8]:
    """Wiener filter a gray page; returned as is when the coefficient is 0."""
    if options.wiener_coef <= 0.0:
        return gray
    return wiener_filter(gray, options.wiener_window_size, 255.0 * options.wiener_coef)


def _smoothing_window(dpi: Dpi) -> tuple[int, int]:
    """Return the window side and degree of the smoothing at a resolution."""
    min_dpi = min(dpi.horizontal, dpi.vertical)
    return next(
        ((w, d) for limit, w, d in _SMOOTHING_BANDS if min_dpi <= limit),
        _SMOOTHING_ABOVE_BANDS,
    )


def _smooth_gray(gray: NDArray[np.uint8], dpi: Dpi) -> NDArray[np.uint8]:
    """Savitzky-Golay smooth a gray page with a window suited to its resolution."""
    window, degree = _smoothing_window(dpi)
    return savgol_filter_2d(gray, window, degree, degree)


def _smoothed(
    gray: NDArray[np.uint8],
    params: Params,
    render: RenderParams,
    dbg: DebugImages | None = None,
) -> NDArray[np.uint8]:
    """Smooth a gray page for binarisation if asked, else return it as is."""
    if render.savitzky_golay_smoothing:
        gray = _smooth_gray(gray, params.output_dpi)
        if dbg is not None:
            dbg.add(gray, "smoothed")
    return gray


def _posterize(
    image: NDArray[np.uint8],
    options: ColorCommonOptions,
) -> NDArray[np.uint8]:
    """Posterize with the posterization part of the colour options."""
    posterization = options.posterization
    return posterize(
        image,
        posterization.level,
        normalize=posterization.normalization_enabled,
        force_black_and_white=posterization.force_black_and_white,
    )


def _invert_polarity(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Return a copy with gray levels or colour channels inverted; alpha is kept."""
    inverted = image.copy()
    _invert_in_place(inverted)
    return inverted


def _invert_in_place(image: NDArray[np.uint8]) -> None:
    """Invert the gray levels or colour channels of an image; alpha is kept."""
    levels = image if image.ndim == 2 else image[..., :3]
    np.subtract(np.uint8(255), levels, out=levels)


def _margin_color(
    image: NDArray[np.uint8],
    params: Params,
    layout: _PageLayout,
) -> int | tuple[int, ...]:
    """Pick the margin colour before any white-on-black inversion.

    Args:
        image (numpy.ndarray of numpy.uint8):
            Image whose page decides the background colour.
        params (scantailor.filters.output.params.Params):
            Output parameters; ``black_on_white`` flips white and black.
        layout (_PageLayout): Page area the background colour is sampled from.

    Returns:
        int | tuple[int, ...]: A gray level, or one value per channel for colour images.
    """
    filling = params.color_common.filling_color
    if filling == FillingColor.BACKGROUND:
        return dominant_background_color(image, layout.draw_page())
    wants_white = (filling == FillingColor.WHITE) == params.black_on_white
    return _per_channel(255 if wants_white else 0, image)


# C++ hard-bounds the adjusted Otsu threshold so that a page whose content is
# all masked out does not turn entirely black or white.
_OTSU_BOUNDS = (30, 225)

# Methods that take the Wolf coefficient and bounds of the options.
_WOLF_FAMILY = {
    BinarizationMethod.WOLF: binarize_wolf,
    BinarizationMethod.FOX: binarize_fox,
    BinarizationMethod.WINDOW: binarize_window,
    BinarizationMethod.GRAD: binarize_grad,
}


def _binarize(
    gray: NDArray[np.uint8],
    options: BinarizationOptions,
    around: tuple[int, int] = (0, 0),
) -> NDArray[np.uint8]:
    """Apply binarization to a grayscale image.

    The threshold adjustment shifts the global Otsu threshold (clamped to
    30..225) and is the ``delta`` of the local methods, each of which applies it
    as described in ``scantailor.imageproc.binarize``.

    Args:
        gray (numpy.ndarray of numpy.uint8): 2-D gray image. Not modified.
        options (BinarizationOptions): Binarization options.
        around (tuple[int, int]): Pixels of paper and of plain white around
            ``gray``, for the methods that take one level from a histogram.

    Returns:
        numpy.ndarray of numpy.uint8:
            New binary image, 0 for ink and 255 for background.
    """
    adjustment = options.threshold_adjustment
    if options.method == BinarizationMethod.OTSU:
        return binarize_otsu(gray, adjustment, _OTSU_BOUNDS, around)
    if options.method == BinarizationMethod.SAUVOLA:
        return binarize_sauvola(
            gray,
            window_size=options.window_size,
            k=options.sauvola_coef,
            delta=adjustment,
        )
    wolf_family = _WOLF_FAMILY.get(options.method)
    if wolf_family is not None:
        return wolf_family(
            gray,
            window_size=options.window_size,
            k=options.wolf_coef,
            delta=adjustment,
            lower_bound=options.wolf_lower_bound,
            upper_bound=options.wolf_upper_bound,
        )
    if options.method == BinarizationMethod.BRADLEY:
        return binarize_bradley(
            gray,
            window_size=options.window_size,
            k=options.bradley_coef,
            delta=adjustment,
        )
    kep = 0.0 if options.method == BinarizationMethod.BLURDIV else options.edge_div_kep
    kbd = 0.0 if options.method == BinarizationMethod.EDGEPLUS else options.edge_div_kbd
    return binarize_edge_div(
        gray,
        window_size=options.window_size,
        kep=kep,
        kbd=kbd,
        delta=adjustment,
        around=around,
    )


def _despeckle(
    binary: NDArray[np.uint8],
    params: Params,
    dbg: DebugImages | None = None,
    steps: OutputSteps | None = None,
) -> NDArray[np.uint8]:
    """Remove small noise components that are not near text.

    Args:
        binary (numpy.ndarray of numpy.uint8): Binary image, 0 is ink. Not modified.
        params (scantailor.filters.output.params.Params): Hold the strength, 0
            for off, and the resolution, whose smaller axis sets the thresholds.
        dbg (DebugImages | None): Receives the despeckler's steps and its result.
        steps (OutputSteps | None): As for ``generate_output``.

    Returns:
        numpy.ndarray of numpy.uint8: Despeckled binary image.
    """
    strength, dpi = params.despeckle_strength, params.output_dpi
    if strength <= 0.0:
        return binary
    if steps is not None and steps.despeckled is not None:
        return steps.despeckled.bilevel()
    despeckled = despeckle_image(
        binary, min(dpi.horizontal, dpi.vertical), strength, dbg
    )
    if dbg is not None:
        dbg.add(despeckled, "despeckled")
    if steps is not None:
        steps.despeckled = PackedMask.of(despeckled)
    return despeckled


def _morphological_smooth(
    binary: NDArray[np.uint8], dbg: DebugImages | None = None
) -> NDArray[np.uint8]:
    """Smooth the edges of the ink as upstream ``morphologicalSmoothInPlace`` does.

    Only edge pixels change, so a stroke keeps its width. A 3 x 3 opening and
    closing would instead erase every stroke under three pixels wide, which at
    300 DPI is the thin part of most letters.

    Args:
        binary (NDArray[np.uint8]): Binary image, 0 is ink. Not modified.
        dbg (DebugImages | None): Receives the smoothed image.

    Returns:
        NDArray[np.uint8]: New binary image, 0 for ink and 255 for background.
    """
    ink = hit_miss_replace(
        PackedMask.of(binary == 0),
        [
            turned
            for pattern in _EDGE_SMOOTHING_PATTERNS
            for turned in all_directions(pattern)
        ],
    )
    smoothed = PackedMask(~ink.bits, ink.width).bilevel()
    if dbg is not None:
        dbg.add(smoothed, "edges_smoothed")
    return smoothed
