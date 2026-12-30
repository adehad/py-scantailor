"""A page's transformation, composed from the numbers its stages stored.

:class:`PageGeometry` holds the numbers and composes them in one fixed order,
whatever order they were stored in. The pipeline adds to it as the stages run,
and :func:`build_transformation` fills it from stored parameters, without
detection and without touching pixels, so it is cheap enough for the GUI thread.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from scantailor.core.models import Dpi, PageId, SubPage
from scantailor.core.stage_sequence import (
    DEFAULT_ORDER,
    FilterStage,
    StageSequence,
    stages_above,
    stages_through,
)
from scantailor.core.transformation import ImageTransformation, Rect
from scantailor.filters.fix_orientation.image_trim import merge_with_trim
from scantailor.filters.page_layout.page_rect import (
    adapt_content_rect,
    calc_page_polygon,
)
from scantailor.filters.page_layout.params import Params as PageLayoutParams
from scantailor.filters.page_split.page_layout import PageLayout
from scantailor.filters.page_split.page_layout_adapter import (
    correct_page_layout_type,
)
from scantailor.filters.select_content.params import Params as SelectContentParams

_MIN_CROP_EDGE_PX = 1.0
"""Smallest crop edge, in pixels, that is still worth applying."""

_MIN_DPI = 2


@dataclass(frozen=True)
class PageFrame:
    """What Page Layout makes the final page from."""

    content_rect: Rect
    """Content rectangle in the view Margins works in.

    It is empty when the page has no content.
    """
    layout: PageLayoutParams
    """The page's margins and alignment."""
    aggregate_hard_size_mm: tuple[float, float]
    """Largest hard size among aligned pages, as width and height."""


@dataclass(frozen=True, eq=False)
class PageGeometry:
    """The numbers that place a page, each as its stage stored it."""

    oriented_size: tuple[int, int]
    """Width and height in pixels of the source image after Fix Orientation."""
    dpi: Dpi
    """Resolution of those pixels, from :func:`transformation_dpi`."""
    trim_area: NDArray[np.float64] | None = None
    """Polygon Fix Orientation's manual trim keeps, in oriented source pixels.

    None without a trim.
    """
    page_area: NDArray[np.float64] | None = None
    """Polygon Page Split keeps, in oriented source pixels.

    It is not yet narrowed by :attr:`trim_area`. None keeps the whole image.
    """
    rotation_deg: float = 0.0
    """Deskew's rotation."""
    oblique_deg: float = 0.0
    """Deskew's shear."""
    frame: PageFrame | None = None
    """What the final page is made from; None leaves the page uncropped."""
    output_dpi: Dpi | None = None
    """Resolution the page is resampled to; None keeps the view's."""

    @property
    def kept_area(self) -> NDArray[np.float64] | None:
        """The part of the oriented image the page is cropped to, or None for all."""
        if self.page_area is None:
            return self.trim_area
        return merge_with_trim(self.page_area, self.trim_area)

    def keeps_same_area_as(self, other: PageGeometry) -> bool:
        """Tell whether both crop the oriented image to the same polygon.

        Args:
            other (PageGeometry): Numbers of the same image.
        """
        mine, theirs = self.kept_area, other.kept_area
        if mine is None or theirs is None:
            return mine is theirs
        return np.array_equal(mine, theirs)

    def compose(self) -> ImageTransformation:
        """Build the transformation: crop, rotation, shear, frame, then scale.

        Returns:
            ImageTransformation: Maps oriented source pixels to the page's.
        """
        xform = ImageTransformation.from_size(*self.oriented_size, self.dpi)
        # Each setter resets the steps after it, so they must run in this order.
        kept_area = self.kept_area
        if kept_area is not None:
            xform.set_pre_crop_area(xform.orig_polygon_to_pre_crop_space(kept_area))
        xform.set_post_rotation(self.rotation_deg)
        if self.oblique_deg:
            xform.set_post_oblique(self.oblique_deg)
        if self.frame is not None:
            xform.set_post_crop_area(
                calc_page_polygon(
                    xform,
                    adapt_content_rect(xform, self.frame.content_rect),
                    self.frame.layout,
                    self.frame.aggregate_hard_size_mm,
                )
            )
        if self.output_dpi is not None:
            xform.post_scale_to_dpi(self.output_dpi)
        return xform


def transformation_dpi(dpi: Dpi | float, rotation_degrees: int = 0) -> Dpi:
    """Return the integer resolution a transformation of the source is built with.

    Args:
        dpi (Dpi | float): Resolution of the image as decoded; a number means
            the same on both axes.
        rotation_degrees (int): Orthogonal rotation Fix Orientation applied to
            the pixels; 90 and 270 swap the axes.

    Returns:
        Dpi: Resolution of the rotated pixels, each axis at least 2.
    """
    if not isinstance(dpi, Dpi):
        dpi = Dpi.uniform(round(dpi))
    horizontal = max(_MIN_DPI, dpi.horizontal)
    vertical = max(_MIN_DPI, dpi.vertical)
    if rotation_degrees % 180:
        horizontal, vertical = vertical, horizontal
    return Dpi(horizontal=horizontal, vertical=vertical)


def view_dpi(dpi: Dpi | float) -> float:
    """Return the resolution of the views the stages after Fix Orientation show.

    A transformation resamples to square pixels at the smaller of the two
    resolutions before any other step, as upstream's ImageTransformation does,
    so the boxes, margins and sizes those stages store are in such pixels.

    Args:
        dpi (Dpi | float): Resolution of the image as decoded.

    Returns:
        float: Dots per inch on both axes of the view.
    """
    resolution = transformation_dpi(dpi)
    return float(min(resolution.horizontal, resolution.vertical))


def build_transformation(
    sequence: StageSequence,
    page_id: PageId,
    oriented_size: tuple[int, int],
    dpi: Dpi | float,
    through: FilterStage,
    order: Sequence[FilterStage] = DEFAULT_ORDER,
) -> ImageTransformation:
    """Build the transformation defined by the stages up to ``through``.

    Args:
        sequence (StageSequence): Stages holding the page's parameters; only read.
        page_id (PageId): The page.
        oriented_size (tuple[int, int]): Width and height in pixels of the source
            image after Fix Orientation.
        dpi (Dpi | float): Resolution of the image as decoded, before Fix
            Orientation; a number means the same on both axes.
        through (FilterStage): Last stage whose geometry is included.
            ``FIX_ORIENTATION`` gives the identity, or the crop to the manual
            trim when the image has one, ``PAGE_SPLIT`` adds the crop to the
            page, ``DESKEW`` adds the rotation and ``PAGE_LAYOUT`` adds the
            crop to the final page.
        order (Sequence[FilterStage]): The stages of the project as they run. The
            numbers of a stage that is not among them are left out.

    Returns:
        ImageTransformation: Maps oriented source pixels to the coordinates the
        stages after ``through`` work in.
    """
    placed_by = stages_through(order, through)
    return _placed(sequence, page_id, oriented_size, dpi, placed_by).compose()


def view_above(
    sequence: StageSequence,
    page_id: PageId,
    oriented_size: tuple[int, int],
    dpi: Dpi | float,
    stage: FilterStage,
    order: Sequence[FilterStage],
) -> ImageTransformation:
    """Build the transformation to the view a stage works in.

    Args:
        sequence (StageSequence): As for :func:`build_transformation`.
        page_id (PageId): The page.
        oriented_size (tuple[int, int]): As for :func:`build_transformation`.
        dpi (Dpi | float): As for :func:`build_transformation`.
        stage (FilterStage): The stage. The numbers of the stages that run before
            it are included.
        order (Sequence[FilterStage]): As for :func:`build_transformation`.
    """
    placed_by = stages_above(order, stage)
    return _placed(sequence, page_id, oriented_size, dpi, placed_by).compose()


def _placed(
    sequence: StageSequence,
    page_id: PageId,
    oriented_size: tuple[int, int],
    dpi: Dpi | float,
    placed_by: Sequence[FilterStage],
) -> PageGeometry:
    """Collect the numbers that the stages of ``placed_by`` stored for a page."""
    orientation = sequence.fix_orientation_filter
    geometry = PageGeometry(
        oriented_size,
        transformation_dpi(dpi, orientation.get_rotation(page_id.image_id).degrees),
        trim_area=orientation.trim_crop_area(page_id.image_id, oriented_size),
    )
    if FilterStage.PAGE_SPLIT in placed_by:
        layout = sequence.page_split_filter.get_params(page_id).page_layout
        if layout is not None:
            area = page_crop_area(layout, page_id.sub_page, oriented_size)
            geometry = replace(geometry, page_area=area)
    if FilterStage.DESKEW in placed_by:
        deskew = sequence.deskew_filter.get_params(page_id)
        geometry = replace(
            geometry,
            rotation_deg=deskew.deskew_angle_deg,
            oblique_deg=deskew.oblique_angle_deg,
        )
    if FilterStage.PAGE_LAYOUT in placed_by:
        layout_filter = sequence.page_layout_filter
        aggregate = layout_filter.get_aggregate_hard_size()
        frame = PageFrame(
            content_rect_of(sequence, page_id, oriented_size, dpi, placed_by),
            layout_filter.get_params(page_id),
            (aggregate.width_mm, aggregate.height_mm),
        )
        geometry = replace(geometry, frame=frame)
    return geometry


def page_crop_area(
    layout: PageLayout,
    sub_page: SubPage,
    size: tuple[int, int],
) -> NDArray[np.float64] | None:
    """Return the region Page Split keeps of the oriented image for one page.

    Args:
        layout (PageLayout): The page's split layout; its type is corrected to
            the cutters it has.
        sub_page (SubPage): Which page of the layout.
        size (tuple[int, int]): Width and height in pixels of the oriented image.

    Returns:
        NDArray[np.float64] | None: Polygon in oriented source pixels, clipped to
        the image; None when the layout has no such page or the
        clipped region is degenerate, in which case the whole image is kept.
    """
    layout = correct_page_layout_type(layout)
    outline = layout.get_page_outline(sub_page)
    if outline is None or len(outline) == 0:
        return None

    width, height = size
    clipped = np.column_stack(
        [np.clip(outline[:, 0], 0, width), np.clip(outline[:, 1], 0, height)]
    ).astype(np.float64)
    extent = clipped.max(axis=0) - clipped.min(axis=0)
    if np.any(extent < _MIN_CROP_EDGE_PX):
        return None
    return clipped


def content_rect_of(
    sequence: StageSequence,
    page_id: PageId,
    oriented_size: tuple[int, int],
    dpi: Dpi | float,
    order: Sequence[FilterStage],
) -> Rect:
    """Return the content of a page in the view Margins works in.

    Args:
        sequence (StageSequence): As for :func:`build_transformation`.
        page_id (PageId): The page.
        oriented_size (tuple[int, int]): As for :func:`build_transformation`.
        dpi (Dpi | float): As for :func:`build_transformation`.
        order (Sequence[FilterStage]): As for :func:`build_transformation`.

    Returns:
        Rect: The content box, moved from the view it is stored in when Deskew
        runs in between; empty when no content was found or selected. The whole
        view when Select Content is left out.
    """
    above = stages_above(order, FilterStage.PAGE_LAYOUT)
    xform = _placed(sequence, page_id, oriented_size, dpi, above).compose()
    if FilterStage.SELECT_CONTENT not in above:
        return xform.resulting_rect
    found_in = view_above(
        sequence, page_id, oriented_size, dpi, FilterStage.SELECT_CONTENT, above
    )
    return boxes_seen_in(
        sequence.select_content_filter.get_params(page_id),
        found_in.transform,
        xform,
    )[1]


def boxes_seen_in(
    selection: SelectContentParams,
    found_in: NDArray[np.float64],
    xform: ImageTransformation,
) -> tuple[Rect, Rect]:
    """Return the boxes of Select Content in another view.

    When that view is not the one the boxes were found in, a box the user drew is
    the smallest upright one around the drawing, and a found box the smallest
    around where it went.

    Args:
        selection (SelectContentParams): The page's Select Content parameters.
        found_in (NDArray[np.float64]): The 3x3 matrix from the scan's pixels to the
            view Select Content works in.
        xform (ImageTransformation): The transformation to the other view.

    Returns:
        tuple[Rect, Rect]: The page box, which is the whole view when none is
        stored, and the content box.
    """
    view, now = xform.resulting_rect, xform.transform
    if np.array_equal(now, found_in):
        # The boxes are read as stored, also when a run that detected nothing
        # left the view they are stored with stale.
        return selection_rects(selection, view)
    moved = selection.in_view(now.tolist())
    return selection_rects(moved.ensure_content_within_page(), view)


def selection_rects(
    selection: SelectContentParams, view_rect: Rect
) -> tuple[Rect, Rect]:
    """Return the page and content rectangles Select Content stored.

    Args:
        selection (SelectContentParams): The page's Select Content parameters.
        view_rect (Rect): Rectangle of the transformed view; stands in for the
            page rectangle while no valid page box is stored.

    Returns:
        tuple[Rect, Rect]: The page rectangle and the content rectangle, in the
        coordinates of the Select Content stage.
    """
    page_box, content_box = selection.page_box, selection.content_box
    page_rect = (
        Rect(x=page_box.x, y=page_box.y, width=page_box.width, height=page_box.height)
        if page_box.is_valid()
        else view_rect
    )
    content_rect = Rect(
        x=content_box.x,
        y=content_box.y,
        width=content_box.width,
        height=content_box.height,
    )
    return page_rect, content_rect
