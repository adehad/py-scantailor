"""Each stage's result drawn over its thumbnails.

Page Split tints the pages of the layout and draws its cutters, Deskew lays a
grid over the page, Select Content outlines the page and content boxes, and
Margins tints the margins around the content.

The overlay is painted into the thumbnail on the worker thread that rendered it,
so it is cached with the picture under the same parameter digest. The colours
are the light scheme's view colours whatever the scheme shown: a cached
thumbnail outlives a scheme change, and the overlay sits on the page's own
paper either way.
"""

from collections.abc import Callable, Sequence

from PySide6.QtCore import QLineF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QTransform

from scantailor.app.ui.image_views.base import matrix_to_qtransform
from scantailor.app.ui.image_views.page_split import layout_cutters, region_polygons
from scantailor.app.ui.theme.tokens import LIGHT, qcolor
from scantailor.app.ui.thumbnails.cache import record_overlay_side
from scantailor.core.models import Dpi, PageId, SubPage
from scantailor.core.page_geometry import (
    build_transformation,
    content_rect_of,
    view_above,
)
from scantailor.core.stage_sequence import (
    DEFAULT_ORDER,
    FilterStage,
    StageSequence,
)
from scantailor.core.transformation import ImageTransformation, Rect

__all__ = ["paint_stage_overlay", "view_stage"]

_GRID_CELLS = 20
"""Cells of the deskew grid along the thumbnail's longer side."""

_FILL_ALPHA = 60
"""Fill opacity of boxes and margins.

The views' own fills are too faint at thumbnail size.
"""

_LINE_WIDTH = 1.2
"""Width of a line in logical pixels, as seen on screen."""

_GRID_WIDTH = 0.8
"""Width of a grid line in logical pixels."""

_OUTLINE_INSET = 0.4
"""Inset of an outline in logical pixels."""

_GRID_ALPHA = 70


def view_stage(stage: FilterStage) -> FilterStage:
    """Return the stage whose geometry a thumbnail of ``stage`` is rendered with.

    Page Split shows the whole image, as its view does, so that both pages and the
    cutters are visible.

    Args:
        stage (FilterStage): The stage the thumbnail is shown at.

    Returns:
        FilterStage: :attr:`~scantailor.core.stage_sequence.FilterStage.FIX_ORIENTATION`
            for Page Split, ``stage`` otherwise.
    """
    return FilterStage.FIX_ORIENTATION if stage == FilterStage.PAGE_SPLIT else stage


def paint_stage_overlay(
    thumbnail: QImage,
    stage: FilterStage,
    page_id: PageId,
    sequence: StageSequence,
    source: tuple[tuple[int, int], Dpi],
    removed_halves: tuple[bool, bool] = (False, False),
    drawn_size: QSize | None = None,
    order: Sequence[FilterStage] = DEFAULT_ORDER,
) -> QImage:
    """Return a copy of a thumbnail with the stage's result drawn over it.

    Safe to call from worker threads. The stage's parameters are only read.

    Args:
        thumbnail (QImage): The page rendered at the stage, through the geometry
            :func:`view_stage` names; not modified.
        stage (FilterStage): The stage shown.
        page_id (PageId): The page.
        sequence (StageSequence): Stages holding the page's parameters.
        source (tuple[tuple[int, int], Dpi]): Width and height of the source
            after Fix Orientation, and the resolution it was decoded with, as
            the render used them.
        removed_halves (tuple[bool, bool]): Whether the left and the right half
            of the page's image were removed from the project.
        drawn_size (QSize | None): Box the thumbnail is fitted into on screen, in
            logical pixels, so that lines look equally wide however many pixels
            the thumbnail has; None when it is drawn pixel for pixel.
        order (Sequence[FilterStage]): The stages of the project as they run.

    Returns:
        QImage: The overlaid copy in an RGB format, which records the size its
        lines were drawn for, or ``thumbnail`` itself for a stage without an
        overlay or a page without a result there.
    """
    oriented_size, dpi = source
    painters: dict[FilterStage, Callable[[QPainter, _Frame], bool]] = {
        FilterStage.PAGE_SPLIT: lambda painter, frame: _paint_split(
            painter, frame, sequence, page_id, removed_halves
        ),
        FilterStage.DESKEW: _paint_grid,
        FilterStage.SELECT_CONTENT: lambda painter, frame: _paint_boxes(
            painter, frame, sequence, page_id
        ),
        FilterStage.PAGE_LAYOUT: lambda painter, frame: _paint_margins(
            painter,
            frame,
            sequence,
            page_id,
            content_rect_of(sequence, page_id, oriented_size, dpi, order),
            view_above(sequence, page_id, oriented_size, dpi, stage, order),
        ),
    }
    paint = painters.get(stage)
    if paint is None or thumbnail.isNull():
        return thumbnail
    xform = build_transformation(
        sequence, page_id, oriented_size, dpi, view_stage(stage), order
    )
    image = thumbnail.convertToFormat(QImage.Format.Format_RGB32)
    pixels_per_logical = (
        1.0
        if drawn_size is None
        else max(
            image.width() / drawn_size.width(), image.height() / drawn_size.height()
        )
    )
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        drawn = paint(
            painter,
            _Frame(xform, image.width(), image.height(), pixels_per_logical),
        )
    finally:
        painter.end()
    if not drawn:
        return thumbnail
    record_overlay_side(image, max(image.size().toTuple()) / pixels_per_logical)
    return image


class _Frame:
    """Maps the stage's virtual coordinates onto the thumbnail's pixels."""

    def __init__(
        self,
        xform: ImageTransformation,
        width: int,
        height: int,
        pixels_per_logical: float,
    ) -> None:
        rect = xform.resulting_rect
        self.pixels_per_logical = pixels_per_logical
        self.width = width
        self.height = height
        self.bounds = QRectF(0, 0, width, height)
        self.from_virtual = QTransform.fromTranslate(
            -rect.x, -rect.y
        ) * QTransform.fromScale(
            width / max(rect.width, 1e-9), height / max(rect.height, 1e-9)
        )
        self.from_source = matrix_to_qtransform(xform.transform) * self.from_virtual


def _color(name: str, alpha: int | None = None) -> QColor:
    color = qcolor(getattr(LIGHT.view, name))
    if alpha is not None:
        color.setAlpha(alpha)
    return color


def _pen(name: str, frame: _Frame, style: Qt.PenStyle = Qt.PenStyle.SolidLine) -> QPen:
    pen = QPen(_color(name), _LINE_WIDTH * frame.pixels_per_logical)
    pen.setStyle(style)
    return pen


def _paint_split(
    painter: QPainter,
    frame: _Frame,
    sequence: StageSequence,
    page_id: PageId,
    removed_halves: tuple[bool, bool],
) -> bool:
    layout = sequence.page_split_filter.get_params(page_id).page_layout
    if layout is None:
        return False
    cutters = layout_cutters(layout)
    removed = {
        SubPage.LEFT_PAGE: removed_halves[0],
        SubPage.RIGHT_PAGE: removed_halves[1],
    }
    painter.setPen(Qt.PenStyle.NoPen)
    for polygon, role in region_polygons(layout, cutters, removed):
        painter.setBrush(_color(role))
        painter.drawPolygon(frame.from_source.map(polygon))
    painter.setPen(_pen("split_line", frame))
    for cutter in cutters:
        painter.drawLine(frame.from_source.map(cutter))
    return True


def _paint_grid(painter: QPainter, frame: _Frame) -> bool:
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    # Without antialiasing a fractional width would make the lines uneven.
    width = max(1, round(_GRID_WIDTH * frame.pixels_per_logical))
    painter.setPen(QPen(_color("deskew_grid", _GRID_ALPHA), width))
    step = max(frame.width, frame.height) / _GRID_CELLS
    center = frame.bounds.center()

    def offsets(origin: float, extent: float) -> list[float]:
        before = int(origin // step)
        after = int((extent - origin) // step)
        return [origin + index * step for index in range(-before, after + 1)]

    for y in offsets(center.y(), frame.height):
        painter.drawLine(QLineF(0, y, frame.width, y))
    for x in offsets(center.x(), frame.width):
        painter.drawLine(QLineF(x, 0, x, frame.height))
    return True


def _paint_boxes(
    painter: QPainter, frame: _Frame, sequence: StageSequence, page_id: PageId
) -> bool:
    params = sequence.select_content_filter.get_params(page_id)
    page_box = params.page_box
    content_box = params.content_box
    page_rect = (
        frame.from_virtual.mapRect(
            QRectF(page_box.x, page_box.y, page_box.width, page_box.height)
        )
        if page_box.is_valid()
        else frame.bounds
    )
    drawn = False
    if not params.is_page_disabled() and page_box.is_valid():
        painter.setPen(_pen("page_border", frame))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(page_rect)
        drawn = True
    if content_box.is_valid():
        content = frame.from_virtual.mapRect(
            QRectF(content_box.x, content_box.y, content_box.width, content_box.height)
        )
        painter.setPen(_pen("content_border", frame))
        painter.setBrush(_color("content_fill", _FILL_ALPHA))
        painter.drawRect(content.intersected(page_rect))
        drawn = True
    return drawn


def _paint_margins(
    painter: QPainter,
    frame: _Frame,
    sequence: StageSequence,
    page_id: PageId,
    content: Rect,
    content_view: ImageTransformation,
) -> bool:
    aligned = sequence.page_layout_filter.get_params(
        page_id
    ).alignment.aligned_with_others()
    # Pages matched to the others' size get the outer rectangle's colour, the
    # ones left at their own size the content's, as in the Margins view.
    role = "margin_outer" if aligned else "margin_inner"
    inset = _OUTLINE_INSET * frame.pixels_per_logical
    outline = QRectF(frame.bounds).adjusted(inset, inset, -inset, -inset)
    fill = _color(f"{role}_fill", _FILL_ALPHA)
    if content.is_empty():
        painter.fillRect(frame.bounds, fill)
    else:
        # The crop to the final page moves the origin away from the content's view.
        to_source = matrix_to_qtransform(content_view.transform).inverted()[0]
        inner = (to_source * frame.from_source).mapRect(
            QRectF(content.x, content.y, content.width, content.height)
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        for band in _bands_around(frame.bounds, inner):
            painter.drawRect(band)
        painter.setPen(_pen(f"{role}_border", frame))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(inner)
    painter.setPen(
        _pen(
            f"{role}_border",
            frame,
            Qt.PenStyle.DashLine if aligned else Qt.PenStyle.SolidLine,
        )
    )
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRect(outline)
    return True


def _bands_around(outer: QRectF, inner: QRectF) -> list[QRectF]:
    """Return the rectangles that cover ``outer`` except ``inner``."""
    inner = inner.intersected(outer)
    if inner.isEmpty():
        return [outer]
    return [
        QRectF(outer.left(), outer.top(), outer.width(), inner.top() - outer.top()),
        QRectF(
            outer.left(), inner.bottom(), outer.width(), outer.bottom() - inner.bottom()
        ),
        QRectF(outer.left(), inner.top(), inner.left() - outer.left(), inner.height()),
        QRectF(
            inner.right(), inner.top(), outer.right() - inner.right(), inner.height()
        ),
    ]
