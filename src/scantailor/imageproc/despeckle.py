"""Despeckling of bilevel images that keeps small marks lying close to text.

A connected component is kept when it is big, or when it is near enough to a
kept component that is not much smaller than itself. Dots over letters, full
stops and diacritics therefore survive, while isolated specks are removed.

Distances use the metric ``dx^2 + (2 * dy)^2`` when assigning pixels to their
nearest component, so horizontal proximity counts for more than vertical.

A second Voronoi pass looks again at components whose only close neighbours are
too small to anchor them. The ink of components that are already kept counts as
its own source there, so a speck beside a kept component can attach to it even
when a nearer small neighbour claimed the territory in between. The original C++
code measures those pixels against a sentinel coordinate far outside the image,
which makes its second pass unable to attach anything to a kept component. The
extra pass is deliberate: it keeps the dots of Arabic letters, the dots of i and
j and full stops, which the stricter C++ result removes.

Pixels are assigned only in windows around the small marks. Each mark first gets
a small square window of its own, and these are packed side by side into one
image, so that a page pays for the pixels around its marks and not for the text
between them. That settles a dot beside its letter and a speck with nothing in
reach. The marks still open get windows on the page, narrow and then wide. A
window counts a border only where no ink outside it could change the border, so
every distance found is one the whole page would give. What a window can miss is
a border farther from its two components than :data:`_WIDE_REACH` allows, which takes
other marks lying in line between them.
"""

from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.core.debug_images import DebugImages
from scantailor.imageproc.ink_components import InkComponents, ink_components
from scantailor.imageproc.row_bands import RowBand, map_row_bands, map_row_strips

_VERTICAL_SCALE = 2
"""Factor that vertical offsets count with.

Marks beside a word are preferred that way over marks above or below it.
"""

_WIDE_REACH = 8.0
"""How far a window extends beyond a mark, as a multiple of its longest attach distance.

That is the longest distance over which the mark may attach or be attached to, in the
metric with doubled vertical distances.

A window sees the borders whose sources are within half its reach. Doubling makes a
vertical attach distance count twice, and when the mark looks at fixed ink all of it
lies on the mark's side of the border, so a reach of 4 is the least that finds every
direct neighbour. 8 leaves as much again for borders pushed outwards by a mark in
between.
"""

_NEAR_REACH = 0.5
"""Reach of the near windows, in the unit of :data:`_WIDE_REACH`.

It is wide enough to settle a dot or full stop beside its letter.
"""

_MAX_NEAR_SHARE = 0.4
"""Share of the page above which near windows are skipped.

On scans they save instructions up to at least 0.3 of the page. Pages packed with specks
can lose from 0.16 on, because most of their marks need the wide look as well.
"""

_PACKED_SIDE = 36
"""Side of the square window that a mark gets before any window on the page.

It is in pixels at 300 dpi. The 3 mm hold a dot or an accent and the edge of its letter.
"""

_MARKS_TRIED = 64
"""Marks whose windows are looked at before those of the others.

What they leave open tells what the others would. With 64, a page that would leave one
mark in twenty open shows none of them once in 27 times. Their windows are wasted on a
page that then takes windows on the page instead.
"""

_PACKED_PIXEL_COST = 1.25
"""What a pixel of a packed window costs, in pixels of a window on the page.

It is 460 to 620 instructions against 395, since the windows are cut out and set down.
"""

_PACKED_PIXELS = 1 << 18
"""Pixels of one image of packed windows.

It keeps the image's temporaries near 8 MB however many marks a page has. A larger
window gets an image of its own.
"""

_TILE = 32
"""Side of the square tiles that windows on the page are made of, in pixels."""

_CHAMFER_RATIO = 0.96
"""Share of another source's distance that ink must stay under to surely win a pixel.

OpenCV approximates labelled distances with steps of 1, 1.4 and 2.1969, which give 0.982
to 1.020 times the Euclidean distance. Ink whose Euclidean distance times this ratio
exceeds that of another source therefore never wins.
"""

_BAND_BYTES_PER_PIXEL = 24
"""Bytes of temporaries per pixel of a band.

They are the twice-stretched uint8 image and its int32 labels, the int32 cells and
nodes, and the boolean masks.
"""

_SMALL_WINDOW_BYTES = 64 << 20
"""Most bytes of a window's temporaries that would fit one band of
:mod:`~scantailor.imageproc.row_bands`' own target.

For A4 at the resolution Select Content works at, that band is more than a batch prices
the page at, so a window up to this is cut to :data:`_SMALL_WINDOW_BAND_BYTES`. Larger
windows are cut in any case, and bands that short would read a tenth more rows of them.
"""

_SMALL_WINDOW_BAND_BYTES = 16 << 20
"""Target working memory of one band of a window up to :data:`_SMALL_WINDOW_BYTES`."""

_BAND_HALOS = 4
"""Least height of a band in halos.

The halo grows with the resolution, and a band's temporaries with its height. Fewer
halos repeat more of the work on the rows two bands share and hold less at once.
"""

_ERASING_BYTES_PER_PIXEL = 18
"""Bytes of temporaries per pixel while removed ink is whitened, were all of it ink."""

_BORDER_STRIP_PIXELS = 1 << 16
"""Pixels of a band whose borders are worked out at a time."""

_LOOKUP_CHUNK = 1 << 16
"""Labels of a band whose source pixels are looked up at a time."""

type _Pairs = tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]
"""Lower node id, higher node id and squared distance, one entry per pair."""

type _Window = tuple[slice, slice]

_REFERENCE_DPI = 300.0
_DEFAULT_DPI = 300


class _Thresholds:
    """Size and distance limits for one despeckle level at one resolution."""

    def __init__(self, level: float, dpi: int) -> None:
        dpi_factor = dpi / _REFERENCE_DPI
        self.min_relative_parent_weight = (0.05 * level + 0.075) * dpi_factor
        """A component may attach to a target whose pixel count is at least this
        multiple of its own.
        """
        self.pixels_to_sq_dist = int((0.25 * level**2 - 4.25 * level + 14) ** 2)
        """Pixel count multiplied by this integer gives the largest squared distance
        over which a component may attach.
        """
        self.big_object_size = int(np.floor((5 * level + 2) * dpi_factor + 0.5))
        """A component with width or height at least this many pixels is always kept."""

    def attach_distance(self, pixels: NDArray[np.float64]) -> NDArray[np.float64]:
        """Longest distance over which components of these pixel counts attach."""
        return np.sqrt(pixels * self.pixels_to_sq_dist)


def despeckle(
    binary: NDArray[np.uint8],
    dpi: int,
    level: float,
    dbg: DebugImages | None = None,
) -> NDArray[np.uint8]:
    """Remove small black components that are not near substantial ones.

    ``level`` is continuous: 1.0, 2.0 and 3.0 are the cautious, normal and
    aggressive presets. Thresholds scale linearly with ``dpi / 300``.

    Args:
        binary (NDArray[np.uint8]): 2-D bilevel image, 0 is ink and any other
            value is background. Not modified.
        dpi (int): Resolution of the image; use the smaller of the horizontal
            and vertical values. Non-positive values are treated as 300.
        level (float): Despeckle strength; values of 0 or below return a copy.
        dbg (DebugImages | None): Receives the components with the big ones
            merged into one, then the Voronoi cells of the first pass and, when
            it runs, of the second; each component in its own colour.

    Returns:
        NDArray[np.uint8]: New image of the same shape where removed ink is 255
            and everything else is unchanged. An image with ink but no
            component reaching the big-object size loses all of it.
    """
    if level <= 0:
        return binary.copy()
    dpi = dpi if dpi > 0 else _DEFAULT_DPI
    thresholds = _Thresholds(level, dpi)

    components = ink_components(binary)
    if components.pixels.size == 0:
        return binary.copy()

    # Every big component becomes node 0; small ones get nodes 1..m.
    is_small = (components.boxes[:, 2:] < thresholds.big_object_size).all(axis=1)
    node_of_component = np.cumsum(is_small, dtype=np.int32)
    node_of_component[~is_small] = 0
    page = _InkNodes(binary, components, node_of_component)
    if dbg is not None:
        dbg.add(_visualized(page.whole_map()), "big_components_unified")
    if is_small.all():
        return np.where(binary == 0, np.uint8(255), binary)

    boxes = components.boxes[is_small]
    node_pixels = np.empty(len(boxes) + 1, dtype=np.float64)
    node_pixels[0] = binary.size  # Never too small to be a target.
    node_pixels[1:] = components.pixels[is_small]
    attach_distance = thresholds.attach_distance(node_pixels[1:])
    everyone = np.ones(node_pixels.size, dtype=bool)

    near = _NEAR_REACH * attach_distance
    windows = _windows_around(boxes, near, binary.shape)
    most_pixels = _MAX_NEAR_SHARE * binary.size
    # Packed windows stand in for the near windows, so they may cost no more.
    pairs, unsettled = _PackedLooks(page, boxes, node_pixels, thresholds).settle(
        round(_PACKED_SIDE * dpi / _REFERENCE_DPI), min(most_pixels, _area(windows))
    )
    if not unsettled.all():
        windows = _windows_around(boxes[unsettled], near[unsettled], binary.shape)
    if _area(windows) <= most_pixels:
        found = _nearest_neighbour_distances(
            page, windows, everyone, near[unsettled].max(initial=0)
        )
        pairs = _merged([pairs, found], node_pixels.size)
        # A mark reached here is kept and has a neighbour heavy enough to anchor
        # it, so nothing below depends on its other neighbours.
        unsettled &= ~_reachable_from_big(*pairs, node_pixels, thresholds)[1:]

    if unsettled.any():
        found = _wide_pairs(
            page, boxes[unsettled], attach_distance[unsettled], everyone
        )
        pairs = _merged([pairs, found], node_pixels.size)
    if dbg is not None:
        cells = _voronoi_cells(page.whole_map(), everyone)
        dbg.add(_visualized(cells), "voronoi")
    near_small, near_big = _anchor_tags(
        *pairs, node_pixels, thresholds, node_pixels.size
    )
    only_small = near_small & ~near_big
    only_small[0] = False
    if only_small.any():
        # Voronoi cells of nearer components can hide a bigger neighbour, so
        # components with only small neighbours look again with the others
        # fixed in place.
        marks = only_small[1:]
        kept = _reachable_from_big(*pairs, node_pixels, thresholds)[1:]
        reach = _reach_of_attachments(
            node_pixels[1:], attach_distance, marks, unsettled & ~kept, thresholds
        )
        found = _wide_pairs(page, boxes[marks], reach, only_small)
        pairs = _merged([pairs, found], node_pixels.size)
        if dbg is not None:
            cells = _voronoi_cells(page.whole_map(), only_small)
            dbg.add(_visualized(cells), "voronoi_special")

    keep = _reachable_from_big(*pairs, node_pixels, thresholds)
    result = binary.copy()
    if not keep.all():
        unwanted = ~keep[node_of_component]
        map_row_strips(
            result.shape,
            _ERASING_BYTES_PER_PIXEL,
            partial(_erase, components, unwanted, result),
        )
    return result


@dataclass(frozen=True, eq=False)
class _InkNodes:
    """The page with the node of every ink pixel."""

    binary: NDArray[np.uint8]
    """The page, 0 is ink."""
    components: InkComponents
    """The components of its ink."""
    node_of_component: NDArray[np.int32]
    """Node of each component."""

    def nodes(self, rows: slice, cols: slice) -> NDArray[np.int32]:
        """Node of each ink pixel of a window, in row-major order."""
        return self.components.spread(self.node_of_component, rows, cols)

    def nodes_at(self, ink: NDArray[np.intp]) -> NDArray[np.int32]:
        """Node of each ink pixel given by its index into the flat page."""
        return self.node_of_component[self.components.at(ink)]

    def whole_map(self) -> NDArray[np.int32]:
        """Node per pixel of the page, -1 for background."""
        height, width = self.binary.shape
        nodes = np.full(self.binary.shape, -1, dtype=np.int32)
        nodes[self.binary == 0] = self.nodes(slice(0, height), slice(0, width))
        return nodes


def _erase(
    components: InkComponents,
    unwanted: NDArray[np.bool_],
    result: NDArray[np.uint8],
    strip: RowBand,
) -> None:
    """Whiten the ink of the unwanted components in a strip of ``result``."""
    erased = components.spread(unwanted, strip.rows, slice(0, result.shape[1]))
    if erased.any():
        rows = result[strip.rows]
        rows[np.unravel_index(np.flatnonzero(rows == 0)[erased], rows.shape)] = 255


class _PackedLooks:
    """Looks at marks in small windows of their own, packed into one image.

    A look settles a mark when its window shows a neighbour that keeps it. It
    also does when the window holds all the ink within the mark's attach
    distance and that is the mark's own: two components are never nearer in a
    border pair than their nearest pixels are, so the mark is removed, and no
    pair is close enough for the mark itself to attach over. A larger
    neighbour may still be close enough to the mark by its own measure.
    """

    def __init__(
        self,
        page: _InkNodes,
        boxes: NDArray[np.int32],
        node_pixels: NDArray[np.float64],
        thresholds: _Thresholds,
    ) -> None:
        """Start with every mark open.

        Args:
            page (_InkNodes): The page and the nodes of its ink.
            boxes (NDArray[np.int32]): Left, top, width and height, one row per
                mark.
            node_pixels (NDArray[np.float64]): Pixels of each node.
            thresholds (_Thresholds): Limits of the level.
        """
        self._page, self._boxes = page, boxes
        self._node_pixels, self._thresholds = node_pixels, thresholds
        self._sq_attach = node_pixels[1:] * thresholds.pixels_to_sq_dist
        self._longest = boxes[:, 2:].max(axis=1, initial=0)
        self._pairs = _merged([], node_pixels.size)
        self._unsettled = np.ones(len(boxes), dtype=bool)

    def settle(self, side: int, most_pixels: float) -> tuple[_Pairs, NDArray[np.bool_]]:
        """Look at the marks if that is likely to cost less than it saves.

        A few marks are tried first. The others follow when their windows, and
        the windows on the page of the marks that the tried ones say will stay
        open, fit the budget.

        Args:
            side (int): Side of a mark's first window, in pixels.
            most_pixels (float): Most pixels of windows on the page that the
                looks may cost.

        Returns:
            tuple[_Pairs, NDArray[np.bool_]]: The border pairs found, and per
                mark whether its fate is still open.
        """
        count = len(self._boxes)
        cost = _PACKED_PIXEL_COST * count * (side + 1) ** 2
        if side > min(self._page.binary.shape) or cost > most_pixels:
            return self._pairs, self._unsettled
        all_marks = np.arange(count)
        if count <= _MARKS_TRIED:
            self._look_closely(all_marks, side, most_pixels - cost)
            return self._pairs, self._unsettled
        tried = np.linspace(0, count - 1, _MARKS_TRIED).astype(np.intp)
        spent = self._look_closely(tried, side, cost * tried.size / count)
        left_open = tried[self._unsettled[tried]]
        reach = _NEAR_REACH * np.sqrt(self._sq_attach[left_open])
        _, _, width, height = self._boxes[left_open].T
        # A mark left open gets a near window on the page, made of whole tiles.
        on_page = (width + 2 * reach + _TILE) * (
            height + 2 * reach / _VERTICAL_SCALE + _TILE
        )
        if (spent + on_page.sum()) * count / tried.size > most_pixels:
            # What the tried windows found is dropped, so that the page goes on
            # exactly as one never looked at.
            return _merged([], self._node_pixels.size), np.ones(count, dtype=bool)
        others = np.setdiff1d(all_marks, tried)
        self._look_closely(others, side, cost * others.size / count)
        return self._pairs, self._unsettled

    def _look_closely(
        self, marks: NDArray[np.intp], side: int, most_pixels: float
    ) -> float:
        """Look at marks in their first windows, then at those that may be alone.

        A mark may be alone when its window showed no other ink within its
        attach distance but does not hold all of that distance. Such marks get
        a window that does, if those cost no more than ``most_pixels``. Where
        some marks are tried first, that is the cost of the first windows, for
        them as for the others, so that the tried ones tell what the others do.

        Returns:
            float: Cost of the looks, in pixels of windows on the page.
        """
        spent = _PACKED_PIXEL_COST * marks.size * (side + 1) ** 2
        may_be_alone = marks[self._look(marks, side)]
        if may_be_alone.size == 0:
            return spent
        reach = np.ceil(np.sqrt(self._sq_attach[may_be_alone]))
        side = int((self._longest[may_be_alone] + 2 * reach).max())
        cost = _PACKED_PIXEL_COST * may_be_alone.size * (side + 1) ** 2
        if side > min(self._page.binary.shape) or cost > most_pixels:
            return spent
        self._look(may_be_alone, side)
        return spent + cost

    def _look(self, marks: NDArray[np.intp], side: int) -> NDArray[np.bool_]:
        """Look at some marks in windows of one side and settle those it can.

        Returns:
            NDArray[np.bool_]: Per mark looked at, whether it may be alone: its
                window showed no other ink within its attach distance, but
                does not hold all of that distance.
        """
        sq_attach = self._sq_attach[marks]
        found, has_company = _packed_pairs(
            self._page, self._boxes[marks], sq_attach, marks + 1, side
        )
        self._pairs = _merged([self._pairs, found], self._node_pixels.size)
        kept = _reachable_from_big(*self._pairs, self._node_pixels, self._thresholds)
        self._unsettled &= ~kept[1:]
        holds_reach = ((side - self._longest[marks]) // 2) ** 2 >= sq_attach
        self._unsettled[marks[holds_reach & ~has_company]] = False
        return ~holds_reach & ~has_company


def _packed_pairs(
    page: _InkNodes,
    boxes: NDArray[np.int32],
    sq_attach: NDArray[np.float64],
    mark_nodes: NDArray[np.intp],
    side: int,
) -> tuple[_Pairs, NDArray[np.bool_]]:
    """Find the border pairs in a square window around each mark, the windows packed.

    Each window is cut out of the page and set beside the others in one image,
    a line of paper after it. Other windows stand where the page goes on, so a
    border counts only where it is certain inside its own window, and an edge of
    the page counts as an edge of the window.

    Args:
        page (_InkNodes): The page and the nodes of its ink.
        boxes (NDArray[np.int32]): Left, top, width and height, one row per mark.
        sq_attach (NDArray[np.float64]): Squared attach distance of each mark.
        mark_nodes (NDArray[np.intp]): Node of each mark.
        side (int): Side of a window, no longer than the page is wide or high.

    Returns:
        tuple[_Pairs, NDArray[np.bool_]]: The minimum squared distance found for
            each pair of nodes, and per mark whether its window shows ink of
            another node that may lie within its attach distance.
    """
    rows, cols = page.binary.shape
    node_count = len(page.components.pixels) + 1
    pitch = side + 1
    # A box lies in the middle of its window, which is moved onto the page
    # where it would reach beyond it.
    top = np.clip(boxes[:, 1] - (side - boxes[:, 3]) // 2, 0, rows - side)
    left = np.clip(boxes[:, 0] - (side - boxes[:, 2]) // 2, 0, cols - side)
    cut_out = np.lib.stride_tricks.sliding_window_view(page.binary, (side, side))
    # Steps from a row or column of a window to the nearest one outside it,
    # none from the line of paper, which is in no window.
    inside = np.arange(pitch, dtype=np.float64)
    down = np.minimum(_VERTICAL_SCALE * inside + 1, _VERTICAL_SCALE * (side - inside))
    across = np.minimum(inside + 1, side - inside)
    per_image = max(1, _PACKED_PIXELS // pitch**2)
    parts: list[_Pairs] = []
    has_company = np.zeros(len(boxes), dtype=bool)
    for start in range(0, len(boxes), per_image):
        held = slice(start, start + per_image)
        count = len(top[held])
        in_a_row = int(np.ceil(np.sqrt(count)))
        rows_of_windows = -(-count // in_a_row)
        ink = np.zeros((rows_of_windows * in_a_row, pitch, pitch), dtype=bool)
        np.equal(cut_out[top[held], left[held]], 0, out=ink[:count, :side, :side])
        sources = (
            ink.reshape(rows_of_windows, in_a_row, pitch, pitch)
            .transpose(0, 2, 1, 3)
            .reshape(rows_of_windows * pitch, in_a_row * pitch)
        )
        y, x = np.divmod(np.flatnonzero(sources), in_a_row * pitch)
        window = start + (y // pitch) * in_a_row + x // pitch
        row, col = top[window] + y % pitch, left[window] + x % pitch
        nodes = page.nodes_at(row * cols + col)
        near = _sq_distance_to_box(boxes[window], row, col) <= sq_attach[window]
        has_company[window[near & (nodes != mark_nodes[window])]] = True
        cells = _cells_of_nearest_source(sources)
        source_flat, source_node = _sources_by_label(nodes, sources, _VERTICAL_SCALE)
        parts.append(
            _border_pairs(
                cells,
                source_flat,
                source_node,
                None,
                slice(0, len(cells)),
                (np.tile(down, rows_of_windows), np.tile(across, in_a_row)),
                node_count,
            )
        )
    return _merged(parts, node_count), has_company


def _sq_distance_to_box(
    boxes: NDArray[np.int32], row: NDArray[np.intp], col: NDArray[np.intp]
) -> NDArray[np.intp]:
    """Squared distance from each pixel to its box, at most that to any pixel in it.

    Args:
        boxes (NDArray[np.int32]): Left, top, width and height, one row per pixel.
        row (NDArray[np.intp]): Row of each pixel.
        col (NDArray[np.intp]): Column of each pixel.

    Returns:
        NDArray[np.intp]: Zero for a pixel inside its box.
    """
    left, top, width, height = boxes.T
    off_y = np.maximum(np.maximum(top - row, row - top - height + 1), 0)
    off_x = np.maximum(np.maximum(left - col, col - left - width + 1), 0)
    return off_y**2 + off_x**2


def _reach_of_attachments(
    pixels: NDArray[np.float64],
    attach_distance: NDArray[np.float64],
    marks: NDArray[np.bool_],
    undecided: NDArray[np.bool_],
    thresholds: _Thresholds,
) -> NDArray[np.float64]:
    """Per mark, the longest distance over which it attaches or is attached to.

    A heavier mark attaches from farther away than a lighter one, so a window
    sized for the lighter one alone can miss the border between them.

    Args:
        pixels (NDArray[np.float64]): Pixels of every mark.
        attach_distance (NDArray[np.float64]): Attach distance of every mark.
        marks (NDArray[np.bool_]): Per mark, whether its reach is wanted.
        undecided (NDArray[np.bool_]): Per mark, whether it may yet be kept by
            attaching to one of ``marks``.
        thresholds (_Thresholds): Limits of the level.

    Returns:
        NDArray[np.float64]: One distance for each of ``marks``.
    """
    own = attach_distance[marks]
    weights = np.sort(pixels[undecided])
    heaviest_held = pixels[marks] / thresholds.min_relative_parent_weight
    lighter = np.searchsorted(weights, heaviest_held, side="right")
    # Nothing attaches where no undecided mark is light enough.
    attaching = np.concatenate([[0.0], weights])[lighter]
    return np.maximum(own, thresholds.attach_distance(attaching))


def _wide_pairs(
    page: _InkNodes,
    boxes: NDArray[np.int32],
    attach_distance: NDArray[np.float64],
    claims: NDArray[np.bool_],
) -> _Pairs:
    """Find the border pairs in wide windows around some marks.

    Args:
        page (_InkNodes): The page and the nodes of its ink.
        boxes (NDArray[np.int32]): Left, top, width and height, one row per mark.
        attach_distance (NDArray[np.float64]): Attach distance of each mark.
        claims (NDArray[np.bool_]): Per node, whether its ink claims territory.

    Returns:
        _Pairs: The minimum squared distance found for each pair of nodes.
    """
    reaches = _WIDE_REACH * attach_distance
    return _nearest_neighbour_distances(
        page,
        _windows_around(boxes, reaches, page.binary.shape),
        claims,
        reaches.max(),
    )


def _voronoi_cells(
    nodes: NDArray[np.int32], claims: NDArray[np.bool_]
) -> NDArray[np.int32]:
    """Assign every pixel to the node of its nearest claiming ink pixel.

    Ink of nodes that do not claim keeps its own node. The whole array is
    transformed at once, unlike the windows of :func:`_nearest_neighbour_distances`,
    so it costs more memory and is only made for debug images.

    Args:
        nodes (NDArray[np.int32]): Node id per pixel, -1 for background.
        claims (NDArray[np.bool_]): Per node, whether its ink claims territory.

    Returns:
        NDArray[np.int32]: Node id per pixel; -1 everywhere when no ink claims.
    """
    ink = nodes >= 0
    sources = ink & claims[np.where(ink, nodes, 0)]
    if not sources.any():
        return np.full(nodes.shape, -1, dtype=np.int32)
    scale = _VERTICAL_SCALE
    stretched = np.repeat((~sources).view(np.uint8), scale, 0)
    _, label_image = cv2.distanceTransformWithLabels(
        stretched, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    _, source_node = _sources_by_label(nodes[sources], sources, scale)
    cells = source_node[np.asarray(label_image, dtype=np.int32)[::scale]]
    np.copyto(cells, nodes, where=ink & ~sources)
    return cells


def _visualized(nodes: NDArray[np.int32]) -> NDArray[np.uint8]:
    """Draw each node in its own hue on white, as upstream's connectivity maps.

    Hues come from the bit-reversed node number, so neighbouring numbers get
    far apart colours.

    Args:
        nodes (NDArray[np.int32]): Node id per pixel, -1 for background.

    Returns:
        NDArray[np.uint8]: (H, W, 3) BGR picture.
    """
    labels = np.arange(1, int(nodes.max(initial=-1)) + 2, dtype=np.int64)
    bits = np.maximum(1, np.ceil(np.log2(labels + 1)).astype(np.int64))
    reversed_bits = np.zeros_like(labels)
    for bit in range(int(bits.max(initial=1))):
        reversed_bits |= ((labels >> bit) & 1) << np.maximum(bits - 1 - bit, 0)
    # npd: ok one hue per label, for debug images
    hue = np.round(0.99 * 179 * reversed_bits / ((1 << bits) - 1)).astype(np.uint8)
    hsv = np.full((labels.size, 1, 3), 255, dtype=np.uint8)
    hsv[:, 0, 0] = hue
    palette = np.vstack(
        [[[255, 255, 255]], cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[:, 0, :]]
    ).astype(np.uint8)
    return palette[nodes + 1]


def _windows_around(
    boxes: NDArray[np.int32], reaches: NDArray[np.float64], shape: tuple[int, ...]
) -> list[_Window]:
    """Rectangles of the page that together hold every box grown by its reach.

    Grown boxes that overlap or touch share a window. Windows may overlap.

    Args:
        boxes (NDArray[np.int32]): Left, top, width and height, one row per mark.
        reaches (NDArray[np.float64]): Growth of each box to the left and right;
            up and down it is divided by the vertical scale.
        shape (tuple[int, ...]): Height and width of the page.

    Returns:
        list[_Window]: Rows and columns of each window; a single one for the
            whole page when separate ones would add up to more than that.
    """
    left, top, width, height = boxes.T
    rows_of_tiles, cols_of_tiles = (-(-size // _TILE) for size in shape)
    grow_y = reaches / _VERTICAL_SCALE
    y0 = (np.maximum(top - grow_y, 0) // _TILE).astype(np.intp)
    x0 = (np.maximum(left - reaches, 0) // _TILE).astype(np.intp)
    y1 = (np.minimum(top + height + grow_y, shape[0] - 1) // _TILE).astype(np.intp) + 1
    x1 = (np.minimum(left + width + reaches, shape[1] - 1) // _TILE).astype(np.intp) + 1
    # Summing signed corners both ways counts the boxes over each tile.
    corners = np.zeros((rows_of_tiles + 1, cols_of_tiles + 1), dtype=np.int32)
    for y, x, sign in ((y0, x0, 1), (y0, x1, -1), (y1, x0, -1), (y1, x1, 1)):
        np.add.at(corners, (y, x), sign)
    covered = corners.cumsum(axis=0).cumsum(axis=1) > 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(
        covered.view(np.uint8), connectivity=4
    )
    windows = [
        (
            slice(y * _TILE, min((y + h) * _TILE, shape[0])),
            slice(x * _TILE, min((x + w) * _TILE, shape[1])),
        )
        for x, y, w, h, _ in stats[1:].tolist()
    ]
    if _area(windows) > shape[0] * shape[1]:
        return [(slice(0, shape[0]), slice(0, shape[1]))]
    return windows


def _area(windows: list[_Window]) -> int:
    """Pixels in all windows, counting overlaps as often as they occur."""
    return sum(
        (rows.stop - rows.start) * (cols.stop - cols.start) for rows, cols in windows
    )


def _nearest_neighbour_distances(
    page: _InkNodes,
    windows: list[_Window],
    claims: NDArray[np.bool_],
    reach: float,
) -> _Pairs:
    """Find the closest approach between components that share a Voronoi border.

    Every pixel is assigned to the nearest source pixel under the metric with
    doubled vertical distances; the ink of nodes that do not claim keeps its own
    node. Wherever two adjacent pixels belong to cells of different components,
    the squared plain Euclidean distance between their two source pixels is a
    candidate for the distance between those components.

    Args:
        page (_InkNodes): The page and the nodes of its ink.
        windows (list[_Window]): Parts of the page to look at.
        claims (NDArray[np.bool_]): Per node, whether its ink claims territory.
        reach (float): Longest reach the windows were made with. Each band that a
            window is cut into sees half of it above and below its own rows.

    Returns:
        _Pairs: The minimum squared distance found for each pair of nodes.
    """
    halo = int(np.ceil(reach / 2 / _VERTICAL_SCALE))
    claiming = None if claims.all() else claims[page.node_of_component]
    parts: list[_Pairs] = []
    for rows, cols in windows:
        height = rows.stop - rows.start
        bytes_per_row = (cols.stop - cols.start) * _BAND_BYTES_PER_PIXEL
        is_small = height * bytes_per_row <= _SMALL_WINDOW_BYTES
        parts += map_row_bands(
            height,
            halo,
            bytes_per_row,
            partial(_band_pairs, page, claims, claiming, (rows, cols)),
            band_bytes=_SMALL_WINDOW_BAND_BYTES if is_small else None,
            min_halos=_BAND_HALOS,
        )
    return _merged(parts, claims.size)


def _band_pairs(
    page: _InkNodes,
    claims: NDArray[np.bool_],
    claiming: NDArray[np.bool_] | None,
    window: _Window,
    band: RowBand,
) -> _Pairs:
    """Return the border pairs of the pixel pairs that start in a band of a window.

    ``claiming`` is ``claims`` per component, or None when every node claims.
    """
    rows = slice(window[0].start + band.top, window[0].start + band.bottom)
    cols = window[1]
    paper = page.binary[rows, cols]
    sources = paper == 0
    if claiming is not None:
        sources[sources] = page.components.spread(claiming, rows, cols)
    if not sources.any():
        return _merged([], claims.size)

    cells = _cells_of_nearest_source(sources)
    nodes = page.nodes(rows, cols)
    fixed = None
    if claiming is not None:
        fixed = np.full(sources.shape, -1, dtype=np.int32)
        fixed[paper == 0] = nodes
        fixed[sources] = -1
        nodes = nodes[claims[nodes]]
    source_flat, source_node = _sources_by_label(nodes, sources, _VERTICAL_SCALE)
    del nodes
    return _border_pairs(
        cells,
        source_flat,
        source_node,
        fixed,
        band.inside,
        (
            _steps_outside(rows, page.binary.shape[0], _VERTICAL_SCALE),
            _steps_outside(cols, page.binary.shape[1], 1),
        ),
        claims.size,
    )


def _cells_of_nearest_source(sources: NDArray[np.bool_]) -> NDArray[np.int32]:
    """Label every pixel with its nearest source, doubling vertical distances.

    Args:
        sources (NDArray[np.bool_]): The source pixels, at least one.

    Returns:
        NDArray[np.int32]: Per pixel, the label that :func:`_sources_by_label` leads
            back to a source from.
    """
    # Stretching rows makes the Euclidean transform use the scaled metric. Row
    # r of the stretched grid shows row r // scale of the image.
    scale = _VERTICAL_SCALE
    stretched = np.repeat((~sources).view(np.uint8), scale, 0)
    # Indexing drops the distances as soon as the transform returns.
    label_image = cv2.distanceTransformWithLabels(
        stretched, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )[1]
    del stretched
    # Only the first stretched copy of each image row is looked at, so the
    # neighbours compared are the 4-connected pixels of the image. The copy
    # lets the stretched labels go.
    return np.ascontiguousarray(label_image[::scale], dtype=np.int32)


def _steps_outside(span: slice, size: int, scale: int) -> NDArray[np.float64]:
    """Stretched steps from each index in ``span`` to the nearest of ``0:size`` outside.

    An index stands for the first of its ``scale`` copies, so the last copy of the
    index before the span is nearer than the first copy of the one after it.
    """
    index = np.arange(span.start, span.stop, dtype=np.float64)
    before = scale * (index - span.start) + 1 if span.start > 0 else np.inf
    after = scale * (span.stop - index) if span.stop < size else np.inf
    return np.broadcast_to(np.minimum(before, after), index.shape)


def _sources_by_label(
    node: NDArray[np.int32],
    sources: NDArray[np.bool_],
    scale: int,
) -> tuple[NDArray[np.int32 | np.int64], NDArray[np.int32]]:
    """List the source pixel behind every label of the stretched transform.

    OpenCV numbers the zero pixels of a ``DIST_LABEL_PIXEL`` transform from 1 in
    row-major order. The stretched image repeats each image row ``scale`` times,
    so in label order the sources of each row come ``scale`` times in a row.

    Args:
        node (NDArray[np.int32]): Node of each source pixel, in row-major order.
        sources (NDArray[np.bool_]): Pixels that were zero before stretching.
        scale (int): Number of stretched rows per image row.

    Returns:
        tuple: ``(flat, node)`` indexed by label: the flat index into ``sources``
            of the label's source pixel and that pixel's node. Entry 0 is unused.
            ``flat`` is int32 unless ``sources`` has more pixels than that counts.
    """
    # These arrays have an entry or two per source pixel, so on a page dense with
    # ink they are as large as the page.
    index_type = np.int32 if sources.size <= np.iinfo(np.int32).max else np.int64
    flat = np.flatnonzero(sources).astype(index_type)
    counts = np.count_nonzero(sources, axis=1)
    counts = counts[counts > 0]
    first_copy = scale * (np.cumsum(counts) - counts)
    # Entry n counts up through ``flat`` with the label n, and goes back to the
    # row's first source where each further copy of the row begins.
    by_label = np.ones(scale * flat.size + 1, dtype=index_type)
    by_label[:2] = 0
    for copy in range(1, scale):
        by_label[1 + first_copy + copy * counts] -= counts.astype(index_type)
    np.cumsum(by_label, dtype=index_type, out=by_label)
    label_node = np.empty(by_label.size, dtype=node.dtype)
    # In chunks and in place, because a page dense with ink has no room for
    # another array, nor for the int64 copy NumPy makes of the index.
    for start in range(0, by_label.size, _LOOKUP_CHUNK):
        chunk = by_label[start : start + _LOOKUP_CHUNK]
        label_node[start : start + _LOOKUP_CHUNK] = node[chunk]
        chunk[:] = flat[chunk]
    label_node[0] = -1
    return by_label, label_node


def _border_pairs(
    cells: NDArray[np.int32],
    source_flat: NDArray[np.int32 | np.int64],
    source_node: NDArray[np.int32],
    fixed: NDArray[np.int32] | None,
    rows: slice,
    steps_outside: tuple[NDArray[np.float64], NDArray[np.float64]],
    node_count: int,
) -> _Pairs:
    """List the squared source distance at every border between two components.

    A fixed pixel belongs to its own node and is its own source; any other pixel
    belongs to the source of its cell. A pixel is compared with its left
    and its upper neighbour. Every pixel has a node, because every cell has a
    source. Pairs with a pixel that ink outside the array could claim are left out.

    Args:
        cells (NDArray[np.int32]): Distance label of every pixel.
        source_flat (NDArray[np.int32 | np.int64]): Flat index into ``cells`` of the
            source of each label.
        source_node (NDArray[np.int32]): Node of the source of each label.
        fixed (NDArray[np.int32] | None): Node of each pixel that is its own
            source and -1 for the others, or None when there are none.
        rows (slice): Rows whose pixels are compared.
        steps_outside (tuple[NDArray[np.float64], NDArray[np.float64]]): Per row
            and per column, the distance to the nearest place outside the array
            that may hold ink, in the metric with doubled vertical distances.
        node_count (int): Number of nodes.

    Returns:
        tuple: Parallel arrays of the lower node, the higher node and the
            smallest squared distance, one entry per pair of components with a
            border between them.
    """
    first = max(rows.start - 1, 0)
    cell = cells[first : rows.stop]
    node = source_node[cell]
    fixed_rows = None if fixed is None else fixed[first : rows.stop]
    if fixed_rows is not None:
        np.copyto(node, fixed_rows, where=fixed_rows >= 0)
    width = cells.shape[1]

    def source_of(
        pixels: tuple[NDArray[np.intp], NDArray[np.intp]],
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]:
        """Row and column of each pixel's source, and whether that is certain."""
        flat = source_flat[cell[pixels]].astype(np.int64)
        y, x = pixels[0] + first, pixels[1]
        if fixed_rows is not None:
            flat = np.where(fixed_rows[pixels] >= 0, y * width + x, flat)
        source_y, source_x = np.divmod(flat, width)
        distance = np.hypot(source_x - x, _VERTICAL_SCALE * (source_y - y))
        outside = np.minimum(steps_outside[0][y], steps_outside[1][x])
        return source_y, source_x, distance < _CHAMFER_RATIO * outside

    def pairs_between(
        a: tuple[NDArray[np.intp], NDArray[np.intp]],
        b: tuple[NDArray[np.intp], NDArray[np.intp]],
    ) -> _Pairs:
        y_a, x_a, certain_a = source_of(a)
        y_b, x_b, certain_b = source_of(b)
        certain = certain_a & certain_b
        node_a = node[a][certain].astype(np.int64)
        node_b = node[b][certain].astype(np.int64)
        sq_dist = ((x_a - x_b) ** 2 + (y_a - y_b) ** 2)[certain]
        return np.minimum(node_a, node_b), np.maximum(node_a, node_b), sq_dist

    # The upper row is context only when the band does not start at the top.
    own_first = rows.start - first
    # A page dense with small marks has a border at most of its pixels, and a
    # border takes over a hundred bytes of indexes and distances while its
    # pair is worked out, so the pairs are reduced a strip of rows at a time.
    strip = max(1, _BORDER_STRIP_PIXELS // width)
    parts: list[_Pairs] = []
    for top in range(0, node.shape[0], strip):
        bottom = min(node.shape[0], top + strip)
        own_top = max(top, own_first)
        y, x = _true_pixels(node[own_top:bottom, 1:] != node[own_top:bottom, :-1])
        y += own_top
        left = pairs_between((y, x + 1), (y, x))
        lower_top = max(top, 1)
        y, x = _true_pixels(node[lower_top:bottom] != node[lower_top - 1 : bottom - 1])
        y += lower_top - 1
        up = pairs_between((y + 1, x), (y, x))
        parts.append(
            _min_per_pair(
                np.concatenate([left[0], up[0]]),
                np.concatenate([left[1], up[1]]),
                np.concatenate([left[2], up[2]]),
                node_count,
            )
        )
    return _merged(parts, node_count)


def _true_pixels(mask: NDArray[np.bool_]) -> tuple[NDArray[np.intp], ...]:
    """Return ``np.nonzero(mask)``, faster for a sparse 2-D mask."""
    # np.nonzero on a 2-D mask costs about ten times more than on a flat one.
    return np.unravel_index(np.flatnonzero(mask), mask.shape)


def _merged(parts: list[_Pairs], node_count: int) -> _Pairs:
    """Join lists of pairs, keeping the smallest squared distance of each pair.

    Args:
        parts (list[_Pairs]): The lists; emptied, so that they are not held
            beside their joined copy.
        node_count (int): Number of nodes.

    Returns:
        _Pairs: Each pair once.
    """
    empty = np.empty(0, dtype=np.int64)
    # Three tuples of arrays: every list's lower nodes, higher nodes, distances.
    # Each is popped as it is joined, so that only ``_min_per_pair`` holds it.
    columns = list(zip((empty, empty, empty), *parts, strict=True))
    parts.clear()
    return _min_per_pair(
        np.concatenate(columns.pop(0)),
        np.concatenate(columns.pop(0)),
        np.concatenate(columns.pop(0)),
        node_count,
    )


def _min_per_pair(
    lo: NDArray[np.int64],
    hi: NDArray[np.int64],
    sq_dist: NDArray[np.int64],
    node_count: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Collapse repeated ``(lo, hi)`` pairs to their smallest squared distance.

    A page dense with small marks has millions of pairs, so each array is let
    go as soon as the next is made from it; that frees the ones a caller
    passes without keeping.
    """
    if lo.size == 0:
        return lo, hi, sq_dist
    pair = lo * node_count
    pair += hi
    del lo, hi
    dist_bits = int(sq_dist.max()).bit_length()
    if (node_count * node_count).bit_length() + dist_bits > 62:
        order = np.lexsort((sq_dist, pair))
        pair, sq_dist = pair[order], sq_dist[order]
    else:
        # One sort of packed (pair, distance) values beats a two-key lexsort.
        pair <<= dist_bits
        pair |= sq_dist
        pair.sort()
        sq_dist = pair & ((1 << dist_bits) - 1)
        pair >>= dist_bits
    first = np.empty(pair.size, dtype=bool)
    first[0] = True
    np.not_equal(pair[1:], pair[:-1], out=first[1:])
    pair, sq_dist = pair[first], sq_dist[first]
    lo = pair // node_count
    pair %= node_count
    return lo, pair, sq_dist


def _anchor_tags(
    lo: NDArray[np.int64],
    hi: NDArray[np.int64],
    sq_dist: NDArray[np.int64],
    node_pixels: NDArray[np.float64],
    thresholds: _Thresholds,
    node_count: int,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Flag nodes that have a close neighbour, split by neighbour weight.

    Returns:
        tuple: ``(near_small, near_big)``. ``near_big`` is set when some close
            neighbour is heavy enough to anchor the node; ``near_small`` when
            some close neighbour is too light.
    """
    near_small = np.zeros(node_count, dtype=bool)
    near_big = np.zeros(node_count, dtype=bool)
    for source, target in ((lo, hi), (hi, lo)):
        close = sq_dist <= node_pixels[source] * thresholds.pixels_to_sq_dist
        heavy = (
            node_pixels[target]
            >= thresholds.min_relative_parent_weight * node_pixels[source]
        )
        near_big[source[close & heavy]] = True
        near_small[source[close & ~heavy]] = True
    return near_small, near_big


def _reachable_from_big(
    lo: NDArray[np.int64],
    hi: NDArray[np.int64],
    sq_dist: NDArray[np.int64],
    node_pixels: NDArray[np.float64],
    thresholds: _Thresholds,
) -> NDArray[np.bool_]:
    """Return the nodes that chain back to the big component through attachments.

    A node attaches to a neighbour when it is close enough and the neighbour is
    not much lighter; attachment is followed transitively.
    """

    def can_attach(
        source: NDArray[np.int64], target: NDArray[np.int64]
    ) -> NDArray[np.bool_]:
        close = sq_dist <= node_pixels[source] * thresholds.pixels_to_sq_dist
        heavy = (
            node_pixels[target]
            >= node_pixels[source] * thresholds.min_relative_parent_weight
        )
        return close & heavy

    upwards, downwards = can_attach(lo, hi), can_attach(hi, lo)
    source = np.concatenate([lo[upwards], hi[downwards]])
    target = np.concatenate([hi[upwards], lo[downwards]])

    keep = np.zeros(node_pixels.size, dtype=bool)
    keep[0] = True
    while True:
        newly = keep[target] & ~keep[source]
        if not newly.any():
            return keep
        keep[source[newly]] = True
