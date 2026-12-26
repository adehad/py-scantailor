"""Despeckling in bands matches evaluating the whole image at once."""

from collections.abc import Callable

import cv2
import numpy as np
import pytest

from scantailor.imageproc import despeckle as module
from scantailor.imageproc.despeckle import despeckle
from scantailor.imageproc.ink_components import ink_components

_SCALE = module._VERTICAL_SCALE


def pairs_over_whole_image(nodes, sources, fixed=None):
    stretched = np.repeat(np.where(sources, 0, 255).astype(np.uint8), _SCALE, 0)
    _, label_image = cv2.distanceTransformWithLabels(
        stretched, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    cells = np.asarray(label_image, dtype=np.int32)
    source_y, source_x = np.nonzero(sources)
    stretched_y = (source_y * _SCALE)[:, None] + np.arange(_SCALE)
    cell_ids = cells[stretched_y, source_x[:, None]].reshape(-1)
    table_x = np.zeros(cell_ids.max() + 1, dtype=np.int32)
    table_y = np.zeros_like(table_x)
    table_node = np.full_like(table_x, -1)
    table_x[cell_ids] = np.repeat(source_x, _SCALE)
    table_y[cell_ids] = np.repeat(source_y, _SCALE)
    table_node[cell_ids] = np.repeat(nodes[source_y, source_x], _SCALE)

    cell_node = table_node[cells]
    if fixed is not None:
        fixed_stretched = np.repeat(fixed, _SCALE, 0)
        cell_node[fixed_stretched] = np.repeat(nodes, _SCALE, 0)[fixed_stretched]

    def source_points(rows, cols):
        cell = cells[rows, cols]
        x = table_x[cell].astype(np.int64)
        y = table_y[cell].astype(np.int64)
        if fixed is not None:
            own = fixed[rows // _SCALE, cols]
            x = np.where(own, cols, x)
            y = np.where(own, rows // _SCALE, y)
        return x, y

    parts_a, parts_b, parts_d = [], [], []
    comparisons = (
        (cell_node[::_SCALE, :-1], cell_node[::_SCALE, 1:], (_SCALE, 1), (0, 1)),
        (
            cell_node[:-_SCALE:_SCALE],
            cell_node[_SCALE::_SCALE],
            (_SCALE, 1),
            (_SCALE, 0),
        ),
    )
    for first, second, step, offset in comparisons:
        i, j = np.nonzero(first != second)
        row_a, col_a = i * step[0], j * step[1]
        row_b, col_b = row_a + offset[0], col_a + offset[1]
        x_a, y_a = source_points(row_a, col_a)
        x_b, y_b = source_points(row_b, col_b)
        parts_a.append(first[i, j].astype(np.int64))
        parts_b.append(second[i, j].astype(np.int64))
        parts_d.append((x_a - x_b) ** 2 + (y_a - y_b) ** 2)
    node_a = np.concatenate(parts_a)
    node_b = np.concatenate(parts_b)
    sq_dist = np.concatenate(parts_d)
    valid = (node_a >= 0) & (node_b >= 0)
    return module._min_per_pair(
        np.minimum(node_a, node_b)[valid],
        np.maximum(node_a, node_b)[valid],
        sq_dist[valid],
        int(nodes.max()) + 1,
    )


def despeckle_over_whole_image(binary, dpi, level):
    if level <= 0:
        return binary.copy()
    thresholds = module._Thresholds(level, dpi if dpi > 0 else 300)
    ink = binary == 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.view(np.uint8), connectivity=8
    )
    if count == 1:
        return binary.copy()
    width = stats[:, cv2.CC_STAT_WIDTH]
    height = stats[:, cv2.CC_STAT_HEIGHT]
    is_big = (width >= thresholds.big_object_size) | (
        height >= thresholds.big_object_size
    )
    is_big[0] = False
    small_labels = np.flatnonzero(~is_big)[1:]
    node_of_label = np.zeros(count, dtype=np.int32)
    node_of_label[small_labels] = np.arange(1, small_labels.size + 1, dtype=np.int32)
    node_of_label[0] = -1
    if not is_big.any():
        return np.where(ink, np.uint8(255), binary)
    nodes = node_of_label[labels]
    node_pixels = np.empty(small_labels.size + 1, dtype=np.float64)
    node_pixels[0] = binary.size
    node_pixels[1:] = stats[small_labels, cv2.CC_STAT_AREA]
    lo, hi, sq_dist = pairs_over_whole_image(nodes, ink)
    near_small, near_big = module._anchor_tags(
        lo, hi, sq_dist, node_pixels, thresholds, node_pixels.size
    )
    only_small = near_small & ~near_big
    only_small[0] = False
    if only_small.any():
        second = pairs_over_whole_image(
            nodes, ink & only_small[nodes], fixed=ink & ~only_small[nodes]
        )
        lo, hi, sq_dist = module._min_per_pair(
            np.concatenate([lo, second[0]]),
            np.concatenate([hi, second[1]]),
            np.concatenate([sq_dist, second[2]]),
            node_pixels.size,
        )
    keep = module._reachable_from_big(lo, hi, sq_dist, node_pixels, thresholds)
    return np.where(ink & ~keep[nodes], np.uint8(255), binary)


def _text_like_page(seed: int, dpi: int, height: int, width: int) -> np.ndarray:
    """Words, specks and small blobs scattered over a page, some near its edges."""
    rng = np.random.default_rng(seed)
    page = np.full((height, width), 255, dtype=np.uint8)
    for _ in range(int(rng.integers(5, 60))):
        top = int(rng.integers(0, height - 40))
        left = int(rng.integers(0, width - 80))
        scale = float(rng.uniform(0.5, 1.5)) * dpi / 300
        cv2.putText(
            page, "wordx", (left, top + 30), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, 1
        )
    specks = int(rng.integers(0, 400))
    page[rng.integers(0, height, specks), rng.integers(0, width, specks)] = 0
    for _ in range(int(rng.integers(0, 40))):
        top = int(rng.integers(0, height - 6))
        left = int(rng.integers(0, width - 6))
        size = int(rng.integers(1, 5))
        page[top : top + size, left : left + size] = 0
    return page


@pytest.fixture(params=[0, 40, 400], ids=["no-bands", "40-row-bands", "400-row-bands"])
def bands(request: pytest.FixtureRequest, band_height: Callable[[int], None]) -> int:
    """Bands shorter than the halo, of a few halos, and one band for the whole page."""
    band_height(request.param)
    return request.param


class TestMatchesWholeImageEvaluation:
    # The first two reach every branch the full 6 x 3 x 3 sweep reaches.
    @pytest.mark.parametrize(
        ("level", "dpi", "seed"),
        [(1.0, 300, 1), (1.0, 150, 0), (2.0, 600, 3), (3.0, 300, 5)],
    )
    def test_scattered_page_gives_identical_pixels(
        self, bands: int, seed: int, dpi: int, level: float
    ) -> None:
        page = _text_like_page(seed, dpi, 1100 + 37 * seed, 600 + 53 * seed)

        banded = despeckle(page, dpi, level)

        assert np.array_equal(banded, despeckle_over_whole_image(page, dpi, level))

    def test_small_cluster_in_a_large_empty_page_gives_identical_pixels(
        self, bands: int
    ) -> None:
        page = np.full((1500, 900), 255, dtype=np.uint8)
        page[700:740, 400:520] = 0
        page[690:694, 410:414] = 0
        page[760:762, 600:602] = 0
        page[20:22, 20:22] = 0

        assert np.array_equal(
            despeckle(page, 300, 2.0), despeckle_over_whole_image(page, 300, 2.0)
        )

    def test_ink_touching_every_page_edge_gives_identical_pixels(
        self, bands: int
    ) -> None:
        page = _text_like_page(11, 300, 900, 700)
        page[0, :40] = 0
        page[-1, 200:260] = 0
        page[300:340, 0] = 0
        page[500:520, -1] = 0

        assert np.array_equal(
            despeckle(page, 300, 2.0), despeckle_over_whole_image(page, 300, 2.0)
        )

    def test_specks_that_only_a_second_look_attaches_give_identical_pixels(
        self, bands: int
    ) -> None:
        page = np.full((1200, 400), 255, dtype=np.uint8)
        page[100:600, 200:204] = 0
        for top in range(120, 1100, 9):
            page[top : top + 2, 230 + (top % 7) : 232 + (top % 7)] = 0

        assert np.array_equal(
            despeckle(page, 300, 2.0), despeckle_over_whole_image(page, 300, 2.0)
        )


def test_a_heavy_mark_far_below_a_light_one_attaches_to_it():
    page = np.full((161, 110), 255, dtype=np.uint8)
    page[10, 20:100] = 0
    # The light mark, with a speck above and below that hides its neighbours.
    page[30, 62] = page[31:33, 61:64] = 0
    page[25, 62] = page[37, 62] = 0
    # The heavy mark, within its own reach of the light one but not in its reach.
    page[96:102, 59:66] = 0
    # A mark with nothing near makes the wide windows smaller than the page.
    page[98:101, 106:109] = 0

    result = despeckle(page, 400, 1.0)

    assert np.array_equal(result, despeckle_over_whole_image(page, 400, 1.0))
    assert (result[96:102, 59:66] == 0).all()


def _ink_nodes(labels: np.ndarray) -> module._InkNodes:
    """Page whose ink of label n belongs to node n - 1."""
    binary = np.where(labels > 0, np.uint8(0), np.uint8(255))
    components = ink_components(binary)
    everywhere = slice(0, labels.shape[0]), slice(0, labels.shape[1])
    numbers = np.arange(components.pixels.size)
    node_of_component = np.empty(numbers.size, dtype=np.int32)
    node_of_component[components.spread(numbers, *everywhere)] = labels[labels > 0] - 1
    return module._InkNodes(binary, components, node_of_component)


class TestWindows:
    """A window reports only borders that hold on the whole page."""

    @pytest.mark.parametrize("transposed", [False, True])
    def test_border_claimed_by_ink_outside_the_window_is_left_out(self, transposed):
        # The third mark sits between the other two, just past the window's edge.
        labels = np.zeros((61, 61), dtype=np.int32)
        labels[10, 10], labels[10, 50], labels[14, 30] = 1, 2, 3
        window = (slice(0, 13), slice(0, 61))
        if transposed:
            labels, window = labels.T, window[::-1]

        lo, hi, _ = module._nearest_neighbour_distances(
            _ink_nodes(labels), [window], np.ones(3, dtype=bool), 300.0
        )

        assert list(zip(lo, hi, strict=True)) == []

    def test_border_claimed_by_ink_in_the_row_above_the_window_is_left_out(self):
        labels = np.zeros((40, 40), dtype=np.int32)
        marks = [(3, 4), (3, 9), (4, 1), (4, 7), (7, 3)]
        for label, mark in enumerate(marks, start=1):
            labels[mark] = label
        window = (slice(4, 40), slice(0, 40))

        lo, hi, _ = module._nearest_neighbour_distances(
            _ink_nodes(labels), [window], np.ones(5, dtype=bool), 300.0
        )

        assert (2, 3) not in list(zip(lo, hi, strict=True))


class TestSourcesByLabel:
    """The border search reads each cell's source pixel off its label number."""

    def test_opencv_numbers_zero_pixels_in_row_major_order(self) -> None:
        rng = np.random.default_rng(0)
        image = np.where(rng.random((97, 131)) < 0.3, 0, 255).astype(np.uint8)

        _, labels = cv2.distanceTransformWithLabels(
            image, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )

        zeros = image == 0
        assert np.array_equal(labels[zeros], np.arange(1, zeros.sum() + 1))

    def test_every_label_leads_back_to_its_pixel_and_node(self) -> None:
        rng = np.random.default_rng(1)
        nodes = rng.integers(0, 40, (61, 83)).astype(np.int32)
        nodes[rng.random(nodes.shape) < 0.7] = -1
        nodes[:, 0] = -1  # a column and a row without any source
        nodes[5] = -1
        sources = nodes >= 0
        stretched = np.repeat(np.where(sources, 0, 255).astype(np.uint8), _SCALE, 0)
        _, labels = cv2.distanceTransformWithLabels(
            stretched, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )

        flat, node = module._sources_by_label(nodes[sources], sources, _SCALE)

        rows, cols = np.nonzero(stretched == 0)
        source_labels = labels[rows, cols]
        assert np.array_equal(flat[source_labels], (rows // _SCALE) * 83 + cols)
        assert np.array_equal(node[source_labels], nodes[rows // _SCALE, cols])
        assert flat.size == node.size == source_labels.size + 1


@pytest.fixture(params=[1 << 18, 1 << 10], ids=["one image", "many images"])
def packed_images(request: pytest.FixtureRequest, monkeypatch) -> int:
    """Packed windows in one image, and in images of a few windows each."""
    monkeypatch.setattr(module, "_PACKED_PIXELS", request.param)
    return request.param


def test_every_pair_of_a_packed_look_is_a_border_of_the_whole_image(packed_images):
    """Specks crowd a small page, so that windows hold ink of many marks.

    A window shows less than the page, so it may miss a border or find only a
    longer way across one, but it may not report a border the page lacks.
    """
    rng = np.random.default_rng(0)
    binary = np.full((90, 120), 255, dtype=np.uint8)
    binary[40:50, 30:90] = 0
    binary[rng.integers(0, 90, 260), rng.integers(0, 120, 260)] = 0
    components = ink_components(binary)
    is_mark = (components.boxes[:, 2:] < 6).all(axis=1)
    node_of_component = np.cumsum(is_mark, dtype=np.int32)
    node_of_component[~is_mark] = 0
    page = module._InkNodes(binary, components, node_of_component)
    boxes = components.boxes[is_mark]
    whole_lo, whole_hi, whole_sq = pairs_over_whole_image(page.whole_map(), binary == 0)
    whole = dict(
        zip(
            zip(whole_lo.tolist(), whole_hi.tolist(), strict=True),
            whole_sq.tolist(),
            strict=True,
        )
    )

    (lo, hi, sq_dist), _ = module._packed_pairs(
        page, boxes, np.zeros(len(boxes)), np.arange(1, len(boxes) + 1), 15
    )

    assert lo.size > 100
    pairs = zip(lo.tolist(), hi.tolist(), strict=True)
    for pair, found in zip(pairs, sq_dist.tolist(), strict=True):
        assert whole[pair] <= found


def test_ink_at_exactly_the_attach_distance_counts_as_within_reach():
    """The bar is 6 right and 6 down from the mark: 72 squared, the most allowed.

    The mark lies across two tiles, which gives its packed window the budget.
    """
    page = np.full((80, 60), 255, dtype=np.uint8)
    page[27:33, 0] = 0
    page[38, 6:23] = 0

    result = despeckle(page, 300, 3.0)

    assert np.array_equal(result, despeckle_over_whole_image(page, 300, 3.0))
    assert np.count_nonzero(result == 0) == 23


def test_a_removed_mark_still_claims_ground_for_a_mark_kept_through_it():
    """Mark H and speck Y stand at the left edge; F is kept through X at the right.

    Y makes H a mark with only small neighbours, and the second-pass window
    around H is the one that shows F beside X. H and Y are both removed, and
    only a window on the page is certain of the border between them.
    """
    page = np.full((900, 672), 255, dtype=np.uint8)
    page[200:208, 0:8] = 0
    page[277, 0] = 0
    page[180, 560:660] = 0
    page[195, 602] = page[207, 602] = 0
    page[200, 602] = 0
    page[201:203, 601:604] = 0
    page[266:272, 599:606] = 0
    page[271, 605] = 255
    page[268:271, 646:649] = 0
    # Dotted letters, whose near windows join, so that packed windows cost less.
    for top in range(330, 586, 64):
        for left in range(20, 596, 64):
            page[top : top + 24, left : left + 12] = 0
            page[top - 7 : top - 4, left + 4 : left + 7] = 0

    result = despeckle(page, 400, 1.0)

    assert np.array_equal(result, despeckle_over_whole_image(page, 400, 1.0))
    assert np.count_nonzero(result == 0) == 10842
