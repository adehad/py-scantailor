"""Sort orders and page statuses of the thumbnail list for each stage.

Each stage offers the orders of the original program: Page Split by split type,
Deskew by deviation of the angle, Select Content and Page Layout by size and
deviation, Output by completeness.
"""

import math
from collections.abc import Callable, Sequence

from scantailor.app.ui.thumbnails.deviation import (
    PageValue,
    content_diagonal,
    content_size,
    deskew_angle,
    distances_from_median,
    hard_margins_diagonal,
)
from scantailor.app.ui.thumbnails.model import (
    PageEntry,
    PageOrderOption,
    StatusProvider,
    natural_order,
)
from scantailor.core.models import PageId
from scantailor.core.page_status import PageStatus, PageStatusCheck, RunSetup
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.page_split.layout_type import LayoutType

_AUTO_SPLIT_RANK = 100
"""Rank of a page whose type is still undecided, which puts it after the others."""

_SPLIT_RANK = {
    LayoutType.SINGLE_PAGE_UNCUT: 1,
    LayoutType.PAGE_PLUS_OFFCUT: 2,
    LayoutType.TWO_PAGES: 3,
}
_UNKNOWN_DEVIATION = -1.0


def status_provider(
    check: PageStatusCheck, sequence: StageSequence, run_setup: Callable[[], RunSetup]
) -> StatusProvider:
    """Return the page status check the thumbnail list takes.

    Args:
        check (PageStatusCheck): Remembers the answers.
        sequence (StageSequence): The stages whose settings the check reads.
        run_setup (Callable[[], RunSetup]): Returns what else a run would take now.

    Returns:
        StatusProvider: Takes a stage key, the integer value of a
        :class:`~scantailor.core.stage_sequence.FilterStage` as text; a key that is
        empty names no stage, and nothing is out of date there.
    """

    def at(stage_key: str) -> Callable[[PageId], PageStatus]:
        if not stage_key:
            return lambda _page: PageStatus.UP_TO_DATE
        return check.at(sequence, FilterStage(int(stage_key)), run_setup())

    return at


def stage_orders_provider(
    sequence: StageSequence,
) -> Callable[[str], list[PageOrderOption]]:
    """Return the sort option provider the thumbnail list takes.

    Args:
        sequence (StageSequence): The stages whose settings the orders read.

    Returns:
        Callable[[str], list[PageOrderOption]]: Takes a stage key, the integer
        value of a :class:`~scantailor.core.stage_sequence.FilterStage` as text.
    """

    def options(stage_key: str) -> list[PageOrderOption]:
        return stage_page_orders(sequence, FilterStage(int(stage_key)))

    return options


def stage_page_orders(
    sequence: StageSequence, stage: FilterStage
) -> list[PageOrderOption]:
    """Return the sort options a stage offers, the natural order first.

    Args:
        sequence (StageSequence): The stages whose settings the orders read.
        stage (FilterStage): The stage shown.

    Returns:
        list[PageOrderOption]: The options; empty for Fix Orientation, which
        has none.
    """
    match stage:
        case FilterStage.FIX_ORIENTATION:
            return []
        case FilterStage.PAGE_SPLIT:
            return [natural_order(), _order_by_split_type(sequence)]
        case FilterStage.DESKEW:
            return [
                natural_order(),
                _order_by_deviation(sequence, deskew_angle),
            ]
        case FilterStage.SELECT_CONTENT:
            return [
                natural_order(),
                *_size_orders(sequence, content_size),
                _order_by_deviation(sequence, content_diagonal, unknown_deviates=True),
            ]
        case FilterStage.PAGE_LAYOUT:
            return [
                natural_order(),
                *_size_orders(sequence, _layout_size),
                _order_by_deviation(sequence, hard_margins_diagonal),
            ]
        case FilterStage.OUTPUT:
            return [natural_order(), _order_by_completeness()]
    return [natural_order()]


def _order_by_completeness() -> PageOrderOption:
    return PageOrderOption("Order by completeness", lambda entry: entry.status)


def _order_by_split_type(sequence: StageSequence) -> PageOrderOption:
    # Pages of one type are told apart by position, so reversing reverses them too.
    def rank(entry: PageEntry) -> tuple[bool, int, int]:
        if entry.incomplete:
            return True, 0, entry.position
        params = sequence.page_split_filter.get_params(entry.page)
        layout = params.page_layout
        layout_type = (
            layout.to_layout_type() if layout is not None else params.layout_type
        )
        return False, _SPLIT_RANK.get(layout_type, _AUTO_SPLIT_RANK), entry.position

    return PageOrderOption("Order by split type", rank)


def _size_orders(
    sequence: StageSequence,
    size: Callable[[StageSequence, PageId], tuple[float, float] | None],
) -> list[PageOrderOption]:
    def by(axis: int) -> Callable[[PageEntry], tuple[bool, float]]:
        def key(entry: PageEntry) -> tuple[bool, float]:
            known = None if entry.incomplete else size(sequence, entry.page)
            # Unknown sizes go to the back.
            return (True, 0.0) if known is None else (False, known[axis])

        return key

    return [
        PageOrderOption("Order by increasing width", by(0)),
        PageOrderOption("Order by increasing height", by(1)),
    ]


def _order_by_deviation(
    sequence: StageSequence,
    value: PageValue,
    unknown_deviates: bool = False,
) -> PageOrderOption:
    """Order pages by their distance from the median, the largest first.

    The distance is the one the deviation marks use, so marked pages come
    first. Pages without a value come first when the stage marks them, and
    last otherwise; incomplete pages go to the back.
    """
    deviations: dict[PageId, float] = {}
    unknown = math.inf if unknown_deviates else _UNKNOWN_DEVIATION

    def prepare(entries: Sequence[PageEntry]) -> None:
        values = {
            entry.page: value(sequence, entry.page)
            for entry in entries
            if not entry.incomplete
        }
        deviations.clear()
        for page, distance in distances_from_median(values).items():
            deviations[page] = unknown if math.isnan(distance) else distance

    def key(entry: PageEntry) -> tuple[bool, float]:
        deviation = deviations.get(entry.page, _UNKNOWN_DEVIATION)
        return entry.incomplete, -deviation

    return PageOrderOption("Order by decreasing deviation", key, prepare)


def _layout_size(sequence: StageSequence, page: PageId) -> tuple[float, float] | None:
    params = sequence.page_layout_filter.get_params(page)
    if params.content_size_mm.is_empty():
        return None
    margins = params.hard_margins_mm
    return (
        params.content_size_mm.width_mm + margins.left + margins.right,
        params.content_size_mm.height_mm + margins.top + margins.bottom,
    )
