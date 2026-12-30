"""Sort orders of each stage, the sort direction and the marks on the thumbnails."""

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QStyleOptionViewItem, QWidget
from pytestqt.qtbot import QtBot

from scantailor.app.ui.thumbnails import PictureSize, ThumbnailListWidget
from scantailor.app.ui.thumbnails.model import _PAGES_PER_TURN, StatusRole
from scantailor.app.ui.thumbnails.stage_orders import (
    stage_page_orders,
)
from scantailor.app.ui.thumbnails.widget import ThumbnailDelegate
from scantailor.core.models import ImageId, PageId
from scantailor.core.page_status import PageStatus, RunSetup
from scantailor.core.project import ImageMetadata, Project
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.deskew.params import Params as DeskewParams
from scantailor.filters.page_layout.params import ContentSize
from scantailor.filters.page_split.layout_type import LayoutType
from scantailor.filters.page_split.page_layout import PageLayout
from scantailor.filters.page_split.params import Params as SplitParams
from scantailor.filters.select_content.content_box import PhysicalSize
from scantailor.filters.select_content.params import Params as ContentParams
from tests.ui.conftest import finish_checks, flush_events
from tests.ui.hosting import show_in_host

COUNT = 5


def _renderer(page: PageId, stage: str, _size: PictureSize) -> QImage:
    image = QImage(40, 60, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    return image


@pytest.fixture
def project() -> Project:
    project = Project()
    for number in range(COUNT):
        project.add_image(
            ImageId(file_path=Path(f"page_{number}.png")),
            ImageMetadata(width=500, height=700),
        )
    return project


@pytest.fixture
def sequence() -> StageSequence:
    return StageSequence()


@pytest.fixture
def pages(project: Project) -> list[PageId]:
    return project.get_pages()


def _names(sequence: StageSequence, stage: FilterStage) -> list[str]:
    return [order.name for order in stage_page_orders(sequence, stage)]


def _status_in(
    statuses: Mapping[PageId, PageStatus],
) -> Callable[[PageId], PageStatus]:
    return lambda page: statuses.get(page, PageStatus.UP_TO_DATE)


def _widget(
    qtbot: QtBot,
    host: QWidget,
    project: Project,
    sequence: StageSequence,
    stage: FilterStage,
    statuses: Mapping[PageId, PageStatus] | None = None,
) -> ThumbnailListWidget:
    """Show a project's pages at a stage.

    Args:
        qtbot (QtBot): Waits for the window.
        host (QWidget): Parent of the list.
        project (Project): The project.
        sequence (StageSequence): The stages whose settings the orders read.
        stage (FilterStage): The stage shown.
        statuses (Mapping[PageId, PageStatus] | None): Statuses to show in place of the
            ones the settings give; pages that are not in it are up to date.
    """
    widget = ThumbnailListWidget(_renderer, project, stage=str(int(stage)), parent=host)
    widget.bind_stage_sequence(sequence, RunSetup)
    widget.set_status_provider(lambda _stage: _status_in(statuses or {}))
    show_in_host(qtbot, widget, 240, 700)
    finish_checks(widget.model)
    return widget


class TestOptionsOfEachStage:
    def test_fix_orientation_offers_no_order(self, sequence):
        assert _names(sequence, FilterStage.FIX_ORIENTATION) == []

    def test_page_split_orders_by_split_type(self, sequence):
        assert _names(sequence, FilterStage.PAGE_SPLIT) == [
            "Natural order",
            "Order by split type",
        ]

    def test_deskew_orders_by_deviation(self, sequence):
        assert _names(sequence, FilterStage.DESKEW) == [
            "Natural order",
            "Order by decreasing deviation",
        ]

    @pytest.mark.parametrize(
        "stage", [FilterStage.SELECT_CONTENT, FilterStage.PAGE_LAYOUT]
    )
    def test_select_content_and_page_layout_order_by_size_and_deviation(
        self, sequence, stage
    ):
        assert _names(sequence, stage) == [
            "Natural order",
            "Order by increasing width",
            "Order by increasing height",
            "Order by decreasing deviation",
        ]

    def test_output_orders_by_completeness(self, sequence):
        assert _names(sequence, FilterStage.OUTPUT) == [
            "Natural order",
            "Order by completeness",
        ]


class TestDeviationOrder:
    def test_pages_furthest_from_the_median_angle_come_first(
        self, qtbot, host, project, sequence, pages
    ):
        angles = [0.0, 5.0, 0.5, -4.0, 0.0]
        for page, angle in zip(pages, angles):
            sequence.deskew_filter.settings.set_params(
                page, DeskewParams(deskew_angle_deg=angle)
            )
        widget = _widget(qtbot, host, project, sequence, FilterStage.DESKEW)

        widget.set_order(1)

        median = sorted(angles)[len(angles) // 2]
        deviations = {page: abs(a - median) for page, a in zip(pages, angles)}
        expected = sorted(pages, key=lambda page: -deviations[page])
        assert widget.pages() == expected

    def test_pages_without_a_result_go_last(
        self, qtbot, host, project, sequence, pages
    ):
        for page, angle in zip(pages[:3], (0.0, 6.0, 1.0)):
            sequence.deskew_filter.settings.set_params(
                page, DeskewParams(deskew_angle_deg=angle)
            )
        widget = _widget(qtbot, host, project, sequence, FilterStage.DESKEW)

        widget.set_order(1)

        assert widget.pages()[-2:] == pages[3:]
        assert widget.pages()[0] == pages[1]

    def test_ties_keep_the_natural_order(self, qtbot, host, project, sequence, pages):
        for page in pages:
            sequence.deskew_filter.settings.set_params(
                page, DeskewParams(deskew_angle_deg=1.0)
            )
        widget = _widget(qtbot, host, project, sequence, FilterStage.DESKEW)

        widget.set_order(1)

        assert widget.pages() == pages


class TestSplitTypeOrder:
    def test_pages_are_grouped_by_type_with_undecided_ones_after(
        self, qtbot, host, project, sequence, pages
    ):
        types = [
            LayoutType.TWO_PAGES,
            LayoutType.SINGLE_PAGE_UNCUT,
            LayoutType.AUTO_LAYOUT_TYPE,
            LayoutType.PAGE_PLUS_OFFCUT,
            LayoutType.SINGLE_PAGE_UNCUT,
        ]
        for page, layout_type in zip(pages, types):
            sequence.page_split_filter.set_params(
                page, SplitParams(layout_type=layout_type)
            )
        widget = _widget(qtbot, host, project, sequence, FilterStage.PAGE_SPLIT)

        widget.set_order(1)

        assert widget.pages() == [pages[1], pages[4], pages[3], pages[0], pages[2]]

    def test_reversing_a_split_type_order_reverses_pages_of_one_type_too(
        self, qtbot, host, project, sequence, pages
    ):
        for page in pages:
            sequence.page_split_filter.set_params(
                page, SplitParams(layout_type=LayoutType.SINGLE_PAGE_UNCUT)
            )
        widget = _widget(qtbot, host, project, sequence, FilterStage.PAGE_SPLIT)
        widget.set_order(1)

        widget.set_sort_reversed(True)

        assert widget.pages() == list(reversed(pages))

    def test_the_type_of_the_layout_wins_over_the_requested_one(
        self, qtbot, host, project, sequence, pages
    ):
        spread = PageLayout.two_pages(500, 700, 250)
        sequence.page_split_filter.set_params(
            pages[0],
            SplitParams(layout_type=LayoutType.AUTO_LAYOUT_TYPE, page_layout=spread),
        )
        sequence.page_split_filter.set_params(
            pages[1], SplitParams(layout_type=LayoutType.SINGLE_PAGE_UNCUT)
        )
        widget = _widget(qtbot, host, project, sequence, FilterStage.PAGE_SPLIT)

        widget.set_order(1)

        assert widget.pages()[:2] == [pages[1], pages[0]]


class TestSizeOrders:
    def test_select_content_pages_are_ordered_by_content_width_then_height(
        self, qtbot, host, project, sequence, pages
    ):
        sizes = [(120, 90), (80, 200), (100, 50), (80, 150), (90, 10)]
        for page, (width, height) in zip(pages, sizes):
            sequence.select_content_filter.set_params(
                page,
                ContentParams(
                    content_size_mm=PhysicalSize(width_mm=width, height_mm=height)
                ),
            )
        widget = _widget(qtbot, host, project, sequence, FilterStage.SELECT_CONTENT)

        widget.set_order(1)
        by_width = widget.pages()
        widget.set_order(2)
        by_height = widget.pages()

        assert by_width == [pages[1], pages[3], pages[4], pages[2], pages[0]]
        assert by_height == [pages[4], pages[2], pages[0], pages[3], pages[1]]

    def test_a_page_without_a_size_goes_last(
        self, qtbot, host, project, sequence, pages
    ):
        for page, width in zip(pages[1:], (30.0, 20.0, 10.0, 40.0)):
            sequence.select_content_filter.set_params(
                page,
                ContentParams(
                    content_size_mm=PhysicalSize(width_mm=width, height_mm=10)
                ),
            )
        widget = _widget(qtbot, host, project, sequence, FilterStage.SELECT_CONTENT)

        widget.set_order(1)

        assert widget.pages()[-1] == pages[0]

    def test_page_layout_adds_the_hard_margins_to_the_content_size(
        self, qtbot, host, project, sequence, pages
    ):
        from scantailor.core.models import Margins

        widths = [100.0, 100.0, 100.0, 100.0, 100.0]
        lefts = [30, 10, 20, 0, 5]
        for page, width, left in zip(pages, widths, lefts):
            params = sequence.page_layout_filter.get_params(page)
            params = params.model_copy(
                update={
                    "content_size_mm": ContentSize(width_mm=width, height_mm=100),
                    "hard_margins_mm": Margins(left=left, right=0, top=0, bottom=0),
                }
            )
            sequence.page_layout_filter.set_params(page, params)
        widget = _widget(qtbot, host, project, sequence, FilterStage.PAGE_LAYOUT)

        widget.set_order(1)

        assert widget.pages() == [pages[3], pages[4], pages[1], pages[2], pages[0]]


class TestPageStatuses:
    def test_a_status_that_changes_is_shown_and_told_to_the_view(
        self, qtbot, host, project, sequence, pages
    ):
        statuses = {pages[1]: PageStatus.MISSING}
        widget = _widget(qtbot, host, project, sequence, FilterStage.DESKEW, statuses)
        model = widget.model
        index = model.index(model.row_of(pages[1]))
        told = []
        model.dataChanged.connect(lambda first, _last, roles: told.append(roles))
        shown = [index.data(StatusRole), index.data(Qt.ItemDataRole.ToolTipRole)]

        statuses[pages[1]] = PageStatus.OUT_OF_DATE
        widget.refresh_marks()
        finish_checks(model)

        assert shown[0] == PageStatus.MISSING
        assert "Not processed yet" in shown[1]
        assert index.data(StatusRole) == PageStatus.OUT_OF_DATE
        assert "Out of date" in index.data(Qt.ItemDataRole.ToolTipRole)
        assert Qt.ItemDataRole.AccessibleTextRole in [
            role for roles in told for role in roles
        ]

    def test_a_screen_reader_gets_the_name_of_the_page_and_its_mark(
        self, qtbot, host, project, sequence, pages
    ):
        statuses = {pages[1]: PageStatus.OUT_OF_DATE}
        widget = _widget(qtbot, host, project, sequence, FilterStage.DESKEW, statuses)

        role = Qt.ItemDataRole
        plain, marked = (
            [
                widget.model.index(row).data(part)
                for part in (role.AccessibleTextRole, role.AccessibleDescriptionRole)
            ]
            for row in (0, 1)
        )

        assert plain == ["page_0.png", None]
        assert marked[0] == "page_1.png, out of date"
        assert "Launch batch processing" in marked[1]

    def test_completeness_puts_missing_pages_last_and_out_of_date_ones_before_them(
        self, qtbot, host, project, sequence, pages
    ):
        statuses = {
            pages[0]: PageStatus.MISSING,
            pages[1]: PageStatus.OUT_OF_DATE,
            pages[3]: PageStatus.MISSING,
        }
        widget = _widget(qtbot, host, project, sequence, FilterStage.OUTPUT, statuses)

        widget.set_order(1)

        assert widget.pages() == [pages[i] for i in (2, 4, 1, 0, 3)]

    def test_a_finished_thumbnail_shows_what_its_render_stored_without_moving_rows(
        self, qtbot, host, project, sequence, pages
    ):
        statuses = dict.fromkeys(pages, PageStatus.MISSING)
        widget = _widget(qtbot, host, project, sequence, FilterStage.OUTPUT, statuses)
        widget.set_order(1)
        model = widget.model
        assert model.wait_for_idle()
        qtbot.waitUntil(lambda: not model._in_flight)

        del statuses[pages[3]]
        model.cache.clear()
        index = model.index(3)
        index.data(Qt.ItemDataRole.DecorationRole)

        qtbot.waitUntil(lambda: index.data(StatusRole) == PageStatus.UP_TO_DATE)
        assert widget.pages() == pages

    def test_a_row_that_moves_keeps_its_selection(
        self, qtbot, host, project, sequence, pages
    ):
        statuses = dict.fromkeys(pages, PageStatus.MISSING)
        widget = _widget(qtbot, host, project, sequence, FilterStage.OUTPUT, statuses)
        widget.set_order(1)
        widget.set_current_page(pages[3])
        widget.select_pages([pages[3]])

        del statuses[pages[3]]
        widget.invalidate(pages[3])

        assert widget.current_page() == pages[3]
        assert widget.selected_pages() == [pages[3]]
        assert widget.model.row_of(pages[3]) == 0


class TestChecksInTurns:
    """A long book is checked a few pages at a time, so that the window stays usable."""

    @pytest.fixture
    def asked(self) -> list[PageId]:
        """Pages whose status was asked for, in that order."""
        return []

    @pytest.fixture
    def statuses(self) -> dict[PageId, PageStatus]:
        """What the check answers."""
        return {}

    @pytest.fixture
    def widget(self, qtbot, host, project, asked, statuses) -> ThumbnailListWidget:
        """A list of 40 pages, checked once and sorted by completeness."""
        for number in range(COUNT, 40):
            project.add_image(
                ImageId(file_path=Path(f"page_{number}.png")),
                ImageMetadata(width=500, height=700),
            )
        widget = ThumbnailListWidget(_renderer, project, stage="5", parent=host)
        widget.bind_stage_sequence(StageSequence(), RunSetup)

        def status_of(page: PageId) -> PageStatus:
            asked.append(page)
            return statuses.get(page, PageStatus.UP_TO_DATE)

        widget.set_status_provider(lambda _stage: status_of)
        widget.set_order(1)
        show_in_host(qtbot, widget, 240, 700)
        self._finish_renders(widget, asked)
        return widget

    @staticmethod
    def _finish_renders(widget: ThumbnailListWidget, asked: list[PageId]) -> None:
        """Wait until no thumbnail is left that asks about its page as it finishes."""
        flush_events()
        while widget.model._in_flight:
            assert widget.model.wait_for_idle()
            flush_events()
        finish_checks(widget.model)
        asked.clear()

    def test_each_turn_checks_a_few_pages_and_those_on_screen_come_first(
        self, widget, asked
    ):
        widget.view.scrollTo(widget.model.index(20))
        self._finish_renders(widget, asked)
        turns = []
        widget.model._next_turn.timeout.connect(lambda: turns.append(len(asked)))
        on_screen = [widget.pages()[row] for row in widget.model.rows_in_view()]
        assert widget.pages()[20] in on_screen
        assert len(on_screen) < 10

        widget.refresh_marks()

        assert asked == []
        finish_checks(widget.model)
        assert max(np.diff([0, *turns])) == _PAGES_PER_TURN
        assert asked[: len(on_screen)] == on_screen
        assert sorted(asked, key=widget.pages().index) == widget.pages()

    def test_marks_stay_until_their_turn_and_rows_move_once_at_the_end(
        self, widget, statuses
    ):
        model, pages = widget.model, widget.pages()
        moves = []
        model.layoutChanged.connect(lambda: moves.append(model.is_checking))
        statuses |= dict.fromkeys(pages[:20], PageStatus.MISSING)

        widget.refresh_marks()
        model._check_some_pages()
        shown = [model.index(row).data(StatusRole) for row in range(len(pages))]
        order = widget.pages()
        finish_checks(model)

        assert shown.count(PageStatus.MISSING) == _PAGES_PER_TURN
        assert order == pages
        assert moves == [False]
        assert widget.pages() == pages[20:] + pages[:20]

    def test_a_new_question_replaces_the_one_under_way(self, widget, asked):
        widget.refresh_marks()
        widget.model._check_some_pages()
        asked.clear()

        widget.refresh_marks()
        widget.refresh_marks()
        finish_checks(widget.model)

        assert len(asked) == len(widget.pages())

    def test_an_edited_page_is_checked_at_once_and_only_once(
        self, widget, asked, statuses
    ):
        last = widget.pages()[-1]
        statuses[last] = PageStatus.OUT_OF_DATE

        widget.refresh_marks()
        widget.model.refresh(last)

        assert asked == [last]
        row = widget.model.index(widget.model.row_of(last))
        assert row.data(StatusRole) == PageStatus.OUT_OF_DATE
        finish_checks(widget.model)
        assert asked.count(last) == 1

    def test_the_same_pages_keep_their_marks_when_the_project_is_put_back(
        self, widget, project, statuses
    ):
        statuses |= dict.fromkeys(widget.pages(), PageStatus.MISSING)
        widget.refresh_marks()
        finish_checks(widget.model)

        widget.set_project(project.model_copy())

        assert widget.model.is_checking
        assert widget.model.index(0).data(StatusRole) == PageStatus.MISSING

    def test_closing_the_project_ends_the_check(self, widget, asked):
        widget.refresh_marks()

        widget.set_project(None)
        flush_events()

        assert not widget.model.is_checking
        assert asked == []


class TestMarker:
    @staticmethod
    def _cell(widget: ThumbnailListWidget, page: PageId) -> QImage:
        delegate = widget.view.itemDelegate()
        assert isinstance(delegate, ThumbnailDelegate)
        size = delegate.cell_size()
        image = QImage(size, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.white)
        option = QStyleOptionViewItem()
        option.rect = QRect(0, 0, size.width(), size.height())
        option.palette = widget.palette()
        painter = QPainter(image)
        delegate.paint(painter, option, widget.model.index(widget.model.row_of(page)))
        painter.end()
        return image

    @staticmethod
    def _inked(image: QImage) -> int:
        """Return how many pixels are coloured rather than grey."""
        rgba = image.convertToFormat(QImage.Format.Format_RGBA8888)
        pixels = np.frombuffer(rgba.constBits(), np.uint8).reshape(-1, 4)[:, :3]
        return int((np.ptp(pixels.astype(int), axis=1) > 40).sum())

    def test_missing_and_out_of_date_pages_have_marks_of_their_own(
        self, qtbot, host, project, sequence, pages
    ):
        statuses = {pages[1]: PageStatus.MISSING, pages[2]: PageStatus.OUT_OF_DATE}
        widget = _widget(qtbot, host, project, sequence, FilterStage.DESKEW, statuses)
        for page in pages:
            widget.model.index(widget.model.row_of(page)).data(
                Qt.ItemDataRole.DecorationRole
            )
        qtbot.waitUntil(
            lambda: all(
                widget.model.index(row).data(Qt.ItemDataRole.DecorationRole)
                for row in range(COUNT)
            )
        )

        plain, missing, out_of_date = (self._cell(widget, page) for page in pages[:3])

        assert self._inked(plain) == 0
        assert self._inked(missing) > 50
        assert self._inked(out_of_date) > 50
        assert missing != out_of_date

    def test_the_mark_is_drawn_over_a_placeholder_too(
        self, qtbot, host, project, sequence, pages
    ):
        widget = ThumbnailListWidget(
            _renderer,
            project,
            stage=str(int(FilterStage.DESKEW)),
            parent=host,
        )
        widget.bind_stage_sequence(sequence, RunSetup)
        finish_checks(widget.model)

        image = self._cell(widget, pages[1])

        assert self._inked(image) > 50


class TestDirection:
    def test_reversing_flips_the_natural_order(
        self, qtbot, host, project, sequence, pages
    ):
        widget = _widget(qtbot, host, project, sequence, FilterStage.OUTPUT)

        widget.set_sort_reversed(True)

        assert widget.pages() == list(reversed(pages))
        assert widget.sort_reversed

    def test_reversing_flips_the_chosen_order(
        self, qtbot, host, project, sequence, pages
    ):
        for page, angle in zip(pages, (0.0, 5.0, 0.5, -4.5, 2.0)):
            sequence.deskew_filter.settings.set_params(
                page, DeskewParams(deskew_angle_deg=angle)
            )
        widget = _widget(qtbot, host, project, sequence, FilterStage.DESKEW)
        widget.set_order(1)
        forward = widget.pages()

        widget.set_sort_reversed(True)

        assert widget.pages() == list(reversed(forward))

    def test_ties_stay_in_natural_order_when_reversed(
        self, qtbot, host, project, sequence, pages
    ):
        for page in pages:
            sequence.deskew_filter.settings.set_params(
                page, DeskewParams(deskew_angle_deg=1.0)
            )
        widget = _widget(qtbot, host, project, sequence, FilterStage.DESKEW)
        widget.set_order(1)

        widget.set_sort_reversed(True)

        assert widget.pages() == pages

    def test_reversing_back_restores_the_order(
        self, qtbot, host, project, sequence, pages
    ):
        widget = _widget(qtbot, host, project, sequence, FilterStage.OUTPUT)

        widget.set_sort_reversed(True)
        widget.set_sort_reversed(False)

        assert widget.pages() == pages

    def test_the_selection_survives_reversing(
        self, qtbot, host, project, sequence, pages
    ):
        widget = _widget(qtbot, host, project, sequence, FilterStage.OUTPUT)
        widget.set_current_page(pages[1])
        widget.select_pages([pages[1], pages[2]])

        widget.set_sort_reversed(True)

        assert widget.current_page() == pages[1]
        assert set(widget.selected_pages()) == {pages[1], pages[2]}

    def test_pausing_the_sorting_shows_the_natural_order_whatever_the_direction(
        self, qtbot, host, project, sequence, pages
    ):
        widget = _widget(qtbot, host, project, sequence, FilterStage.OUTPUT)
        widget.set_sort_reversed(True)

        widget.set_sorting_paused(True)

        assert widget.pages() == list(reversed(pages))


class TestStageSwitch:
    def test_switching_the_stage_offers_that_stages_options(
        self, qtbot, host, project, sequence
    ):
        widget = _widget(qtbot, host, project, sequence, FilterStage.OUTPUT)
        assert widget.order_names() == ["Natural order", "Order by completeness"]

        with qtbot.waitSignal(widget.orders_changed):
            widget.set_stage(str(int(FilterStage.PAGE_SPLIT)))

        assert widget.order_names() == ["Natural order", "Order by split type"]
        assert widget.order_combo.count() == 2

    def test_a_stage_without_options_leaves_an_empty_combo(
        self, qtbot, host, project, sequence
    ):
        widget = _widget(qtbot, host, project, sequence, FilterStage.OUTPUT)

        widget.set_stage(str(int(FilterStage.FIX_ORIENTATION)))

        assert widget.order_names() == []
        assert widget.order_combo.count() == 0

    def test_a_new_stage_starts_with_its_first_order(
        self, qtbot, host, project, sequence, pages
    ):
        widget = _widget(qtbot, host, project, sequence, FilterStage.OUTPUT)
        widget.set_order(1)

        widget.set_stage(str(int(FilterStage.DESKEW)))

        assert widget.order_combo.currentIndex() == 0
        assert widget.pages() == pages

    def test_the_marks_follow_the_stage(self, qtbot, host, project, sequence, pages):
        split = SplitParams(layout_type=LayoutType.SINGLE_PAGE_UNCUT)
        sequence.page_split_filter.set_params(pages[0], split)
        widget = ThumbnailListWidget(_renderer, project, stage="0", parent=host)
        widget.bind_stage_sequence(sequence, RunSetup)
        finish_checks(widget.model)
        statuses = [widget.model.index(row).data(StatusRole) for row in range(2)]

        widget.set_stage(str(int(FilterStage.PAGE_SPLIT)))
        finish_checks(widget.model)

        assert statuses == [PageStatus.UP_TO_DATE] * 2
        assert widget.model.index(1).data(StatusRole) == PageStatus.MISSING

    def test_the_answers_for_pages_that_left_are_forgotten(
        self, qtbot, host, project, sequence
    ):
        widget = ThumbnailListWidget(_renderer, project, stage="1", parent=host)
        widget.bind_stage_sequence(sequence, RunSetup)
        finish_checks(widget.model)
        assert len(widget._status_check._answers) == COUNT

        widget.set_project(None)

        assert widget._status_check._answers == {}

    def test_without_a_sequence_the_built_in_orders_stay(self, qtbot, host, project):
        widget = ThumbnailListWidget(_renderer, project, stage="1", parent=host)

        assert widget.order_names() == [
            "Natural order",
            "Order by increasing width",
            "Order by increasing height",
        ]
        widget.set_stage("2")
        assert widget.order_names()[0] == "Natural order"
        assert len(widget.order_names()) == 3


class TestOrderRememberedPerStage:
    def test_coming_back_to_a_stage_restores_its_chosen_order(
        self, qtbot, host, project, sequence
    ):
        widget = _widget(qtbot, host, project, sequence, FilterStage.SELECT_CONTENT)
        widget.set_order(2)

        widget.set_stage(str(int(FilterStage.DESKEW)))
        widget.set_stage(str(int(FilterStage.SELECT_CONTENT)))

        assert widget.order_combo.currentIndex() == 2

    def test_each_stage_keeps_its_own_choice(self, qtbot, host, project, sequence):
        widget = _widget(qtbot, host, project, sequence, FilterStage.SELECT_CONTENT)
        widget.set_order(2)

        widget.set_stage(str(int(FilterStage.PAGE_LAYOUT)))
        assert widget.order_combo.currentIndex() == 0
        widget.set_order(1)
        widget.set_stage(str(int(FilterStage.SELECT_CONTENT)))
        assert widget.order_combo.currentIndex() == 2
        widget.set_stage(str(int(FilterStage.PAGE_LAYOUT)))
        assert widget.order_combo.currentIndex() == 1

    def test_the_restored_order_sorts_the_pages(
        self, qtbot, host, project, sequence, pages
    ):
        for page, angle in zip(pages, (0.0, 5.0, 0.5, -4.5, 2.0), strict=True):
            sequence.deskew_filter.settings.set_params(
                page, DeskewParams(deskew_angle_deg=angle)
            )
        widget = _widget(qtbot, host, project, sequence, FilterStage.DESKEW)
        widget.set_order(1)
        sorted_pages = widget.pages()

        widget.set_stage(str(int(FilterStage.OUTPUT)))
        widget.set_stage(str(int(FilterStage.DESKEW)))

        assert widget.pages() == sorted_pages
        assert sorted_pages != pages

    def test_a_new_stage_sequence_starts_every_stage_on_its_first_order(
        self, qtbot, host, project, sequence
    ):
        widget = _widget(qtbot, host, project, sequence, FilterStage.SELECT_CONTENT)
        widget.set_order(2)

        widget.bind_stage_sequence(StageSequence(), RunSetup)
        widget.set_stage(str(int(FilterStage.DESKEW)))
        widget.set_stage(str(int(FilterStage.SELECT_CONTENT)))

        assert widget.order_combo.currentIndex() == 0
