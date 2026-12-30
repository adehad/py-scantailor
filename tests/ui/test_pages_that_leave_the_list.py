"""A render that ends late stores no size that a change of the pages cleared."""

import pytest

from scantailor.app.ui.MainWindow import MainWindowManager
from scantailor.core.models import Margins, OrthogonalRotation, PageId
from scantailor.core.stage_sequence import FilterStage
from scantailor.filters.page_layout.params import ContentSize
from scantailor.filters.page_layout.params import Params as MarginsParams
from scantailor.filters.page_split.layout_type import LayoutType
from tests.ui.conftest import PAGE_HEIGHT, PAGE_WIDTH, settle


def _remove(window: MainWindowManager, page: PageId) -> None:
    window.remove_pages_prompt = lambda _count, _parent: False
    window.remove_pages([page])


def _split(window: MainWindowManager, page: PageId) -> None:
    window.stages.page_split_filter.set_manual_split(
        page, 300.0, PAGE_WIDTH, PAGE_HEIGHT
    )


def _find_two_pages(window: MainWindowManager, page: PageId) -> None:
    _split(window, page)
    window._adopt_stored_page_counts([page.image_id])


def _choose_two_pages(window: MainWindowManager, page: PageId) -> None:
    _split(window, page)
    window._on_page_count_requested(page.image_id, 2)


def _apply_two_pages(window: MainWindowManager, page: PageId) -> None:
    window.apply_to_pages(
        FilterStage.PAGE_SPLIT, [page], layout_type=LayoutType.TWO_PAGES
    )


def _turn_into_a_spread(window: MainWindowManager, page: PageId) -> None:
    window.stages.fix_orientation_filter.settings.apply_rotation(
        page.image_id, OrthogonalRotation(degrees=90)
    )
    window._propagate_between_stages(
        FilterStage.FIX_ORIENTATION, FilterStage.PAGE_LAYOUT
    )


@pytest.mark.parametrize("worker", ["page view", "thumbnails"])
@pytest.mark.parametrize(
    "leave",
    [
        _remove,
        _find_two_pages,
        _choose_two_pages,
        _apply_two_pages,
        _turn_into_a_spread,
    ],
)
def test_a_render_that_ends_after_its_page_left_stores_no_size(
    project_window, hold_measuring, worker, leave
):
    """The render is held where it stores the size, until the window waits for it."""
    window = project_window
    window._select_stage_row(int(FilterStage.PAGE_LAYOUT))
    settle(window)
    page = window.current_page
    layout = window.stages.page_layout_filter.settings
    layout.set_params(page, MarginsParams(hard_margins_mm=Margins.uniform(7)))
    hold_measuring(window, worker)

    leave(window, page)
    settle(window)

    assert page not in window.pages()
    assert layout.get_params(page).content_size_mm == ContentSize()


def test_a_render_that_ends_after_automatic_margins_were_copied_stores_no_size(
    project_window, hold_measuring
):
    window = project_window
    window._select_stage_row(int(FilterStage.PAGE_LAYOUT))
    settle(window)
    target, source = window.pages()[:2]
    layout = window.stages.page_layout_filter.settings
    layout.set_params(source, layout.get_params(source).with_auto_margins())
    layout.set_params(target, MarginsParams(hard_margins_mm=Margins.uniform(7)))
    hold_measuring(window, "thumbnails")
    window._current_page = source

    window.apply_to_pages(FilterStage.PAGE_LAYOUT, [target])
    window.thumbnails.model.wait_for_idle()

    assert layout.get_params(target).content_size_mm == ContentSize()
    settle(window)


def test_the_page_on_screen_is_rendered_again_after_another_one_is_removed(
    qtbot, project_window, hold_measuring
):
    window = project_window
    window._select_stage_row(int(FilterStage.PAGE_LAYOUT))
    settle(window)
    shown, other = window.pages()[:2]
    hold_measuring(window, "page view")

    with qtbot.waitSignal(window.renderer.render_done) as rendered:
        _remove(window, other)
    settle(window)

    assert rendered.args[0] == window.current_page == shown
