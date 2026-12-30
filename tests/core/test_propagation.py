"""Page selection, propagators and "Apply to..." copying."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from scantailor.core import propagation
from scantailor.core.models import (
    Dpi,
    ImageId,
    Margins,
    OrthogonalRotation,
    PageId,
    SubPage,
)
from scantailor.core.pipeline import PipelineOptions, process_page
from scantailor.core.project import ImageMetadata, Project
from scantailor.core.propagation import (
    ApplyScope,
    adopt_requested_page_counts,
    adopt_stored_page_counts,
    advise_logical_page_count,
    apply_alignment,
    apply_deskew,
    apply_margins,
    apply_orientation,
    apply_output,
    apply_select_content,
    pages_after_split,
    propagate_content_boxes,
    propagate_page_orientations,
    select_pages,
)
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.deskew.dependencies import Dependencies as DeskewDependencies
from scantailor.filters.deskew.params import Params as DeskewParams
from scantailor.filters.fix_orientation.image_trim import ImageTrim
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.output.params import ApplyGroup
from scantailor.filters.output.params import Params as OutputParams
from scantailor.filters.page_layout.alignment import (
    Alignment,
    HorizontalAlignment,
    VerticalAlignment,
)
from scantailor.filters.page_layout.params import ContentRect, ContentSize
from scantailor.filters.page_layout.params import Params as LayoutParams
from scantailor.filters.page_layout.settings import Settings as LayoutSettings
from scantailor.filters.page_split.dependencies import (
    Dependencies as SplitDependencies,
)
from scantailor.filters.page_split.layout_type import LayoutType
from scantailor.filters.page_split.page_layout import PageLayout
from scantailor.filters.page_split.params import Params as SplitParams
from scantailor.filters.select_content.content_box import ContentBox, PageBox
from scantailor.filters.select_content.dependencies import (
    Dependencies as SelectContentDependencies,
)
from scantailor.filters.select_content.drawn_box import DrawnBox
from scantailor.filters.select_content.params import Params as SelectContentParams

DPI = Dpi.uniform(300)


def _page(name: str, sub: SubPage = SubPage.SINGLE_PAGE) -> PageId:
    return PageId(image_id=ImageId(file_path=Path(f"/scans/{name}.png")), sub_page=sub)


def _cropped_at(left: float) -> list[list[float]]:
    """Source-to-view matrix of a page cropped at ``left``."""
    return [[1.0, 0.0, -left], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _pages(count: int) -> list[PageId]:
    return [_page(f"p{index}") for index in range(count)]


def _project(*sizes: tuple[int, int]) -> Project:
    project = Project()
    for index, (width, height) in enumerate(sizes):
        project.add_image(
            ImageId(file_path=Path(f"/scans/p{index}.png")),
            ImageMetadata(width=width, height=height, dpi=DPI),
        )
    return project


class TestSelectPages:
    """The seven scopes of the apply dialog."""

    def test_this_page_is_only_the_current_page(self):
        pages = _pages(4)

        assert select_pages(ApplyScope.THIS_PAGE, pages[2], pages) == [pages[2]]

    def test_all_pages_keeps_display_order(self):
        pages = _pages(4)

        assert select_pages(ApplyScope.ALL_PAGES, pages[2], pages) == pages

    def test_followers_start_at_the_current_page(self):
        pages = _pages(5)

        result = select_pages(ApplyScope.THIS_PAGE_AND_FOLLOWERS, pages[2], pages)

        assert result == pages[2:]

    def test_this_page_every_other_skips_alternate_followers(self):
        pages = _pages(6)

        result = select_pages(ApplyScope.THIS_PAGE_EVERY_OTHER, pages[1], pages)

        assert result == [pages[1], pages[3], pages[5]]

    @pytest.mark.parametrize(("current", "expected"), [(1, [1, 3, 5]), (2, [0, 2, 4])])
    def test_every_other_page_shares_the_parity_of_the_current_page(
        self, current: int, expected: list[int]
    ):
        pages = _pages(6)

        result = select_pages(ApplyScope.EVERY_OTHER, pages[current], pages)

        assert result == [pages[i] for i in expected]

    def test_selected_pages_are_returned_as_selected(self):
        pages = _pages(6)

        result = select_pages(
            ApplyScope.SELECTED_PAGES, pages[0], pages, [pages[1], pages[4]]
        )

        assert result == [pages[1], pages[4]]

    def test_every_other_selected_includes_the_current_page(self):
        pages = _pages(8)
        selected = [pages[1], pages[2], pages[4], pages[5], pages[7]]

        result = select_pages(
            ApplyScope.EVERY_OTHER_SELECTED, pages[2], pages, selected
        )

        assert result == [pages[2], pages[5]]

    def test_every_other_selected_starts_at_the_first_when_current_is_not_selected(
        self,
    ):
        pages = _pages(6)
        selected = [pages[1], pages[3], pages[5]]

        result = select_pages(
            ApplyScope.EVERY_OTHER_SELECTED, pages[0], pages, selected
        )

        assert result == [pages[1], pages[5]]

    def test_unknown_current_page_falls_back_to_itself(self):
        pages = _pages(3)
        stranger = _page("other")

        assert select_pages(ApplyScope.THIS_PAGE_AND_FOLLOWERS, stranger, pages) == [
            stranger
        ]


class TestAdviseLogicalPageCount:
    """A physically landscape image is a two-page spread."""

    def test_landscape_image_is_a_spread(self):
        metadata = ImageMetadata(width=2000, height=1000, dpi=DPI)

        assert advise_logical_page_count(metadata, OrthogonalRotation(degrees=0)) == 2

    def test_portrait_image_is_one_page(self):
        metadata = ImageMetadata(width=1000, height=2000, dpi=DPI)

        assert advise_logical_page_count(metadata, OrthogonalRotation(degrees=0)) == 1

    def test_rotating_a_landscape_image_by_a_quarter_turn_gives_one_page(self):
        metadata = ImageMetadata(width=2000, height=1000, dpi=DPI)

        assert advise_logical_page_count(metadata, OrthogonalRotation(degrees=90)) == 1

    def test_resolution_decides_when_the_pixel_sizes_are_equal(self):
        metadata = ImageMetadata(
            width=1000, height=1000, dpi=Dpi(horizontal=150, vertical=300)
        )

        assert advise_logical_page_count(metadata, OrthogonalRotation(degrees=0)) == 2


class TestPropagatePageOrientations:
    """Orientation decides how many logical pages an image has."""

    def test_rotating_a_spread_to_portrait_leaves_one_page(self):
        project = _project((2000, 1000))
        project.images[0].num_sub_pages = 2
        stages = StageSequence()
        image_id = project.images[0].id
        stages.fix_orientation_filter.set_rotation(
            image_id, OrthogonalRotation(degrees=90)
        )

        changed = propagate_page_orientations(project, stages)

        assert changed == [image_id]
        assert project.images[0].num_sub_pages == 1

    def test_unrotated_spread_gets_two_pages(self):
        project = _project((2000, 1000))

        propagate_page_orientations(project, StageSequence())

        assert len(project.get_pages()) == 2

    def test_unchanged_page_count_reports_nothing(self):
        project = _project((1000, 2000))

        assert propagate_page_orientations(project, StageSequence()) == []

    def test_manually_chosen_layout_type_is_kept(self):
        project = _project((2000, 1000))
        stages = StageSequence()
        page = project.get_pages()[0]
        stages.page_split_filter.settings.set_params(
            page, SplitParams(layout_type=LayoutType.SINGLE_PAGE_UNCUT)
        )

        changed = propagate_page_orientations(project, stages)

        assert changed == []
        assert project.images[0].num_sub_pages == 1

    @pytest.mark.parametrize("by_hand", [True, False], ids=["by hand", "detected"])
    @pytest.mark.parametrize(("degrees", "kept"), [(0, True), (180, False)])
    def test_a_split_stays_until_the_image_is_turned(self, by_hand, degrees, kept):
        project = _project((2000, 1000))
        stages = StageSequence()
        split = stages.page_split_filter
        page = project.get_pages()[0]
        split.set_manual_layout(page, PageLayout.single_page_uncut(2000, 1000))
        split.set_params(page, split.get_params(page).with_manual_mode(by_hand))
        turn = OrthogonalRotation(degrees=degrees)
        stages.fix_orientation_filter.set_rotation(page.image_id, turn)

        propagate_page_orientations(project, stages)

        assert split.settings.is_params_set(page) is kept
        assert len(project.get_pages()) == (1 if kept else 2)

    def test_single_removed_half_keeps_a_single_page(self):
        project = _project((2000, 1000))
        project.images[0].left_half_removed = True

        propagate_page_orientations(project, StageSequence())

        assert project.images[0].num_sub_pages == 1

    def test_automatic_split_is_dropped_when_the_page_count_changes(self):
        project = _project((2000, 1000))
        stages = StageSequence()
        page = project.get_pages()[0]
        stages.page_split_filter.settings.set_params(page, SplitParams())

        propagate_page_orientations(project, stages)

        assert not stages.page_split_filter.settings.is_params_set(page)


def _select_content_params() -> SelectContentParams:
    return SelectContentParams(
        content_box=ContentBox(x=100, y=100, width=600, height=800),
        page_box=PageBox(x=0, y=0, width=800, height=1000),
    )


class TestPropagateContentBoxes:
    """Content sizes reach the page layout without detection or pixels."""

    def test_measured_page_records_its_content_size_for_the_layout(self):
        project = _project((800, 1000))
        stages = StageSequence()
        page = project.get_pages()[0]
        stages.select_content_filter.set_params(page, _select_content_params())

        propagate_content_boxes(project, stages)

        params = stages.page_layout_filter.get_params(page)
        assert params.content_rect.width == pytest.approx(600)
        assert params.content_size_mm.width_mm == pytest.approx(600 / 300 * 25.4)
        assert params.content_size_mm.height_mm == pytest.approx(800 / 300 * 25.4)

    def test_unmeasured_page_loses_its_recorded_geometry_but_keeps_its_margins(self):
        project = _project((800, 1000))
        stages = StageSequence()
        page = project.get_pages()[0]
        settings = stages.page_layout_filter.settings
        settings.set_params(
            page,
            LayoutParams(
                hard_margins_mm=Margins.uniform(7.0),
                page_rect=ContentRect(width=800, height=1000),
                content_size_mm=ContentSize(width_mm=50, height_mm=60),
            ),
        )

        propagate_content_boxes(project, stages)

        params = settings.get_params(page)
        assert params.content_size_mm.is_empty()
        assert params.page_rect.is_empty()
        assert params.hard_margins_mm == Margins.uniform(7.0)

    def test_every_page_is_defined_once_all_are_measured(self):
        project = _project((800, 1000), (800, 1000))
        stages = StageSequence()
        for page in project.get_pages():
            stages.select_content_filter.set_params(page, _select_content_params())

        propagate_content_boxes(project, stages)

        assert stages.page_layout_filter.settings.check_everything_defined(
            project.get_pages()
        )

    def test_a_page_that_was_never_measured_leaves_the_layout_undefined(self):
        project = _project((800, 1000), (800, 1000))
        stages = StageSequence()
        measured = project.get_pages()[0]
        stages.select_content_filter.set_params(measured, _select_content_params())

        propagate_content_boxes(project, stages)

        assert not stages.page_layout_filter.settings.check_everything_defined(
            project.get_pages()
        )

    def test_the_largest_size_is_worked_out_once_for_the_whole_pass(self, monkeypatch):
        project = _project(*[(800, 1000)] * 3)
        stages = StageSequence()
        for page in project.get_pages():
            stages.select_content_filter.set_params(page, _select_content_params())
        settings = stages.page_layout_filter.settings
        passes = []
        compute = LayoutSettings._computed_aggregate_locked
        monkeypatch.setattr(
            LayoutSettings,
            "_computed_aggregate_locked",
            lambda self: (passes.append(1), compute(self))[1],
        )

        propagate_content_boxes(project, stages)

        assert len(passes) == 1
        assert settings.get_aggregate_hard_size_mm().width_mm == pytest.approx(
            600 / 300 * 25.4 + 20
        )
        assert not settings.is_aggregate_hard_size_frozen()

    def test_detection_is_not_run(self):
        project = _project((800, 1000))
        stages = StageSequence()

        propagate_content_boxes(project, stages)

        page = project.get_pages()[0]
        assert not stages.deskew_filter.settings.is_params_set(page)
        assert not stages.page_split_filter.settings.is_params_set(page)


def _image(project: Project, **update: object) -> None:
    info = project.images[0]
    info.metadata = info.metadata.model_copy(update=update)


class TestSkippingUnchangedPages:
    """A page is worked out again exactly when something it depends on changed."""

    @staticmethod
    def _propagated(*sizes: tuple[int, int]) -> tuple[Project, StageSequence]:
        """Pages without a page box, so that the outline of the view counts."""
        project = _project(*sizes)
        stages = StageSequence()
        params = SelectContentParams(
            content_box=ContentBox(x=100, y=100, width=500, height=700)
        )
        for page in project.get_pages():
            stages.select_content_filter.set_params(page, params)
        propagate_content_boxes(project, stages)
        return project, stages

    def test_only_the_changed_page_is_worked_out_again(self, monkeypatch):
        project, stages = self._propagated(*[(800, 1000)] * 3)
        changed = project.get_pages()[1]
        worked_out = []
        run = propagation.fix_aggregate_page_size
        monkeypatch.setattr(
            propagation,
            "fix_aggregate_page_size",
            lambda images, *args: (worked_out.append(images[0][1]), run(images, *args)),
        )

        propagate_content_boxes(project, stages)
        assert worked_out == []

        stages.deskew_filter.set_manual_angle(changed, 3.0)
        propagate_content_boxes(project, stages)
        assert worked_out == [changed]

    def test_old_geometry_stored_during_the_pass_is_replaced_by_the_next(
        self, monkeypatch
    ):
        project, stages = self._propagated((800, 1000))
        page = project.get_pages()[0]
        settings = stages.page_layout_filter.settings
        old = settings.get_params(page)
        stages.deskew_filter.set_manual_angle(page, 3.0)
        run = propagation.fix_aggregate_page_size

        def run_then_store_old(*args) -> None:
            run(*args)
            settings.update_content_size_and_get_aggregate(
                page, old.page_rect, old.content_rect, old.content_size_mm
            )

        with monkeypatch.context() as patched:
            patched.setattr(propagation, "fix_aggregate_page_size", run_then_store_old)
            propagate_content_boxes(project, stages)
        assert settings.get_params(page) == old

        propagate_content_boxes(project, stages)
        assert settings.get_params(page) != old

    @pytest.mark.parametrize(
        "change",
        [
            lambda project, _stages, _page: _image(project, width=900),
            lambda project, _stages, _page: _image(project, dpi=Dpi.uniform(200)),
            lambda _project, stages, page: stages.fix_orientation_filter.set_rotation(
                page.image_id, OrthogonalRotation(degrees=90)
            ),
            lambda _project, stages, page: stages.fix_orientation_filter.set_trim(
                page.image_id, ImageTrim(enabled=True, right=60)
            ),
            lambda _project, stages, page: stages.page_split_filter.set_params(
                page,
                SplitParams(page_layout=PageLayout.single_page_cut(800, 1000, 40, 700)),
            ),
            lambda _project, stages, page: stages.deskew_filter.set_manual_angle(
                page, 3.0
            ),
            lambda _project, stages, page: stages.select_content_filter.set_params(
                page, _select_content_params()
            ),
            lambda _project, stages, page: stages.page_layout_filter.set_params(
                page, stages.page_layout_filter.get_params(page).with_auto_margins()
            ),
            lambda _project, stages, page: (
                stages.page_layout_filter.settings.invalidate_content_size(page)
            ),
        ],
        ids=[
            "image size",
            "dpi",
            "rotation",
            "trim",
            "split",
            "deskew",
            "content and page box",
            "auto margins",
            "geometry forgotten",
        ],
    )
    def test_a_changed_input_gives_the_geometry_of_a_first_visit(self, change):
        project, stages = self._propagated((800, 1000))
        page = project.get_pages()[0]
        settings = stages.page_layout_filter.settings
        change(project, stages, page)
        stale = settings.get_params(page)

        propagate_content_boxes(project, stages)
        revisited = settings.get_params(page)

        settings._geometry_sources.clear()
        settings.set_params(page, stale)
        propagate_content_boxes(project, stages)
        assert revisited == settings.get_params(page)
        assert revisited != stale


class TestCheckEverythingDefined:
    """The output readiness rule of the page layout settings."""

    def _measured(self) -> LayoutParams:
        return LayoutParams(content_size_mm=ContentSize(width_mm=10, height_mm=10))

    def test_no_pages_is_defined(self):
        assert LayoutSettings().check_everything_defined([])

    def test_page_without_params_is_undefined(self):
        assert not LayoutSettings().check_everything_defined(_pages(1))

    def test_margins_alone_do_not_define_a_page(self):
        settings = LayoutSettings()
        page = _pages(1)[0]
        settings.set_margins(page, Margins.uniform(3.0))

        assert not settings.check_everything_defined([page])

    def test_measured_pages_are_defined(self):
        settings = LayoutSettings()
        pages = _pages(2)
        for page in pages:
            settings.set_params(page, self._measured())

        assert settings.check_everything_defined(pages)

    def test_ignored_page_does_not_count(self):
        settings = LayoutSettings()
        measured, other = _pages(2)
        settings.set_params(measured, self._measured())

        assert not settings.check_everything_defined([measured, other])
        assert settings.check_everything_defined([measured, other], ignore=other)


def _processed_on_image(
    params: SelectContentParams, width: float, height: float
) -> SelectContentParams:
    """Params as Select Content leaves them on an image of the given size."""
    outline = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
    return params.model_copy(
        update={"dependencies": SelectContentDependencies(rotated_page_outline=outline)}
    )


def _manual_boxes_on_800_by_1000() -> SelectContentParams:
    return _processed_on_image(
        SelectContentParams()
        .with_manual_page(PageBox(x=100, y=100, width=600, height=800))
        .with_manual_content(ContentBox(x=200, y=200, width=400, height=600)),
        800,
        1000,
    )


class TestApplyFunctions:
    """Copying one page's settings to others."""

    def test_orientation_reaches_the_images_of_the_targets(self):
        stages = StageSequence()
        source, *targets = _pages(3)
        stages.fix_orientation_filter.set_rotation(
            source.image_id, OrthogonalRotation(degrees=270)
        )

        apply_orientation(stages, source, targets)

        for target in targets:
            assert stages.fix_orientation_filter.get_rotation(
                target.image_id
            ) == OrthogonalRotation(degrees=270)

    def test_orientation_copies_the_trim_with_the_rotation(self):
        stages = StageSequence()
        source, *targets = _pages(3)
        trim = ImageTrim(enabled=True, left=5, top=6, right=7, bottom=8)
        stages.fix_orientation_filter.set_trim(source.image_id, trim)

        apply_orientation(stages, source, targets)

        for target in targets:
            assert stages.fix_orientation_filter.get_trim(target.image_id) == trim

    def test_manual_deskew_angle_is_copied(self):
        stages = StageSequence()
        source, *targets = _pages(3)
        stages.deskew_filter.set_params(source, DeskewParams().with_manual_angle(2.5))

        apply_deskew(stages, source, targets)

        for target in targets:
            params = stages.deskew_filter.get_params(target)
            assert params.deskew_angle_deg == pytest.approx(2.5)
            assert params.is_manual()

    def test_automatic_deskew_makes_targets_detect_again(self):
        stages = StageSequence()
        source, target = _pages(2)
        stages.deskew_filter.set_params(source, DeskewParams().with_auto_angle(1.0))
        stages.deskew_filter.set_params(target, DeskewParams().with_manual_angle(4.0))

        apply_deskew(stages, source, [target])

        params = stages.deskew_filter.get_params(target)
        assert params.is_auto()
        assert params.redetect_rotation
        assert stages.deskew_filter.needs_detection(target, DeskewDependencies())

    def test_select_content_copies_boxes_and_modes(self):
        stages = StageSequence()
        source, target = _pages(2)
        stages.select_content_filter.set_params(
            source,
            _select_content_params().with_manual_content(
                ContentBox(x=1, y=2, width=3, height=4)
            ),
        )

        apply_select_content(stages, source, [target])

        params = stages.select_content_filter.get_params(target)
        assert params.is_content_manual()
        assert params.content_box == ContentBox(x=1, y=2, width=3, height=4)

    def test_select_content_keeps_the_old_manual_box_when_the_option_is_off(self):
        stages = StageSequence()
        source, target = _pages(2)
        old_box = ContentBox(x=9, y=9, width=9, height=9)
        stages.select_content_filter.set_params(
            source,
            _select_content_params().with_manual_content(
                ContentBox(x=1, y=2, width=3, height=4)
            ),
        )
        stages.select_content_filter.set_params(
            target, SelectContentParams(content_box=old_box)
        )

        apply_select_content(stages, source, [target], apply_content_box=False)

        params = stages.select_content_filter.get_params(target)
        assert params.content_box == old_box
        assert params.is_content_manual()

    def test_select_content_draws_a_copied_box_in_the_view_of_the_target(self):
        source, target = _pages(2)
        stages = StageSequence()
        settings = stages.select_content_filter.settings
        for page, left_cutter in ((source, 10.0), (target, 70.0)):
            params = _processed_on_image(SelectContentParams(), 800, 1000)
            params.dependencies.view_transform = _cropped_at(left_cutter)
            settings.set_params(page, params)
        drawn = ContentBox(x=200, y=200, width=400, height=600)
        stages.select_content_filter.set_manual_content(source, drawn)

        apply_select_content(stages, source, [target])

        copied = settings.get_params(target).drawn_content()
        assert copied == DrawnBox(box=drawn, view_transform=_cropped_at(70.0))

    def test_select_content_copies_a_box_as_the_source_shows_it_after_a_turn(self):
        source, target = _pages(2)
        stages = StageSequence()
        settings = stages.select_content_filter.settings
        shown = ContentBox(x=194, y=195, width=122, height=149)
        turned = _processed_on_image(
            SelectContentParams().with_manual_content(shown), 800, 1000
        )
        turned.content_drawing = DrawnBox(
            box=ContentBox(x=200, y=200, width=110, height=140)
        )
        settings.set_params(source, turned)
        settings.set_params(
            target, _processed_on_image(SelectContentParams(), 800, 1000)
        )

        apply_select_content(stages, source, [target])

        assert settings.get_params(target).drawn_content().box == shown

    def test_select_content_keeps_the_drawing_of_a_box_it_does_not_replace(self):
        source, target = _pages(2)
        stages = StageSequence()
        filter_ = stages.select_content_filter
        filter_.set_manual_content(source, ContentBox(x=1, y=2, width=3, height=4))
        clipped = SelectContentParams(
            content_box=ContentBox(x=0, y=60, width=90, height=140),
            dependencies=SelectContentDependencies(view_transform=_cropped_at(100.0)),
            content_drawing=DrawnBox(
                box=ContentBox(x=50, y=60, width=110, height=140),
                view_transform=_cropped_at(30.0),
            ),
        )
        filter_.set_params(target, clipped)

        apply_select_content(stages, source, [target], apply_content_box=False)

        kept = filter_.get_params(target)
        assert kept.content_box == clipped.content_box
        assert kept.content_drawing == clipped.content_drawing

    def test_select_content_centres_copied_manual_boxes_on_a_larger_image(self):
        stages = StageSequence()
        source, target = _pages(2)
        settings = stages.select_content_filter.settings
        settings.set_params(source, _manual_boxes_on_800_by_1000())
        settings.set_params(
            target, _processed_on_image(SelectContentParams(), 1000, 1100)
        )

        apply_select_content(stages, source, [target])

        params = settings.get_params(target)
        assert params.page_box == PageBox(x=200, y=150, width=600, height=800)
        assert params.content_box == ContentBox(x=300, y=250, width=400, height=600)

    def test_select_content_keeps_coordinates_on_an_image_of_the_same_size(self):
        stages = StageSequence()
        source, target = _pages(2)
        settings = stages.select_content_filter.settings
        settings.set_params(source, _manual_boxes_on_800_by_1000())
        settings.set_params(
            target, _processed_on_image(SelectContentParams(), 800, 1000)
        )

        apply_select_content(stages, source, [target])

        params = settings.get_params(target)
        assert params.page_box == PageBox(x=100, y=100, width=600, height=800)
        assert params.content_box == ContentBox(x=200, y=200, width=400, height=600)

    def test_select_content_clips_a_centred_page_box_to_a_smaller_image(self):
        stages = StageSequence()
        source, target = _pages(2)
        settings = stages.select_content_filter.settings
        settings.set_params(source, _manual_boxes_on_800_by_1000())
        settings.set_params(
            target, _processed_on_image(SelectContentParams(), 500, 1000)
        )

        apply_select_content(stages, source, [target])

        assert settings.get_params(target).page_box == PageBox(
            x=0, y=100, width=500, height=800
        )

    def test_select_content_to_all_pages_centres_boxes_on_an_unprocessed_larger_image(
        self,
    ):
        project = _project((800, 1000), (1000, 1100))
        stages = StageSequence()
        pages = project.get_pages()
        settings = stages.select_content_filter.settings
        settings.set_params(pages[0], _manual_boxes_on_800_by_1000())

        targets = select_pages(ApplyScope.ALL_PAGES, pages[0], pages)
        apply_select_content(stages, pages[0], targets, project=project)

        params = settings.get_params(pages[1])
        assert params.page_box == PageBox(x=200, y=150, width=600, height=800)
        assert params.content_box == ContentBox(x=300, y=250, width=400, height=600)

    def test_select_content_measures_an_unprocessed_image_as_it_is_turned(self):
        project = _project((800, 1000), (1100, 1000))
        stages = StageSequence()
        pages = project.get_pages()
        stages.fix_orientation_filter.settings.apply_rotation(
            pages[1].image_id, OrthogonalRotation(degrees=90)
        )
        settings = stages.select_content_filter.settings
        settings.set_params(pages[0], _manual_boxes_on_800_by_1000())

        apply_select_content(stages, pages[0], [pages[1]], project=project)

        assert settings.get_params(pages[1]).page_box == PageBox(
            x=200, y=150, width=600, height=800
        )

    def test_select_content_centres_alike_on_processed_and_unprocessed_pages(self):
        # Turned, deskewed and stored at unequal DPI, so the outline Select
        # Content records goes through every step of the transformation.
        unequal = Dpi(horizontal=300, vertical=150)
        project = Project()
        project.add_image(
            ImageId(file_path=Path("/scans/source.png")),
            ImageMetadata(width=800, height=1000, dpi=DPI),
        )
        for name in ("processed", "unprocessed"):
            project.add_image(
                ImageId(file_path=Path(f"/scans/{name}.png")),
                ImageMetadata(width=1100, height=500, dpi=unequal),
            )
        source, processed, unprocessed = project.get_pages()
        stages = StageSequence()
        for page in (processed, unprocessed):
            stages.fix_orientation_filter.settings.apply_rotation(
                page.image_id, OrthogonalRotation(degrees=90)
            )
            stages.deskew_filter.set_params(page, DeskewParams().with_manual_angle(4.0))
        process_page(
            np.full((500, 1100), 235, dtype=np.uint8),
            processed,
            stages,
            PipelineOptions(end_stage=FilterStage.SELECT_CONTENT, dpi=unequal),
        )
        settings = stages.select_content_filter.settings
        assert settings.get_params(processed).dependencies.rotated_page_outline
        settings.set_params(source, _manual_boxes_on_800_by_1000())

        apply_select_content(stages, source, [processed, unprocessed], project=project)

        done, fallback = (
            settings.get_params(processed),
            settings.get_params(unprocessed),
        )
        assert done.page_box.to_tuple() == pytest.approx(fallback.page_box.to_tuple())
        assert done.content_box.to_tuple() == pytest.approx(
            fallback.content_box.to_tuple()
        )
        assert done.page_box != _manual_boxes_on_800_by_1000().page_box

    def test_select_content_keeps_coordinates_on_a_page_never_processed(self):
        stages = StageSequence()
        source, target = _pages(2)
        settings = stages.select_content_filter.settings
        settings.set_params(source, _manual_boxes_on_800_by_1000())

        apply_select_content(stages, source, [target])

        params = settings.get_params(target)
        assert params.page_box == PageBox(x=100, y=100, width=600, height=800)
        assert params.content_box == ContentBox(x=200, y=200, width=400, height=600)

    def test_select_content_centres_a_content_box_on_the_whole_image_without_a_page_box(
        self,
    ):
        stages = StageSequence()
        source, target = _pages(2)
        settings = stages.select_content_filter.settings
        settings.set_params(
            source,
            _processed_on_image(
                SelectContentParams(page_box=PageBox(width=800, height=1000))
                .with_disabled_page()
                .with_manual_content(ContentBox(x=200, y=200, width=400, height=600)),
                800,
                1000,
            ),
        )
        settings.set_params(
            target, _processed_on_image(SelectContentParams(), 600, 1200)
        )

        apply_select_content(stages, source, [target])

        params = settings.get_params(target)
        assert params.page_box == PageBox(width=600, height=1200)
        assert params.content_box == ContentBox(x=100, y=300, width=400, height=600)

    def test_select_content_centres_a_content_box_on_the_page_box_the_target_keeps(
        self,
    ):
        stages = StageSequence()
        source, target = _pages(2)
        settings = stages.select_content_filter.settings
        settings.set_params(source, _manual_boxes_on_800_by_1000())
        own_page = PageBox(x=50, y=0, width=800, height=1000)
        settings.set_params(
            target,
            _processed_on_image(
                SelectContentParams().with_manual_page(own_page), 900, 1000
            ),
        )

        apply_select_content(stages, source, [target], apply_page_box=False)

        params = settings.get_params(target)
        assert params.page_box == own_page
        assert params.content_box == ContentBox(x=250, y=200, width=400, height=600)

    def test_select_content_keeps_a_content_box_in_place_without_a_source_page_box(
        self,
    ):
        stages = StageSequence()
        source, target = _pages(2)
        settings = stages.select_content_filter.settings
        box = ContentBox(x=200, y=200, width=400, height=600)
        settings.set_params(source, SelectContentParams().with_manual_content(box))
        settings.set_params(
            target, _processed_on_image(SelectContentParams(), 600, 1200)
        )

        apply_select_content(stages, source, [target])

        assert settings.get_params(target).content_box == box

    def test_select_content_skips_the_source_page(self):
        stages = StageSequence()
        source, target = _pages(2)
        stages.select_content_filter.set_params(source, _select_content_params())

        apply_select_content(stages, source, [source, target])

        assert (
            stages.select_content_filter.get_params(source) == _select_content_params()
        )

    def test_margins_are_copied_without_touching_alignment(self):
        stages = StageSequence()
        source, target = _pages(2)
        settings = stages.page_layout_filter.settings
        settings.set_margins(source, Margins(left=1, top=2, right=3, bottom=4))
        settings.set_alignment(
            target,
            Alignment(
                vertical=VerticalAlignment.TOP, horizontal=HorizontalAlignment.LEFT
            ),
        )

        apply_margins(stages, source, [target])

        params = settings.get_params(target)
        assert params.hard_margins_mm == Margins(left=1, top=2, right=3, bottom=4)
        assert params.alignment.vertical is VerticalAlignment.TOP

    def test_margins_that_follow_the_content_stay_automatic(self):
        stages = StageSequence()
        source, target = _pages(2)
        settings = stages.page_layout_filter.settings
        settings.set_params(source, LayoutParams().with_auto_margins())

        apply_margins(stages, source, [target])

        assert settings.get_params(target).auto_margins

    def test_automatic_margins_leave_the_targets_own_margins_and_need_measuring_again(
        self,
    ):
        stages = StageSequence()
        source, target = _pages(2)
        settings = stages.page_layout_filter.settings
        settings.set_params(source, LayoutParams().with_auto_margins())
        settings.set_params(
            target,
            LayoutParams(
                hard_margins_mm=Margins.uniform(7.0),
                page_rect=ContentRect(x=0, y=0, width=100, height=100),
                content_rect=ContentRect(x=10, y=10, width=80, height=80),
                content_size_mm=ContentSize(width_mm=20, height_mm=20),
            ),
        )

        apply_margins(stages, source, [source, target])

        params = settings.get_params(target)
        assert params.auto_margins
        assert params.hard_margins_mm == Margins.uniform(7.0)
        assert params.content_size_mm.is_empty()
        assert not settings.check_everything_defined([target])

    def test_alignment_is_copied_without_touching_margins(self):
        stages = StageSequence()
        source, target = _pages(2)
        settings = stages.page_layout_filter.settings
        alignment = Alignment(
            vertical=VerticalAlignment.BOTTOM, horizontal=HorizontalAlignment.RIGHT
        )
        settings.set_alignment(source, alignment)
        settings.set_margins(target, Margins.uniform(8.0))

        apply_alignment(stages, source, [target])

        params = settings.get_params(target)
        assert params.alignment == alignment
        assert params.hard_margins_mm == Margins.uniform(8.0)

    def test_output_parameters_are_copied(self):
        stages = StageSequence()
        source, target = _pages(2)
        params = OutputParams(color_mode=ColorMode.COLOR_GRAYSCALE)
        stages.output_filter.set_params(source, params)

        apply_output(stages, source, [target], ApplyGroup.COLOR_MODE)

        assert stages.output_filter.get_params(target).color_mode == (
            ColorMode.COLOR_GRAYSCALE
        )


class TestAdoptStoredPageCounts:
    """The page list follows the layouts Page Split stored."""

    @staticmethod
    def _store(
        stages: StageSequence,
        project: Project,
        layout: PageLayout,
        dependencies: SplitDependencies | None = None,
    ) -> ImageId:
        image_id = project.images[0].id
        stages.page_split_filter.set_params(
            PageId(image_id=image_id),
            SplitParams(
                page_layout=layout,
                dependencies=dependencies or SplitDependencies(image_size=(1200, 800)),
            ),
        )
        return image_id

    def test_a_detected_two_page_layout_grows_the_image_to_two_pages(self):
        project = _project((1200, 800))
        stages = StageSequence()
        image_id = self._store(stages, project, PageLayout.two_pages(1200, 800, 600))

        changed = adopt_stored_page_counts(project, stages, [image_id])

        assert changed == [image_id]
        assert len(project.get_pages()) == 2

    def test_a_single_page_layout_shrinks_a_two_page_image(self):
        project = _project((1200, 800))
        project.images[0].num_sub_pages = 2
        stages = StageSequence()
        image_id = self._store(stages, project, PageLayout.single_page_uncut(1200, 800))

        assert adopt_stored_page_counts(project, stages, [image_id]) == [image_id]
        assert len(project.get_pages()) == 1

    def test_a_layout_computed_for_another_image_size_is_ignored(self):
        project = _project((1200, 800))
        stages = StageSequence()
        image_id = self._store(
            stages,
            project,
            PageLayout.two_pages(1200, 800, 600),
            SplitDependencies(image_size=(800, 1200)),
        )

        assert adopt_stored_page_counts(project, stages, [image_id]) == []
        assert len(project.get_pages()) == 1

    def test_cutters_that_cut_nothing_count_as_one_page(self):
        project = _project((1200, 800))
        stages = StageSequence()
        image_id = self._store(stages, project, PageLayout.two_pages(1200, 800, 0))

        assert adopt_stored_page_counts(project, stages, [image_id]) == []
        assert len(project.get_pages()) == 1

    def test_an_image_without_a_stored_layout_keeps_its_page_count(self):
        project = _project((1200, 800))

        changed = adopt_stored_page_counts(
            project, StageSequence(), [project.images[0].id]
        )

        assert changed == []

    def test_an_image_with_one_half_removed_stays_a_single_page(self):
        project = _project((1200, 800))
        project.images[0].left_half_removed = True
        stages = StageSequence()
        image_id = self._store(stages, project, PageLayout.two_pages(1200, 800, 600))

        assert adopt_stored_page_counts(project, stages, [image_id]) == []
        assert project.images[0].num_sub_pages == 1


class _CountedList(list):
    """A list that counts how often it is walked."""

    walks = 0

    def __iter__(self) -> Iterator:
        """Count the walk."""
        self.walks += 1
        return super().__iter__()


@pytest.mark.parametrize(
    "adopt", [adopt_requested_page_counts, adopt_stored_page_counts]
)
def test_page_counts_are_adopted_in_one_walk_over_the_project(adopt):
    project = _project(*[(1200, 800)] * 4)
    images = [info.id for info in project.images]
    stages = StageSequence()
    layout = PageLayout.two_pages(1200, 800, 600)
    for image_id in images:
        stages.page_split_filter.settings.set_params(
            PageId(image_id=image_id),
            SplitParams(
                layout_type=LayoutType.TWO_PAGES,
                page_layout=layout,
                dependencies=SplitDependencies(
                    image_size=(1200, 800), layout_type=LayoutType.TWO_PAGES
                ),
            ),
        )
    project.images = counted = _CountedList(project.images)

    assert adopt(project, stages, images) == images

    assert counted.walks == 1


class TestPagesAfterSplit:
    """A batch lists the pages the stored layouts give, leaving the project alone."""

    @staticmethod
    def _store_two_pages(stages: StageSequence, image_id: ImageId) -> None:
        stages.page_split_filter.set_params(
            PageId(image_id=image_id),
            SplitParams(
                page_layout=PageLayout.two_pages(1200, 800, 600),
                dependencies=SplitDependencies(image_size=(1200, 800)),
            ),
        )

    def test_a_detected_spread_is_replaced_in_place_by_its_two_halves(self):
        project = _project((800, 1200), (1200, 800), (800, 1200))
        stages = StageSequence()
        spread = project.images[1].id
        self._store_two_pages(stages, spread)

        listed = pages_after_split(project, stages, project.get_pages())

        assert listed == [
            _page("p0"),
            PageId(image_id=spread, sub_page=SubPage.LEFT_PAGE),
            PageId(image_id=spread, sub_page=SubPage.RIGHT_PAGE),
            _page("p2"),
        ]

    def test_the_project_keeps_its_page_count(self):
        project = _project((1200, 800))
        stages = StageSequence()
        self._store_two_pages(stages, project.images[0].id)

        pages_after_split(project, stages, project.get_pages())

        assert project.images[0].num_sub_pages == 1

    def test_a_right_to_left_project_lists_the_right_half_first(self):
        project = _project((1200, 800))
        project.layout_direction = "RTL"
        stages = StageSequence()
        spread = project.images[0].id
        self._store_two_pages(stages, spread)

        listed = pages_after_split(project, stages, project.get_pages())

        assert [page.sub_page for page in listed] == [
            SubPage.RIGHT_PAGE,
            SubPage.LEFT_PAGE,
        ]

    def test_an_image_with_one_half_removed_keeps_its_single_page(self):
        project = _project((1200, 800))
        project.images[0].left_half_removed = True
        stages = StageSequence()
        self._store_two_pages(stages, project.images[0].id)
        pages = project.get_pages()

        assert pages_after_split(project, stages, pages) == pages

    def test_pages_without_a_stored_layout_stay_as_given(self):
        project = _project((1200, 800), (800, 1200))
        pages = list(reversed(project.get_pages()))

        assert pages_after_split(project, StageSequence(), pages) == pages
