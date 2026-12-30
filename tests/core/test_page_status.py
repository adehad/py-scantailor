"""The status of a page says what the next run does to it."""

from collections.abc import Callable
from pathlib import Path

import pytest

from scantailor.core import batch, page_status, pipeline
from scantailor.core.batch import output_file_names, run_batch
from scantailor.core.image_io import list_image_pages, write_image
from scantailor.core.models import (
    Dpi,
    ImageId,
    Margins,
    OrthogonalRotation,
    PageId,
)
from scantailor.core.output_reuse import find_files
from scantailor.core.page_source import dpi_overrides_of
from scantailor.core.page_status import PageStatus, PageStatusCheck, RunSetup
from scantailor.core.project import OutputFileLabel, Project, StageListEntry
from scantailor.core.settings import BlackOnWhiteDetection, TiffCompressions
from scantailor.core.stage_list import (
    change_stage_list,
    copy_with_settings,
    restore_settings,
    stages_of,
)
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.core.stages import Stage
from scantailor.filters.deskew.params import Params as DeskewParams
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.output.despeckle import DespeckleLevel
from scantailor.filters.output.splitting_options import SplittingOptions
from scantailor.filters.page_layout.alignment import Alignment
from scantailor.filters.page_layout.guide import Guide
from scantailor.filters.page_split.layout_type import LayoutType
from scantailor.filters.select_content.content_box import ContentBox
from tests.core.dark_pages import printed_page
from tests.core.inline_pool import InlinePool
from tests.core.stage_lists import CONTENT_FIRST, MARGINS_FIRST, without

DEFAULT = pipeline.DEFAULT_STAGES
UP_TO_DATE, OUT_OF_DATE, MISSING = PageStatus
_NO_POLARITY = BlackOnWhiteDetection(enabled=False)


class Book:
    """Three pages that a batch can run, two of them with settings made by hand."""

    def __init__(self, folder: Path) -> None:
        self.project = Project(output_directory=folder / "out")
        for number in range(3):
            path = folder / f"{number}.tif"
            page = printed_page(600, 800, angle=1.0 + number, seed=number)
            write_image(path, page, Dpi.uniform(200))
            for image_id, metadata in list_image_pages(path):
                self.project.add_image(image_id, metadata)
        self.stages = StageSequence()
        self.pages = self.project.get_pages()
        for page in self.pages:
            self.stages.page_split_filter.set_layout_type(
                page, LayoutType.SINGLE_PAGE_UNCUT
            )
            self.stages.page_layout_filter.set_alignment(page, Alignment.independent())
        _found, by_hand, box_by_hand = self.pages
        self.stages.deskew_filter.set_manual_angle(by_hand, -2.0)
        self.stages.deskew_filter.set_manual_angle(box_by_hand, -3.0)
        self.stages.select_content_filter.set_manual_content(
            box_by_hand, ContentBox(x=80, y=80, width=400, height=600)
        )
        self.check = PageStatusCheck()
        self.detection = BlackOnWhiteDetection()

    def setup(self, **changes: object) -> RunSetup:
        """Return what a run of the project takes.

        Args:
            **changes (object): Fields with another value.
        """
        values: dict = {
            "images": {info.id: info.metadata for info in self.project.images},
            "stage_list": stages_of(self.project),
            "black_on_white_detection": self.detection,
            "output_names": output_file_names(
                self.pages, file_labels=self.project.output_file_label_map()
            ),
            "output_records": self.project.output_record_map(),
            "files_on_disk": find_files(
                self.project.output_record_map(),
                self.project.output_directory,
                lambda: False,
            ),
        } | changes
        return RunSetup(**values)

    def statuses(self, stage: FilterStage, **changes: object) -> list[PageStatus]:
        """Return the status of every page.

        Args:
            stage (FilterStage): The stage asked about.
            **changes (object): As for :meth:`setup`.
        """
        status_of = self.check.at(self.stages, stage, self.setup(**changes))
        return [status_of(page) for page in self.pages]

    def list_stages(self, order: tuple[Stage, ...]) -> None:
        """Give the project another stage list.

        Args:
            order (tuple[Stage, ...]): The stages, first to last.
        """
        entries = [StageListEntry(id=each.id, version=each.version) for each in order]
        change_stage_list(self.project, self.stages, entries)

    def run(self, end_stage: FilterStage = FilterStage.OUTPUT) -> list[PageId]:
        """Run a batch and return the pages it wrote.

        Args:
            end_stage (FilterStage): The last stage.
        """
        result = run_batch(
            self.stages,
            self.pages,
            self.project.output_directory,
            max_workers=1,
            executor=InlinePool(),  # type: ignore[arg-type]
            keep_scans=False,
            end_stage=end_stage,
            dpi_overrides=dpi_overrides_of(self.project),
            output_records=self.project.output_record_map(),
            tiff_compressions=TiffCompressions(),
            black_on_white_detection=self.detection,
            file_labels=self.project.output_file_label_map(),
            stage_list=stages_of(self.project),
        )
        assert not result.failed
        self.project.set_output_records(result.output_records)
        return [page for page in result.written if page not in result.reused]


@pytest.fixture
def book(tmp_path: Path) -> Book:
    """A book that a batch ran to Output."""
    book = Book(tmp_path)
    for stage in list(FilterStage)[1:]:
        assert set(book.statuses(stage)) == {MISSING}
    book.run()
    return book


@pytest.fixture
def redone(monkeypatch: pytest.MonkeyPatch) -> list[ImageId]:
    """Collect the scan of each page that a batch detects something on."""
    seen: list[ImageId] = []
    real = batch._load_for_detection

    def load(job):
        seen.append(job.page.image_id)
        return real(job)

    monkeypatch.setattr(batch, "_load_for_detection", load)
    return seen


def _turn_scan(book: Book) -> None:
    book.stages.fix_orientation_filter.set_rotation(
        book.pages[2].image_id, OrthogonalRotation(degrees=180)
    )


def _edit_angle(book: Book) -> None:
    book.stages.deskew_filter.set_manual_angle(book.pages[1], 1.0)


def _edit_mode(book: Book) -> None:
    output = book.stages.output_filter
    page = book.pages[0]
    in_gray = {"color_mode": ColorMode.COLOR_GRAYSCALE}
    output.set_params(page, output.get_params(page).model_copy(update=in_gray))


def _stop_measuring_polarity(book: Book) -> None:
    book.detection = _NO_POLARITY


def _rename_output(book: Book) -> None:
    path = book.pages[1].image_id.file_path
    book.project.output_file_labels = [OutputFileLabel(file_path=path, label=1)]


@pytest.mark.parametrize(
    "end_stage", [FilterStage.DESKEW, FilterStage.SELECT_CONTENT, FilterStage.OUTPUT]
)
@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda book: None, id="nothing"),
        pytest.param(lambda book: book.list_stages(CONTENT_FIRST), id="content first"),
        pytest.param(lambda book: book.list_stages(MARGINS_FIRST), id="margins first"),
        pytest.param(
            lambda book: book.list_stages(without(pipeline.deskew)), id="no deskew"
        ),
        pytest.param(
            lambda book: book.list_stages(without(pipeline.margins)), id="no margins"
        ),
        pytest.param(_edit_angle, id="angle"),
        pytest.param(_turn_scan, id="turn"),
        pytest.param(_edit_mode, id="output option"),
        pytest.param(_stop_measuring_polarity, id="polarity off"),
        pytest.param(_rename_output, id="renamed output"),
    ],
)
def test_the_pages_out_of_date_are_those_a_run_does_again(
    book, redone, change: Callable[[Book], None], end_stage
):
    change(book)
    listed = [pipeline.FILTER_STAGES[each.id] for each in stages_of(book.project)]
    if end_stage not in listed:
        pytest.skip("the stage is not in the list")
    settings = copy_with_settings(book.project, book.stages)

    found = book.statuses(end_stage)

    assert copy_with_settings(book.project, book.stages) == settings
    written = book.run(end_stage)
    again = [page in written or page.image_id in redone for page in book.pages]
    assert found == [OUT_OF_DATE if each else UP_TO_DATE for each in again]
    assert set(book.statuses(end_stage)) == {UP_TO_DATE}


def test_a_list_that_is_put_back_leaves_no_page_out_of_date(book):
    before = copy_with_settings(book.project, book.stages)
    book.list_stages(CONTENT_FIRST)
    changed = book.statuses(FilterStage.OUTPUT)
    moved = copy_with_settings(book.project, book.stages)

    book.list_stages(DEFAULT)

    assert set(changed) == {OUT_OF_DATE}
    assert set(book.statuses(FilterStage.OUTPUT)) == {UP_TO_DATE}
    for state, expected in ((before, {UP_TO_DATE}), (moved, {OUT_OF_DATE})):
        setup = book.setup(stage_list=stages_of(state))
        stages = restore_settings(state)
        status_of = PageStatusCheck().at(stages, FilterStage.OUTPUT, setup)
        assert {status_of(page) for page in book.pages} == expected


def _split_output(book: Book) -> None:
    changes = {
        "color_mode": ColorMode.MIXED,
        "splitting": SplittingOptions(split_output=True),
    }
    output = book.stages.output_filter
    for page in book.pages:
        output.set_params(page, output.get_params(page).model_copy(update=changes))


def _files_of(book: Book, page: PageId) -> list[Path]:
    record = book.project.output_record_map()[page]
    return [book.project.output_directory / name for name in record.files]


def _edit(path: Path) -> None:
    path.write_bytes(path.read_bytes() + b"edited")


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        pytest.param(
            lambda book, page: _files_of(book, page)[0].unlink(),
            MISSING,
            id="deleted main file",
        ),
        pytest.param(
            lambda book, page: _edit(_files_of(book, page)[0]),
            OUT_OF_DATE,
            id="edited main file",
        ),
        pytest.param(
            lambda book, page: _files_of(book, page)[1].unlink(),
            OUT_OF_DATE,
            id="deleted second file",
        ),
        pytest.param(
            lambda _book, page: _edit(page.image_id.file_path),
            OUT_OF_DATE,
            id="replaced scan",
        ),
    ],
)
def test_a_page_whose_files_changed_on_disk_is_one_that_a_run_renders(
    book, change: Callable[[Book, PageId], None], expected
):
    _split_output(book)
    book.run()
    assert all(len(_files_of(book, page)) > 1 for page in book.pages)
    changed = book.pages[1]

    change(book, changed)

    assert book.statuses(FilterStage.OUTPUT) == [UP_TO_DATE, expected, UP_TO_DATE]
    assert book.run() == [changed]
    assert set(book.statuses(FilterStage.OUTPUT)) == {UP_TO_DATE}


def test_a_scan_that_cannot_be_found_gives_its_page_no_mark(book):
    book.pages[1].image_id.file_path.unlink()

    assert set(book.statuses(FilterStage.OUTPUT)) == {UP_TO_DATE}


def test_what_was_seen_before_a_page_was_written_again_does_not_count(book):
    _files_of(book, book.pages[0])[0].unlink()
    seen = book.setup().files_on_disk
    book.run()

    assert set(book.statuses(FilterStage.OUTPUT, files_on_disk=seen)) == {UP_TO_DATE}


def test_no_file_is_looked_at_for_the_answer(book, tmp_path):
    for path in tmp_path.rglob("*.tif"):
        path.unlink()

    assert set(book.statuses(FilterStage.OUTPUT, files_on_disk={})) == {UP_TO_DATE}


def test_an_output_folder_that_is_gone_costs_one_look(book, monkeypatch):
    looks = []
    real = Path.stat
    monkeypatch.setattr(
        Path, "stat", lambda self, **how: looks.append(self) or real(self, **how)
    )
    lost = book.project.output_directory / "lost"

    found = find_files(book.project.output_record_map(), lost, lambda: False)

    assert [list(each.files.values()) for each in found.values()] == [[None]] * 3
    assert not [path for path in looks if path.parent == lost]


def test_a_page_whose_scan_has_no_known_size_is_not_said_to_be_out_of_date(book):
    book.list_stages(CONTENT_FIRST)

    assert set(book.statuses(FilterStage.OUTPUT, images={})) == {UP_TO_DATE}


def test_only_pages_that_something_changed_for_are_checked_again(book, monkeypatch):
    checked: list[PageId] = []
    real = page_status.is_settled
    monkeypatch.setattr(
        page_status,
        "is_settled",
        lambda page, *args: checked.append(page) or real(page, *args),
    )

    def checked_after(
        change: Callable[[], object] = lambda: None, **setup: object
    ) -> list[PageId]:
        """Return the pages looked at anew.

        Args:
            change (Callable[[], object]): What happens before the question.
            **setup (object): As for :meth:`Book.setup`.
        """
        change()
        checked.clear()
        book.statuses(FilterStage.OUTPUT, **setup)
        return list(checked)

    first, second, third = everything = book.pages
    layout = book.stages.page_layout_filter
    output = book.stages.output_filter.settings
    images = book.setup().images
    finer = images[second.image_id].model_copy(update={"dpi": Dpi.uniform(300)})
    guide = Guide(position_mm=20.0, is_horizontal=False)

    assert checked_after() == everything
    assert checked_after() == []
    assert checked_after(lambda: _edit_mode(book)) == [first]
    assert checked_after(lambda: _turn_scan(book)) == [third]
    assert checked_after(lambda: layout.settings.set_guides([guide])) == []
    assert checked_after(images={**images, second.image_id: finer}) == [second]
    assert checked_after(black_on_white_detection=_NO_POLARITY) == everything
    level = DespeckleLevel.AGGRESSIVE
    assert checked_after(lambda: output.set_default_despeckle_level(level)) == (
        everything
    )

    layout.settings.apply_alignment_to_pages([first, second], Alignment())
    book.statuses(FilterStage.OUTPUT)
    wide = Margins.uniform(50.0)
    assert checked_after(lambda: layout.set_margins(second, wide)) == [first, second]
    assert checked_after(lambda: layout.set_margins(third, wide)) == [third]


def test_undo_and_redo_find_the_answers_of_both_states(book, monkeypatch):
    before = copy_with_settings(book.project, book.stages)
    book.statuses(FilterStage.OUTPUT)
    book.list_stages(CONTENT_FIRST)
    after = copy_with_settings(book.project, book.stages)
    book.statuses(FilterStage.OUTPUT)
    monkeypatch.setattr(page_status, "is_settled", None)

    for state, expected in ((before, UP_TO_DATE), (after, OUT_OF_DATE)) * 2:
        setup = book.setup(stage_list=stages_of(state))
        status_of = book.check.at(restore_settings(state), FilterStage.OUTPUT, setup)
        assert {status_of(page) for page in book.pages} == {expected}


def test_a_stage_outside_the_list_leaves_processed_pages_as_they_are(book):
    book.list_stages(without(pipeline.deskew))
    book.stages.deskew_filter.set_params(book.pages[0], DeskewParams())

    assert book.statuses(FilterStage.DESKEW) == [MISSING, UP_TO_DATE, UP_TO_DATE]


def test_a_turned_scan_that_the_list_cannot_run_keeps_the_status_it_had(book):
    turned = book.pages[0]
    book.stages.fix_orientation_filter.set_rotation(
        turned.image_id, OrthogonalRotation(degrees=90)
    )
    book.list_stages(tuple(s for s in DEFAULT if s != pipeline.fix_orientation))

    statuses = book.statuses(FilterStage.SELECT_CONTENT)

    assert statuses == [UP_TO_DATE] * len(book.pages)
