"""The window shows, renders and runs the stages its project lists."""

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pikepdf
import pytest
from loguru import logger
from PIL import Image
from PySide6 import QtCore, QtGui, QtWidgets

from scantailor.app.ui import MainWindow as main_window_module
from scantailor.app.ui import batch_runner
from scantailor.app.ui.dialogs.pdf_export import PdfExportDialog
from scantailor.app.ui.dialogs.stage_list_question import StageListQuestion
from scantailor.app.ui.MainWindow import MainWindowManager
from scantailor.app.ui.page_renderer import thumbnail_file_digest
from scantailor.app.ui.stage_list_change import ChangeKind, StageListChange
from scantailor.app.ui.stage_texts import tone_of
from scantailor.app.ui.thumbnails.model import StatusRole
from scantailor.cli.run import run_project
from scantailor.core import page_status, pipeline
from scantailor.core.default_params import DefaultParams, FixOrientationDefaults
from scantailor.core.image_io import list_image_pages
from scantailor.core.models import Margins, OrthogonalRotation, SubPage
from scantailor.core.page_status import PageStatus
from scantailor.core.project import Project, StageListEntry, StageParamsEntry
from scantailor.core.settings import ApplicationSettings, TiffCompression
from scantailor.core.stage_findings import Finding, Rule, StageListError
from scantailor.core.stage_list import copy_with_settings, restore_settings
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.core.stages import Stage
from scantailor.filters.output.params import DistortionModelSpec
from scantailor.filters.page_layout.params import ContentSize
from scantailor.filters.page_layout.params import Params as MarginsParams
from scantailor.filters.select_content.content_box import ContentBox
from scantailor.filters.select_content.detection import ContentDetectionMode
from scantailor.filters.select_content.params import Params as SelectContentParams
from tests.core.dark_pages import printed_page
from tests.core.stage_lists import CONTENT_FIRST, without
from tests.ui.conftest import RENDER_TIMEOUT_MS, DialogFactory, settle

DEFAULT = pipeline.DEFAULT_STAGES
SPREAD = Path(__file__).parents[1] / "fixtures/xml_projects/split_and_mixed/scans"
MISSING = 'This version does not have the stage "text recognition".'


def _entries(*stages: Stage) -> list[StageListEntry]:
    return [StageListEntry(id=stage.id, version=stage.version) for stage in stages]


def _with_unknown_stage(
    row: int, stages: tuple[Stage, ...] = DEFAULT, writes: tuple[str, ...] | None = None
) -> list[StageListEntry]:
    """List stages with one between them that this version does not have.

    Args:
        row (int): Its zero-based row.
        stages (tuple[Stage, ...]): The other stages.
        writes (tuple[str, ...] | None): What it writes; None does not say.
    """
    entries = _entries(*stages)
    unknown = StageListEntry(id="st-text-recognition", version=4, writes=writes)
    entries.insert(row, unknown)
    return entries


@pytest.fixture
def open_project(
    main_window: MainWindowManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., MainWindowManager]:
    """Return a function that opens a project of one scan with a stage list.

    A scan that is passed in is a spread, stored as two pages.
    """
    monkeypatch.setattr(main_window, "_opens_anyway", lambda *_args: True)

    def open_with(
        stages: list[StageListEntry], scan: Path | None = None
    ) -> MainWindowManager:
        halves = 1 if scan is None else 2
        if scan is None:
            scan = tmp_path / "page.png"
            Image.fromarray(printed_page(angle=2.0)).save(scan, dpi=(300, 300))
        project = Project(output_directory=tmp_path / "out", stages=stages)
        project.output_directory.mkdir()
        for image_id, metadata in list_image_pages(scan):
            project.add_image(image_id, metadata).num_sub_pages = halves
        path = tmp_path / "book.ScanTailor"
        project.save(path)
        assert main_window.open_project_file(path)
        settle(main_window)
        return main_window

    return open_with


@pytest.fixture
def warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the texts of warning boxes instead of showing them."""
    texts: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, _title, text: texts.append(text),
    )
    return texts


def _rows(window: MainWindowManager) -> list[str]:
    model = window.filterList.model()
    return [model.index(row, 0).data() for row in range(model.rowCount())]


def _show(window: MainWindowManager, stage: FilterStage) -> None:
    """Select the row of a stage and wait for its picture and thumbnails.

    Args:
        window (MainWindowManager): The window.
        stage (FilterStage): A listed stage.
    """
    rows = [listed.filter_stage for listed in window._stage_list.rows]
    window._select_stage_row(rows.index(stage))
    settle(window)


def test_the_rows_are_the_listed_stages_in_their_order(open_project):
    window = open_project(_entries(*CONTENT_FIRST[:1], *CONTENT_FIRST[2:]))

    assert _rows(window) == [
        "Fix Orientation",
        "Select Content",
        "Deskew",
        "Margins",
        "Output",
    ]


def test_a_letter_belongs_to_its_stage_wherever_that_is_in_the_list(open_project):
    window = open_project(_entries(*CONTENT_FIRST[:1], *CONTENT_FIRST[2:]))

    window.switchFilter4()
    assert window.filterList.currentIndex().row() == 1
    window.switchFilter2()
    assert window.current_stage == FilterStage.SELECT_CONTENT
    window.switchFilter3()
    assert window.filterList.currentIndex().row() == 2


def test_a_missing_stage_and_those_that_wait_for_it_say_why_when_selected(
    open_project,
):
    window = open_project(_with_unknown_stage(3))
    model = window.filterList.model()
    tips = [
        model.index(row, 0).data(QtCore.Qt.ItemDataRole.ToolTipRole)
        for row in range(model.rowCount())
    ]

    texts = []
    for row in (3, 4):
        window._select_stage_row(row)
        assert window.current_stage is None
        assert window.imageFrameLayout.currentWidget() is window.not_ready_widget
        texts.append(window.not_ready_widget.text())

    assert texts == tips[3:5]
    assert _rows(window)[3:5] == ["text recognition", "Select Content"]
    assert tips[:3] == [None] * 3
    assert "cannot run" in tips[3]
    assert all('waits for "text recognition"' in tip for tip in tips[4:])


def test_opening_a_project_selects_a_row_that_can_run(open_project):
    window = open_project(_entries(*DEFAULT))
    _show(window, FilterStage.PAGE_LAYOUT)
    path = Path(window.projectFile)
    window.project.stages = _with_unknown_stage(3)
    window.project.save(path)

    assert window.open_project_file(path)
    settle(window)

    assert window.current_stage == FilterStage.DESKEW
    assert window.filterList.currentIndex().row() == 2


def test_the_stages_above_a_missing_one_work_and_are_read_right_where_it_exists(
    open_project, qtbot, warnings
):
    listed = _with_unknown_stage(3, CONTENT_FIRST)
    window = open_project(listed)
    (page,) = window.pages()
    window.stages.deskew_filter.set_manual_angle(page, 5.0)
    _show(window, FilterStage.SELECT_CONTENT)
    assert window.imageFrameLayout.currentWidget() is window._panels.view
    key = str(int(FilterStage.SELECT_CONTENT))
    size = window.thumbnails.model.picture_size
    assert not window._render_page_thumbnail(page, key, size).isNull()

    window._panels._on_content_rect_set(QtCore.QRectF(150, 200, 600, 900))
    settle(window)
    with qtbot.waitSignal(window.batch_runner.finished, timeout=RENDER_TIMEOUT_MS):
        window.startBatchProcessing()
    settle(window)
    assert window.save_project()

    assert warnings == []
    assert list(window.project.output_directory.glob("*.tif")) == []
    project = Project.load(Path(window.projectFile)).project
    assert [e.id for e in project.stages] == [e.id for e in listed]
    assert project.stages[3] == listed[3]
    project.stages = _entries(*CONTENT_FIRST)
    stages = restore_settings(project)
    options = pipeline.PipelineOptions(
        stages=CONTENT_FIRST, end_stage=FilterStage.PAGE_LAYOUT, dpi=300.0
    )
    pipeline.process_page(printed_page(angle=2.0), page, stages, options)
    box = stages.select_content_filter.get_params(page).content_box
    assert box == ContentBox(x=150, y=200, width=600, height=900)


def test_apply_to_above_a_missing_stage_places_the_box_without_the_blocked_deskew(
    open_project,
):
    listed = _with_unknown_stage(3, CONTENT_FIRST)
    window = open_project(listed, SPREAD / "spread.tif")
    source, target = window.pages()
    window.stages.deskew_filter.set_manual_angle(target, 5.0)
    _show(window, FilterStage.SELECT_CONTENT)
    window._panels._on_content_rect_set(QtCore.QRectF(100, 100, 300, 400))
    settle(window)

    window.apply_to_pages(FilterStage.SELECT_CONTENT, [target])

    get_params = window.stages.select_content_filter.get_params
    drawn, copied = get_params(source), get_params(target)
    assert copied.content_box.width == drawn.content_box.width > 0
    assert copied.content_box.height == drawn.content_box.height
    turns = [
        [row[:2] for row in params.dependencies.view_transform[:2]]
        for params in (drawn, copied)
    ]
    assert turns == [[[1, 0], [0, 1]]] * 2


def test_a_stage_that_does_not_need_the_missing_one_above_it_shows_the_same_picture(
    open_project,
):
    window = open_project(_with_unknown_stage(3, writes=("measurement/words",)))
    _show(window, FilterStage.PAGE_LAYOUT)
    _show(window, FilterStage.SELECT_CONTENT)
    (page,) = window.pages()
    assert window.imageFrameLayout.currentWidget() is window._panels.view
    assert window.filterList.currentIndex().row() == 4
    keys = [str(int(stage)) for stage in FilterStage]
    digests = [window._thumbnail_file_digest(page, key) for key in keys]

    window.set_stage_list(_entries(*DEFAULT))
    settle(window)

    assert window.current_stage == FilterStage.SELECT_CONTENT
    assert [window._thumbnail_file_digest(page, key) for key in keys] == digests


@pytest.mark.parametrize(
    "stages",
    [_with_unknown_stage(3, writes=("measurement/words",)), _with_unknown_stage(6)],
    ids=["in the middle", "below output"],
)
def test_a_missing_stage_output_does_not_need_leaves_batch_and_pdf_export_working(
    open_project, qtbot, warnings, respond_to_modal, tmp_path, stages
):
    window = open_project(stages)
    asked = []
    window.run_batch_prompt = lambda *args: asked.append(args) or True

    with qtbot.waitSignal(window.batch_runner.finished, timeout=RENDER_TIMEOUT_MS):
        window.exportPdf()
    settle(window)

    assert asked == [(1, 1)]
    assert warnings == []
    assert len(list(window.project.output_directory.glob("*.tif"))) == 1

    book = tmp_path / "book.pdf"
    window.pdf_export_dialog_factory = lambda _path, can_carry_text, parent: (
        PdfExportDialog(book, can_carry_text=can_carry_text, parent=parent)
    )
    respond_to_modal(accept=True)
    with qtbot.waitSignal(window.pdf_job.finished, timeout=RENDER_TIMEOUT_MS):
        window.exportPdf()

    with pikepdf.open(book) as pdf:
        assert len(pdf.pages) == 1


@pytest.mark.parametrize(
    ("stages", "reason"),
    [
        (_with_unknown_stage(0), MISSING),
        (_entries(*DEFAULT[:4], DEFAULT[5], DEFAULT[4]), "Move Output below Margins."),
        (_with_unknown_stage(0)[:1], MISSING),
    ],
    ids=["unknown stage first", "refused order", "nothing but an unknown stage"],
)
def test_a_list_that_cannot_run_opens_and_says_why(
    open_project, warnings, stages, reason
):
    errors: list[str] = []
    sink = logger.add(errors.append, level="ERROR")
    try:
        window = open_project(stages)
        for row in range(len(stages)):
            window._select_stage_row(row)
            settle(window)
        window.startBatchProcessing()
        window._start_batch(window.pages())
        assert window.batch_runner.wait(RENDER_TIMEOUT_MS)
    finally:
        logger.remove(sink)

    assert window.imageFrameLayout.currentWidget() is window.not_ready_widget
    assert reason in window.not_ready_widget.text()
    assert warnings
    assert all(reason in text for text in warnings)
    assert errors == []
    assert not window.batch_runner.is_running
    assert not window.has_unsaved_changes()


@pytest.mark.parametrize(
    ("stages", "reason"),
    [
        (_with_unknown_stage(3), MISSING),
        (_entries(*DEFAULT[:5]), "The project does not have the stage Output."),
        (_with_unknown_stage(5)[:6], "The project does not have the stage Output."),
        (
            [*_entries(*DEFAULT[:5]), StageListEntry(id=pipeline.output.id, version=2)],
            'This version does not have the stage "Output, version 2".',
        ),
    ],
    ids=["unknown stage", "no output", "unknown stage and no output", "newer output"],
)
def test_a_pdf_export_that_lacks_pages_no_batch_can_write_says_why(
    open_project, warnings, stages, reason
):
    window = open_project(stages)
    asked = []
    window.run_batch_prompt = lambda *args: asked.append(args)

    window.exportPdf()

    assert warnings == [f"The PDF was not exported.\n{reason}"]
    assert asked == []


def test_scans_the_default_profile_turns_stop_a_list_without_fix_orientation(
    open_project, monkeypatch, tmp_path, respond_to_modal
):
    window = open_project(_entries(*without(pipeline.fix_orientation)))
    new = tmp_path / "new"
    new.mkdir()
    shutil.copy(tmp_path / "page.png", new / "turned.png")
    window.project_files_dialog_factory = DialogFactory(new, ["turned.png"])
    turned = FixOrientationDefaults(image_rotation=OrthogonalRotation(degrees=90))
    monkeypatch.setattr(
        main_window_module,
        "active_default_params",
        lambda *_args: DefaultParams(fix_orientation=turned),
    )
    window.remove_pages_prompt = lambda _count, _parent: False

    respond_to_modal(accept=True)
    window.insert_images_at_end()
    settle(window)
    assert window.imageFrameLayout.currentWidget() is window.not_ready_widget
    assert "Rotated or trimmed scans: 1." in window.not_ready_widget.text()

    window.remove_pages(window.pages()[1:])
    settle(window)
    assert window.imageFrameLayout.currentWidget() is not window.not_ready_widget


def test_a_batch_the_runner_refuses_reports_the_reason_without_a_traceback(
    qtbot, tmp_path
):
    errors: list[str] = []
    sink = logger.add(errors.append, level="ERROR")
    runner = batch_runner.BatchRunner()
    try:
        with qtbot.waitSignal(runner.failed, timeout=RENDER_TIMEOUT_MS) as failed:
            runner.start(StageSequence(), [], tmp_path, stage_list=())
    finally:
        logger.remove(sink)

    assert failed.args == ["The stage list is empty."]
    assert errors == []


def test_without_split_pages_every_row_shows_a_whole_scan(open_project):
    window = open_project(_entries(*DEFAULT), SPREAD / "spread.tif")
    _show(window, FilterStage.DESKEW)
    assert len(window.pages()) == 2

    window.set_stage_list(_entries(*without(pipeline.split_pages)))
    settle(window)

    (page,) = window.pages()
    (entry,) = window.thumbnails.model._entries
    assert window.current_stage == FilterStage.DESKEW
    assert window.current_page == page
    assert page.sub_page == SubPage.SINGLE_PAGE
    assert entry.width == window.project.images[0].metadata.width
    key = str(int(FilterStage.DESKEW))
    size = window.thumbnails.model.picture_size
    thumbnail = window._render_page_thumbnail(page, key, size)
    assert thumbnail.width() > thumbnail.height()

    window.set_stage_list(_entries(*DEFAULT))
    settle(window)
    assert len(window.pages()) == 2


def test_the_list_stays_while_a_batch_runs(open_project, monkeypatch):
    window = open_project(_entries(*DEFAULT))
    running = property(lambda _runner: True)
    with monkeypatch.context() as patch:
        patch.setattr(batch_runner.BatchRunner, "is_running", running)

        assert not window.set_stage_list(_entries(*CONTENT_FIRST))

    assert window.project.stages == _entries(*DEFAULT)


@pytest.mark.parametrize("worker", ["page view", "thumbnails"])
def test_a_render_from_before_a_change_stores_no_size_for_a_page_that_left(
    open_project, hold_measuring, worker
):
    """The render is held where it stores the size, until the window waits for it."""
    window = open_project(_entries(*DEFAULT), SPREAD / "spread.tif")
    _show(window, FilterStage.PAGE_LAYOUT)
    left = window.current_page
    layout = window.stages.page_layout_filter.settings
    layout.set_params(left, MarginsParams(hard_margins_mm=Margins.uniform(7)))
    hold_measuring(window, worker)

    window.set_stage_list(_entries(*without(pipeline.split_pages)))
    settle(window)

    assert left not in window.pages()
    assert layout.get_params(left).content_size_mm == ContentSize()


def test_a_refused_change_cancels_the_render_and_starts_it_again(
    qtbot, open_project, hold_measuring, monkeypatch
):
    window = open_project(_entries(*DEFAULT))
    _show(window, FilterStage.PAGE_LAYOUT)
    hold_measuring(window, "page view")
    asked_again = []
    window.thumbnails.model.dataChanged.connect(lambda *_: asked_again.append(True))

    def refuse(*_args):
        assert not window.render_pending
        raise StageListError(Finding(Rule.EMPTY_LIST))

    monkeypatch.setattr(main_window_module, "change_stage_list", refuse)

    with (
        qtbot.waitSignal(window.renderer.render_done) as rendered,
        pytest.raises(StageListError),
    ):
        window.set_stage_list(_entries(*CONTENT_FIRST))
    settle(window)

    assert rendered.args[0] == window.current_page
    assert asked_again


def test_dropping_the_current_stage_shows_the_next_and_measures_the_pages_again(
    open_project,
):
    window = open_project(_entries(*DEFAULT))
    _show(window, FilterStage.PAGE_LAYOUT)
    _show(window, FilterStage.SELECT_CONTENT)
    layout = window.stages.page_layout_filter
    around_the_text = layout.get_aggregate_hard_size()

    assert window.set_stage_list(_entries(*without(pipeline.select_content)))

    assert window.current_stage == FilterStage.PAGE_LAYOUT
    assert layout.get_aggregate_hard_size().width_mm > around_the_text.width_mm
    assert window.has_unsaved_changes()


def test_a_thumbnail_is_kept_on_disk_for_the_stages_above_it_alone(open_project):
    window = open_project(_entries(*DEFAULT))
    _show(window, FilterStage.SELECT_CONTENT)

    def digest(stage: FilterStage, stage_list: tuple[Stage, ...]) -> str | None:
        return thumbnail_file_digest(
            window.pages(), window.stages, stage, stage_list=stage_list
        )

    for changed in (CONTENT_FIRST, without(pipeline.deskew)):
        split, content = FilterStage.PAGE_SPLIT, FilterStage.SELECT_CONTENT
        assert digest(split, changed) == digest(split, DEFAULT)
        assert digest(content, changed) != digest(content, DEFAULT)


def test_a_stage_works_in_the_view_of_the_stages_above_it(open_project):
    window = open_project(_entries(*CONTENT_FIRST))

    _show(window, FilterStage.DESKEW)
    _show(window, FilterStage.SELECT_CONTENT)
    assert window._panels.view.image_to_virtual.m12() == 0
    _show(window, FilterStage.PAGE_LAYOUT)
    assert window._panels.view.image_to_virtual.m12() != 0


def test_a_thumbnail_above_deskew_shows_the_unturned_page_with_the_box_on_it(
    open_project,
):
    window = open_project(_entries(*CONTENT_FIRST))
    (page,) = window.pages()
    window.stages.deskew_filter.set_manual_angle(page, 20.0)
    box = ContentBox(x=150, y=200, width=600, height=900)
    window.stages.select_content_filter.set_manual_content(page, box)

    key = str(int(FilterStage.SELECT_CONTENT))
    size = window.thumbnails.model.picture_size
    thumbnail = window._render_page_thumbnail(page, key, size)

    scan = window.project.images[0].metadata
    width, height = thumbnail.width(), thumbnail.height()
    assert width / height == pytest.approx(scan.width / scan.height, abs=0.01)
    rgb = thumbnail.convertToFormat(QtGui.QImage.Format.Format_RGB888)
    rows = np.frombuffer(rgb.constBits(), np.uint8).reshape(height, -1)
    pixels = rows[:, : 3 * width].reshape(height, width, 3)
    ys, xs = np.nonzero(np.ptp(pixels, axis=2) > 20)
    corners = (xs.min() / width, ys.min() / height, xs.max() / width, ys.max() / height)
    left, top = box.x / scan.width, box.y / scan.height
    right, bottom = box.right / scan.width, box.bottom / scan.height
    assert corners == pytest.approx((left, top, right, bottom), abs=0.03)


@pytest.mark.parametrize(
    ("stages", "message"),
    [
        (DEFAULT, '"Select Content" or "Margins"'),
        (CONTENT_FIRST, 'at "Margins"'),
        (without(pipeline.margins), None),
    ],
    ids=["default", "content first", "no margins"],
)
def test_output_waits_for_the_other_pages_only_when_margins_sizes_them(
    open_project, stages, message
):
    window = open_project(_entries(*stages), SPREAD / "spread.tif")

    _show(window, FilterStage.OUTPUT)

    waits = window.imageFrameLayout.currentWidget() is window.not_ready_widget
    assert waits is (message is not None)
    assert message is None or message in window.not_ready_widget.text()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("stages", "scan"),
    [
        (CONTENT_FIRST, None),
        (without(pipeline.deskew), None),
        (without(pipeline.split_pages), SPREAD / "spread.tif"),
    ],
    ids=["content first", "no deskew", "no split pages"],
)
def test_the_window_writes_the_files_the_command_line_writes(
    open_project, qtbot, monkeypatch, tmp_path, stages, scan
):
    monkeypatch.setattr(batch_runner, "pool_size", lambda _limit: 1)
    if scan is not None:
        scan = Path(shutil.copy(scan, tmp_path))
    window = open_project(_entries(*stages), scan)
    copy = tmp_path / "cli"
    copy.mkdir()
    for path in (*tmp_path.glob("*.png"), *tmp_path.glob("*.tif"), window.projectFile):
        shutil.copy(path, copy)
    for stage in pipeline.run_order(stages)[:-1]:
        _show(window, stage)

    with qtbot.waitSignal(window.batch_runner.finished, timeout=RENDER_TIMEOUT_MS):
        window._start_batch(window.pages())
    settle(window)
    report = run_project(copy / "book.ScanTailor", max_workers=1)

    (written,) = (tmp_path / "out").glob("*.tif")
    (by_cli,) = Path(report.output_directory).glob("*.tif")
    assert by_cli != written
    with Image.open(written) as ours, Image.open(by_cli) as theirs:
        assert ours.size == theirs.size
        assert ours.tobytes() == theirs.tobytes()
    _show(window, FilterStage.OUTPUT)
    shown = window._panels._stage_image
    assert (shown.shape[1], shown.shape[0]) == ours.size


@pytest.fixture
def questions(main_window: MainWindowManager) -> list[StageListQuestion]:
    """Collect the questions about a change of the list, answered with yes."""
    asked: list[StageListQuestion] = []
    main_window.stage_list_prompt = lambda *args: (
        asked.append(StageListQuestion(*args)) or True
    )
    return asked


def _texts(question: QtWidgets.QWidget) -> list[str]:
    return [label.text() for label in question.findChildren(QtWidgets.QLabel)]


def _state(window: MainWindowManager) -> tuple[str, bool]:
    return window._state_snapshot(), window.modified


def _select(window: MainWindowManager, stage: FilterStage) -> None:
    window._select_stage(stage)
    settle(window)


def test_a_move_says_how_many_pages_change_and_can_be_undone_and_made_again(
    open_project, questions
):
    window = open_project(_entries(*DEFAULT))
    _select(window, FilterStage.PAGE_LAYOUT)
    _select(window, FilterStage.SELECT_CONTENT)
    assert window.save_project()
    before = _state(window)

    window.filterList.up_button.click()
    settle(window)

    (question,) = questions
    texts = _texts(question)
    assert texts[0] == "Move Select Content?"
    assert texts[texts.index("Pages that change") + 1] == "up to 1"
    filled = [
        button
        for button in question.findChildren(QtWidgets.QPushButton)
        if button.isDefault()
    ]
    assert [button.text() for button in filled] == ["Move"]
    assert _rows(window)[2:4] == ["Select Content", "Deskew"]
    assert window.current_stage == FilterStage.SELECT_CONTENT
    assert "Select Content moved." in window.message_bar.label.text()
    after = _state(window)
    assert after != before

    window.message_bar.action_button.click()
    settle(window)
    assert _state(window) == before
    assert _rows(window)[2:4] == ["Deskew", "Select Content"]

    window.actionRedo.trigger()
    settle(window)
    assert _state(window) == after
    assert _rows(window)[2:4] == ["Select Content", "Deskew"]


def _mark(window: MainWindowManager) -> PageStatus:
    """Return the status the only thumbnail shows."""
    return window.thumbnails.model.index(0).data(StatusRole)


def test_the_mark_of_a_page_follows_batches_the_list_undo_redo_and_the_settings(
    open_project, qtbot, monkeypatch
):
    monkeypatch.setattr(batch_runner, "pool_size", lambda _limit: 1)
    window = open_project(_entries(*DEFAULT))
    _select(window, FilterStage.OUTPUT)
    settings = ApplicationSettings.get_instance()

    def run_batch() -> None:
        with qtbot.waitSignal(window.batch_runner.finished, timeout=RENDER_TIMEOUT_MS):
            window._start_batch(window.pages())

    def move() -> None:
        window._change_with_undo(_entries(*CONTENT_FIRST), (), "", tone_of())

    def compress_otherwise() -> None:
        settings.tiff_bw_compression = TiffCompression.NONE
        window._apply_thumbnail_settings(settings)

    done, stale = PageStatus.UP_TO_DATE, PageStatus.OUT_OF_DATE
    assert _mark(window) == PageStatus.MISSING
    for step, expected in (
        (run_batch, done),
        (move, stale),
        (window.actionUndo.trigger, done),
        (window.actionRedo.trigger, stale),
        (run_batch, done),
        (compress_otherwise, stale),
    ):
        step()
        settle(window)
        assert _mark(window) == expected


def test_undo_and_redo_check_no_page_a_second_time(open_project, monkeypatch):
    window = open_project(_entries(*DEFAULT))
    _select(window, FilterStage.DESKEW)
    window._change_with_undo(_entries(*CONTENT_FIRST), (), "", tone_of())
    settle(window)
    checked = []
    real = page_status.is_settled
    monkeypatch.setattr(
        page_status, "is_settled", lambda *args: checked.append(1) or real(*args)
    )

    for step in (window.actionUndo, window.actionRedo, window.actionUndo):
        step.trigger()
        settle(window)

    assert checked == []


def test_the_mark_goes_when_the_view_has_processed_the_page(open_project, monkeypatch):
    window = open_project(_entries(*DEFAULT))
    # A thumbnail that renders would process the page as well.
    monkeypatch.setattr(window.thumbnails.model, "_thumbnail", lambda _page: None)

    window._select_stage(FilterStage.DESKEW)
    window.thumbnails.model._check_some_pages()
    before = _mark(window)
    settle(window)

    assert (before, _mark(window)) == (PageStatus.MISSING, PageStatus.UP_TO_DATE)


def test_a_change_the_user_declines_changes_nothing(open_project, questions):
    window = open_project(_entries(*DEFAULT))
    _select(window, FilterStage.SELECT_CONTENT)
    before = _state(window)
    window.stage_list_prompt = lambda *_args: False

    window.filterList.up_button.click()
    window.filterList.leave_out_button.click()
    settle(window)

    assert _state(window) == before
    assert _rows(window)[2:4] == ["Deskew", "Select Content"]
    assert not window.message_bar.isVisible()


def test_a_question_does_not_stay_in_the_window_once_answered(
    open_project, monkeypatch
):
    asked = []
    monkeypatch.setattr(StageListQuestion, "exec", lambda self: asked.append(1) or 0)
    window = open_project(_entries(*DEFAULT))
    _show(window, FilterStage.PAGE_LAYOUT)

    window.filterList.leave_out_button.click()
    QtCore.QCoreApplication.sendPostedEvents(
        None, QtCore.QEvent.Type.DeferredDelete.value
    )

    assert asked == [1]
    assert window.ui.findChildren(StageListQuestion) == []


def test_a_change_that_alters_no_page_asks_nothing(open_project, questions):
    window = open_project(_entries(*CONTENT_FIRST))
    _select(window, FilterStage.OUTPUT)
    _select(window, FilterStage.PAGE_LAYOUT)

    window.filterList.up_button.click()
    settle(window)

    assert questions == []
    assert _rows(window)[2:5] == ["Select Content", "Margins", "Deskew"]
    assert window.message_bar.label.text() == (
        "Margins moved. Margins runs after Deskew."
    )


def test_a_refused_change_says_why_without_a_question(open_project, questions):
    window = open_project(_entries(*DEFAULT))
    before = _state(window)
    entries = _entries(*DEFAULT[1:4], DEFAULT[0], *DEFAULT[4:])
    change = StageListChange(ChangeKind.MOVE, DEFAULT[0].named, entries)

    window.filterList.change_requested.emit(change)

    assert questions == []
    assert _state(window) == before
    assert window.message_bar.label.text() == (
        "Split Pages needs the turn from Fix Orientation, which is further down. "
        "Move Split Pages below Fix Orientation."
    )
    assert not window.message_bar.action_button.isVisible()


def test_a_change_that_would_move_boxes_is_refused_without_offering_a_reset(
    open_project, questions
):
    newer = StageListEntry(id=pipeline.deskew.id, version=2)
    window = open_project([*_entries(*DEFAULT[:2]), newer, *_entries(*DEFAULT[3:])])
    drawn = SelectContentParams(
        content_box=ContentBox(x=150, y=200, width=600, height=900),
        content_detection_mode=ContentDetectionMode.MANUAL,
    )
    window.stages.select_content_filter.set_params(window.pages()[0], drawn)
    listed = window.project.stages
    window._select_stage_row(2)

    window.filterList.leave_out_button.click()

    assert questions == []
    assert window.project.stages == listed
    assert window.message_bar.label.text() == (
        "Scans whose content boxes would move: 1. This version cannot read the "
        "settings of Deskew, version 2, which the place of a box depends on."
    )


def test_leaving_fix_orientation_out_resets_the_turned_scans_in_one_step(
    open_project, questions
):
    window = open_project(_entries(*DEFAULT))
    scan = window.project.images[0].id
    turned = OrthogonalRotation(degrees=90)
    window.stages.fix_orientation_filter.set_rotation(scan, turned)
    _select(window, FilterStage.PAGE_SPLIT)
    _select(window, FilterStage.FIX_ORIENTATION)
    assert window.save_project()
    before = _state(window)

    window.filterList.leave_out_button.click()
    settle(window)

    texts = _texts(questions[0])
    assert texts[texts.index("Scans that are reset") + 1] == "1"
    assert _rows(window)[0] == "Split Pages"
    reset = window.stages.fix_orientation_filter.get_rotation(scan)
    assert reset == OrthogonalRotation()
    assert window.imageFrameLayout.currentWidget() is window._panels.view

    window.actionUndo.trigger()
    settle(window)
    assert _state(window) == before
    assert window.stages.fix_orientation_filter.get_rotation(scan) == turned


def test_turned_scans_can_be_reset_where_fix_orientation_is_out_of_the_list(
    open_project,
):
    window = open_project(_entries(*without(pipeline.fix_orientation)))
    scan = window.project.images[0].id
    window.stages.fix_orientation_filter.set_rotation(
        scan, OrthogonalRotation(degrees=90)
    )
    window._recheck_stage_list()
    settle(window)
    button = window.not_ready_widget.reset_button
    assert button.isVisibleTo(window.not_ready_widget)

    button.click()
    settle(window)
    assert window.imageFrameLayout.currentWidget() is window._panels.view

    window.actionUndo.trigger()
    settle(window)
    assert window.imageFrameLayout.currentWidget() is window.not_ready_widget


def test_an_edit_ends_the_offer_to_undo_as_undo_would_take_it_back_too(
    open_project, questions
):
    window = open_project(_entries(*DEFAULT))
    _select(window, FilterStage.SELECT_CONTENT)
    window.filterList.up_button.click()
    settle(window)
    assert window.actionUndo.isEnabled()

    window._panels._on_content_rect_set(QtCore.QRectF(150, 200, 600, 900))
    settle(window)

    assert not window.actionUndo.isEnabled()
    assert not window.message_bar.isVisible()


def _edit_zones(window: MainWindowManager) -> None:
    window._panels.view.zones_changed.emit()


def _bend_page(window: MainWindowManager) -> None:
    edges = DistortionModelSpec(top=((0, 0), (90, 5)), bottom=((0, 90), (90, 90)))
    window._panels.view.distortion_model_changed.emit(edges)


def _move_depth_on_the_dewarping_tab(window: MainWindowManager) -> None:
    options = window._panels.options
    options.set_dewarping_tab_active(True)
    options._depth_slider.setValue(options._depth_slider.value() + 1)


EDITS: tuple[tuple[FilterStage, Callable[[MainWindowManager], object]], ...] = (
    (
        FilterStage.FIX_ORIENTATION,
        lambda window: window._panels.options._trim_enabled_check.toggle(),
    ),
    (
        FilterStage.DESKEW,
        lambda window: window._panels.options._auto_oblique_check.toggle(),
    ),
    (
        FilterStage.PAGE_LAYOUT,
        lambda window: window._panels.options._auto_margins_check.toggle(),
    ),
    (
        FilterStage.PAGE_LAYOUT,
        lambda window: window.apply_to_pages(
            FilterStage.PAGE_LAYOUT, window.pages(), part="margins"
        ),
    ),
    (FilterStage.OUTPUT, _edit_zones),
    (FilterStage.OUTPUT, _bend_page),
    (FilterStage.OUTPUT, _move_depth_on_the_dewarping_tab),
    (
        FilterStage.OUTPUT,
        lambda window: window._panels.options._window_size_spinbox.stepUp(),
    ),
    (FilterStage.OUTPUT, lambda window: window.toggleTwoPageSpreadReadingOrder()),
    (
        FilterStage.OUTPUT,
        lambda window: (
            window.save_project() and window.open_project_file(Path(window.projectFile))
        ),
    ),
)
"""What stores something in the project, each with the stage it is done at."""


def test_whatever_stores_an_edit_ends_the_offer_to_undo_at_once(open_project):
    window = open_project(_entries(*DEFAULT))

    kept = []
    for number, (stage, edit) in enumerate(EDITS):
        _select(window, stage)
        window._undo.offer(copy_with_settings(window.project, window.stages))
        edit(window)
        if window._undo.step is not None:
            kept.append(number)
    settle(window)

    assert kept == []


def test_the_start_of_a_batch_ends_the_offer_to_undo(open_project, monkeypatch):
    window = open_project(_entries(*DEFAULT))
    _select(window, FilterStage.OUTPUT)
    window._undo.offer(copy_with_settings(window.project, window.stages))
    monkeypatch.setattr(window.batch_runner, "start", lambda *_args, **_options: None)

    window.startBatchProcessing()

    assert not window.actionUndo.isEnabled()


def test_undo_in_a_text_field_leaves_the_stage_list_alone(
    open_project, questions, qtbot
):
    window = open_project(_entries(*DEFAULT))
    _select(window, FilterStage.PAGE_LAYOUT)
    window.filterList.up_button.click()
    settle(window)
    moved = _rows(window)
    field = window._panels.options._top_spinbox
    field.setFocus()
    control = QtCore.Qt.KeyboardModifier.ControlModifier

    qtbot.keyClick(field, QtCore.Qt.Key.Key_Z, control)
    assert _rows(window) == moved
    assert window.actionUndo.isEnabled()

    qtbot.keyClick(window.filterList, QtCore.Qt.Key.Key_Z, control)
    settle(window)
    assert _rows(window) != moved


def test_a_stage_left_out_is_offered_below_the_list_and_returns_to_its_place(
    open_project, questions, qtbot
):
    window = open_project(_entries(*DEFAULT))
    assert not window.left_out_stages.isVisibleTo(window.ui)
    _select(window, FilterStage.DESKEW)

    window.filterList.leave_out_button.click()
    settle(window)

    assert "Pages keep their skew." in _texts(questions[0])
    (button,) = window.left_out_stages.buttons
    assert button.accessibleName() == "Add Deskew back"
    button.setFocus()
    qtbot.keyClick(button, QtCore.Qt.Key.Key_Space)
    settle(window)
    assert window.project.stages == _entries(*DEFAULT)
    assert not window.left_out_stages.isVisibleTo(window.ui)
    assert window.current_stage == FilterStage.DESKEW
    assert window.filterList.hasFocus()
    qtbot.keyClick(window.filterList, QtCore.Qt.Key.Key_Delete)
    settle(window)
    assert window.current_stage == FilterStage.SELECT_CONTENT

    window.message_bar.action_button.setFocus()
    qtbot.keyClick(window.message_bar.action_button, QtCore.Qt.Key.Key_Space)
    settle(window)

    assert window.current_stage == FilterStage.DESKEW
    assert window.filterList.hasFocus()


def test_a_stage_this_version_lacks_can_be_left_out_and_added_back(
    open_project, questions
):
    window = open_project(_with_unknown_stage(5, writes=("measurement/words",)))
    listed = window.project.stages
    page = window.pages()[0]
    words = StageParamsEntry(page=page, params={"words": 3})
    window.project.unlisted_params["st-text-recognition"] = [words]
    window._select_stage_row(5)

    window.filterList.leave_out_button.click()
    settle(window)

    assert questions[0].windowTitle() == "Leave Out text recognition"
    assert "Its settings stay in the project." in _texts(questions[0])
    (button,) = window.left_out_stages.buttons
    button.click()
    settle(window)
    assert sorted(window.project.stages, key=str) == sorted(listed, key=str)
    assert window.current_stage is None


def test_a_list_without_output_says_that_nothing_writes_the_page(
    open_project, questions
):
    window = open_project(_entries(*DEFAULT))
    _select(window, FilterStage.OUTPUT)

    window.filterList.leave_out_button.click()
    settle(window)

    assert "No stage writes the page, so there is nothing to export." in _texts(
        questions[0]
    )
    assert _rows(window)[-1] == "Margins"


def test_boxes_reach_the_stages_below_a_missing_one_that_was_selected_on_the_way(
    open_project, monkeypatch
):
    listed = _with_unknown_stage(4, writes=("measurement/words",))
    window = open_project(listed)
    _select(window, FilterStage.SELECT_CONTENT)
    passed = []
    monkeypatch.setattr(
        main_window_module.propagation,
        "propagate_content_boxes",
        lambda *_args: passed.append(True),
    )

    window._select_stage_row(4)
    _select(window, FilterStage.PAGE_LAYOUT)

    assert passed == [True]
