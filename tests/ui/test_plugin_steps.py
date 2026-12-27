"""Plugin steps below the stages, from adding one to the exported text."""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from pytestqt.qtbot import QtBot
from scantailor_plugin import Box, Color, Line, Word

from scantailor.app.ui import theme
from scantailor.app.ui.dialogs.add_step import AddStepDialog
from scantailor.app.ui.dialogs.apply_to import StepPagesDialog
from scantailor.app.ui.dialogs.batch_progress import BatchProgressDialog
from scantailor.app.ui.icons import IconLabel
from scantailor.app.ui.image_views.words import WordsPageView
from scantailor.app.ui.MainWindow import MainWindowManager, SaveChoice
from scantailor.app.ui.options_widgets.plugin_form import PluginForm
from scantailor.app.ui.theme.tokens import DARK, LIGHT
from scantailor.app.ui.thumbnails.model import IncompleteRole, UnusedRole
from scantailor.app.ui.widgets.collapsible_group_box import CollapsibleGroupBox
from scantailor.app.ui.widgets.stage_list_view import FIRST_STEP_ROW
from scantailor.core.plugins.cache import ResultCache
from scantailor.core.plugins.registry import PluginRegistry
from scantailor.core.plugins.runner import StepResult
from scantailor.core.project import PluginStep
from scantailor.core.propagation import ApplyScope
from scantailor.core.stage_sequence import FilterStage
from scantailor.filters.page_split.layout_type import LayoutType
from tests.core.fake_plugin import (
    enabled_plugin,
    install_plugin,
    switch_plugin,
    write_fake_plugin,
    write_output_page,
)
from tests.ui.conftest import flush_events

TIMEOUT_MS = 60_000


@pytest.fixture
def plugin(tmp_path: Path, isolated_application_settings: Path) -> str:
    """Install and enable the fake plugin.

    Returns:
        str: Its id.
    """
    return install_plugin(write_fake_plugin(tmp_path / "plugin")).id


@pytest.fixture
def other(tmp_path: Path, isolated_application_settings: Path) -> str:
    """Install and enable a second one.

    Returns:
        str: Its id.
    """
    folder = write_fake_plugin(tmp_path / "other", plugin_id="other-words")
    return install_plugin(folder).id


@pytest.fixture
def window(plugin: str, project_window: MainWindowManager) -> MainWindowManager:
    """Return a window whose project has an output file per page, and the plugin."""
    assert project_window.project is not None
    project_window.project.output_directory.mkdir(parents=True, exist_ok=True)
    for file in project_window._output_files().values():
        write_output_page(file)
    return project_window


@pytest.fixture
def warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Collect the texts of warnings instead of showing them.

    Returns:
        list[str]: Filled as they appear.
    """
    shown: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *args: shown.append(args[2])
    )
    return shown


def choose(window: MainWindowManager, *steps: PluginStep) -> None:
    """Give the project plugin steps and select the last one.

    Args:
        window (MainWindowManager): The window.
        *steps (PluginStep): The steps.
    """
    assert window.project is not None
    window.project.plugin_steps = list(steps)
    window._refresh_steps()
    window._select_step(len(steps) - 1)


def rows(window: MainWindowManager) -> list[str]:
    """Return the names of the step rows.

    Args:
        window (MainWindowManager): The window.

    Returns:
        list[str]: One per step.
    """
    model = window.filterList.model()
    return [
        model.index(row, 0).data() for row in range(FIRST_STEP_ROW, model.rowCount())
    ]


def shown_text(window: MainWindowManager) -> str:
    """Return what the panel below the page says.

    Args:
        window (MainWindowManager): The window, at a step.

    Returns:
        str: The text.
    """
    text = window.ui.findChild(QtWidgets.QTextEdit, "foundText")
    assert text is not None
    return text.toPlainText()


def batch_dialog(window: MainWindowManager) -> BatchProgressDialog:
    """Return the batch window.

    Args:
        window (MainWindowManager): The window after a batch.

    Returns:
        BatchProgressDialog: Its dialog.
    """
    assert isinstance(window.batch_dialog, BatchProgressDialog)
    return window.batch_dialog


def click(window: MainWindowManager, name: str) -> None:
    """Click a button of the options panel.

    Args:
        window (MainWindowManager): The window, at a step.
        name (str): The button's object name.
    """
    button = window.ui.findChild(QtWidgets.QAbstractButton, name)
    assert button is not None
    button.click()


def marks(window: MainWindowManager) -> list[str]:
    """Return how the thumbnail of each page is marked.

    Args:
        window (MainWindowManager): The window.

    Returns:
        list[str]: "faded", "?" or nothing, in the project's order.
    """
    model = window.thumbnails.model
    found = []
    for page in window.pages():
        index = model.index(model.row_of(page))
        assert not (index.data(UnusedRole) and index.data(IncompleteRole))
        faded = "faded" if index.data(UnusedRole) else ""
        found.append("?" if index.data(IncompleteRole) else faded)
    return found


def test_the_plugins_heading_and_its_button_show_only_while_a_project_is_open(
    qtbot, isolated_application_settings, project_window
):
    window = project_window
    window.ui.show()
    qtbot.waitExposed(window.ui)
    add = window.filterList.findChild(QtWidgets.QToolButton, "addPluginStep")
    heading = window.filterList.model().index(FIRST_STEP_ROW - 1, 0)

    assert heading.data() == "Plugins"
    assert not heading.flags() & QtCore.Qt.ItemFlag.ItemIsSelectable
    assert rows(window) == []
    assert add.isVisible()

    window._close_project_without_saving()
    assert window.filterList.model().rowCount() == len(FilterStage)
    assert not add.isVisible()


def test_adding_a_plugin_makes_it_a_selected_step(monkeypatch, window, plugin):
    monkeypatch.setattr(AddStepDialog, "exec", lambda _: AddStepDialog.Accepted)

    click(window, "addPluginStep")

    assert window.project.plugin_steps == [PluginStep(plugin=plugin)]
    assert window.has_unsaved_changes()
    assert rows(window) == ["Fake words"]
    assert window.filterList.currentIndex().row() == FIRST_STEP_ROW


def test_the_dialog_offers_only_plugins_that_can_become_a_step(qtbot, tmp_path):
    used, image, free = (
        enabled_plugin(write_fake_plugin(tmp_path / "used")),
        enabled_plugin(write_fake_plugin(tmp_path / "image", "image_kind")),
        enabled_plugin(write_fake_plugin(tmp_path / "free", plugin_id="free-words")),
    )
    dialog = AddStepDialog([used, image, free], {used.id})
    qtbot.addWidget(dialog)
    listed = dialog.findChild(QtWidgets.QListWidget, "stepPlugins")

    items = [listed.item(row) for row in range(listed.count())]
    assert [bool(item.flags()) for item in items] == [False, False, True]
    signs = [listed.itemWidget(item).findChildren(IconLabel) for item in items]
    assert [len(sign) for sign in signs] == [0, 1, 0]
    spoken = [item.data(QtCore.Qt.ItemDataRole.AccessibleTextRole) for item in items]
    assert ["Warning: " in text for text in spoken] == [False, True, False]
    assert dialog.plugin_id() == "free-words"


def test_the_dialog_leads_to_the_plugins_page_when_none_is_enabled(qtbot):
    dialog = AddStepDialog([], ())
    qtbot.addWidget(dialog)
    assert not dialog.findChild(QtWidgets.QPushButton, "addStep").isEnabled()

    with qtbot.waitSignal(dialog.plugins_requested):
        dialog.findChild(QtWidgets.QPushButton, "addFromFolder").click()

    assert dialog.result() == AddStepDialog.Rejected


def test_moving_a_step_keeps_it_selected_with_its_settings(window, plugin, other):
    mine = PluginStep(plugin=plugin, settings={"word": "mine"}, pages=[])
    choose(window, PluginStep(plugin=other), mine)

    click(window, "moveStepUp")

    assert window.project.plugin_steps == [mine, PluginStep(plugin=other)]
    assert window.filterList.currentIndex().row() == FIRST_STEP_ROW
    assert window.ui.findChild(QtWidgets.QLineEdit, "word").text() == "mine"
    assert marks(window) == ["faded"] * 3


def test_moving_a_step_that_is_not_shown_shows_it(window, plugin, other):
    choose(window, PluginStep(plugin=other), PluginStep(plugin=plugin))

    window.filterList.move_step_requested.emit(0, 1)

    assert [step.plugin for step in window.project.plugin_steps] == [plugin, other]
    assert window.filterList.currentIndex().row() == FIRST_STEP_ROW + 1
    assert window._step_panels.step == 1
    assert window.has_unsaved_changes()


def test_no_step_can_be_moved_while_a_plugin_runs(qtbot: QtBot, window, plugin, other):
    choose(window, PluginStep(plugin=other), PluginStep(plugin=plugin))
    before = list(window.project.plugin_steps)

    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS):
        click(window, "runStepOnPage")
        click(window, "moveStepUp")
    assert window.project.plugin_steps == before

    click(window, "moveStepUp")
    assert window.project.plugin_steps == before[::-1]


def test_removing_steps_ends_at_the_output_stage(window, plugin, other):
    choose(window, PluginStep(plugin=plugin), PluginStep(plugin=other))

    click(window, "removeStep")
    assert window.project.plugin_steps == [PluginStep(plugin=plugin)]
    assert window.filterList.currentIndex().row() == FIRST_STEP_ROW

    click(window, "removeStep")
    assert window.project.plugin_steps == []
    assert window._panels.stage == FilterStage.OUTPUT


def test_editing_a_setting_stores_it_in_the_project(window, plugin):
    choose(window, PluginStep(plugin=plugin))

    word = window.ui.findChild(QtWidgets.QLineEdit, "word")
    word.setText("other")
    word.editingFinished.emit()

    assert window.project.plugin_steps == [
        PluginStep(plugin=plugin, settings={"word": "other"})
    ]


def test_a_path_setting_is_stored_on_this_computer_and_not_in_the_project(
    window, plugin
):
    choose(window, PluginStep(plugin=plugin))

    program = window.ui.findChild(QtWidgets.QLineEdit, "program")
    program.setText("mine")
    program.editingFinished.emit()

    assert window.project.plugin_steps == [PluginStep(plugin=plugin)]
    assert PluginRegistry.load().find(plugin).paths == {"program": "mine"}


def test_running_a_step_on_a_page_shows_its_words_until_a_setting_changes(
    qtbot: QtBot, window, plugin
):
    choose(window, PluginStep(plugin=plugin))
    assert shown_text(window) == "The plugin has not run on this page."

    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS):
        click(window, "runStepOnPage")
    assert shown_text(window) == "hello"

    word = window.ui.findChild(QtWidgets.QLineEdit, "word")
    word.setText("other")
    word.editingFinished.emit()
    assert shown_text(window) == "The plugin has not run on this page."


def test_a_saved_setting_the_plugin_does_not_accept_shows_its_default_and_is_kept(
    window, plugin
):
    saved = {"on_second_page": "sing", "language": "eng"}
    choose(window, PluginStep(plugin=plugin, settings=saved))

    box = window.ui.findChild(QtWidgets.QComboBox, "on_second_page")
    assert box.currentText() == "read"
    assert not window.ui.findChild(QtWidgets.QPushButton, "runStepOnPage").isHidden()

    word = window.ui.findChild(QtWidgets.QLineEdit, "word")
    word.setText("other")
    word.editingFinished.emit()
    assert window.project.plugin_steps[0].settings == saved | {"word": "other"}


def test_debug_mode_shows_the_images_of_the_plugin_in_tabs(qtbot, window, plugin):
    choose(window, PluginStep(plugin=plugin))
    window.actionDebug.setChecked(True)
    tabs = window.debug_image_tabs

    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS):
        click(window, "runStepOnPage")

    assert window.imageFrameLayout.currentWidget() is tabs
    titles = [tabs.tabText(index) for index in range(tabs.count())]
    assert titles[0] == "Main"
    assert [title.startswith("page ") for title in titles[1:]] == [True]
    tabs.setCurrentIndex(1)
    assert not tabs.currentWidget().view.image.isNull()
    assert shown_text(window) == "hello"

    window.actionDebug.setChecked(False)
    assert window.imageFrameLayout.currentWidget() is window._step_panels.view


def test_settings_collapsed_during_a_change_of_plugins_can_be_expanded(
    qtbot: QtBot, window, plugin
):
    choose(window, PluginStep(plugin=plugin))
    window.ui.show()
    qtbot.waitExposed(window.ui)
    group = window.ui.findChild(CollapsibleGroupBox, "stepSettings")
    group.set_collapsed(True)

    form = window.ui.findChild(PluginForm)
    with qtbot.waitSignal(form.destroyed):
        window._refresh_steps()
    form = window.ui.findChild(PluginForm)
    assert not form.isVisibleTo(group)
    group.set_collapsed(False)

    assert form.isVisibleTo(group)


def test_a_failure_after_a_batch_is_shown_although_its_window_is_still_open(
    qtbot: QtBot, window, plugin, warnings
):
    choose(window, PluginStep(plugin=plugin))
    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS):
        window.startBatchProcessing()

    window.plugin_steps.finished.emit([StepResult(problem="broken")])

    assert warnings == ["broken"]


def test_a_batch_from_a_step_writes_the_pages_and_then_reads_them(
    qtbot: QtBot, plugin, project_window
):
    window = project_window
    choose(window, PluginStep(plugin=plugin, settings={"on_second_page": "fail"}))

    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS):
        window.startBatchProcessing()

    assert not window.batch_is_running
    assert all(file.is_file() for file in window._output_files().values())
    dialog = batch_dialog(window)
    assert dialog.step_lines() == ["Fake words: 2 done, 1 failed"]
    assert shown_text(window) == "hello"
    window.goNextPage()
    reason = shown_text(window).removeprefix("The plugin failed: ")
    assert reason.startswith("plugin.py:")
    assert reason.endswith("in find_words: RuntimeError: no engine")
    failure = f"Fake words: failed on page_002.tif ({reason})"
    assert dialog.result_lines()[-1] == failure


def test_a_batch_that_splits_a_page_reads_both_halves(
    qtbot: QtBot, plugin, project_window
):
    window = project_window
    choose(window, PluginStep(plugin=plugin))
    pages = window.project.get_pages()
    window.stages.page_split_filter.set_layout_type(pages[0], LayoutType.TWO_PAGES)

    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS) as finished:
        window.startBatchProcessing()

    assert len(window.project.get_pages()) == len(pages) + 1
    assert set(finished.args[0][0].lines) == set(window._output_files().values())


def test_the_last_page_is_hidden_until_the_next_one_has_loaded(qtbot: QtBot, tmp_path):
    view = WordsPageView()
    qtbot.addWidget(view)
    view.show_page(None)
    assert view.image_view.isHidden()
    first, second = (write_output_page(tmp_path / f"{n}.tif") for n in (1, 2))
    with qtbot.waitSignal(view._signals.done, timeout=TIMEOUT_MS):
        view.show_page(first)
    flush_events()
    assert not view.image_view.isHidden()

    with qtbot.waitSignal(view._signals.done, timeout=TIMEOUT_MS):
        view.show_page(second)
        assert view.image_view.isHidden()


def test_a_plugin_that_cannot_start_is_named_and_the_batch_ends(
    qtbot: QtBot, window, plugin
):
    choose(window, PluginStep(plugin=plugin))
    folder = PluginRegistry.load().find(plugin).folder
    switch_plugin(folder, error="broken")

    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS):
        window.startBatchProcessing()

    dialog = batch_dialog(window)
    assert dialog.step_lines() == ["Fake words: Cannot run"]
    assert "broken" in dialog.result_lines()[-1]
    assert not window.batch_is_running
    assert window.filterList.isEnabled()


def test_a_batch_from_output_does_not_start_the_plugin(qtbot: QtBot, window, plugin):
    choose(window, PluginStep(plugin=plugin))
    window._select_stage_row(int(FilterStage.OUTPUT))

    with qtbot.waitSignal(window.batch_runner.finished, timeout=TIMEOUT_MS):
        window.startBatchProcessing()

    assert not window.batch_is_running
    assert not window.plugin_steps.is_running


def test_stopping_ends_a_plugin_that_does_not_answer(qtbot: QtBot, window, plugin):
    choose(window, PluginStep(plugin=plugin, settings={"on_second_page": "hang"}))
    with qtbot.waitSignal(
        window.plugin_steps.progress,
        check_params_cb=lambda _, p: p.done,
        timeout=TIMEOUT_MS,
    ):
        window.startBatchProcessing()

    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS) as finished:
        window.batch_dialog.stop_requested.emit()

    assert finished.args[0][0].cancelled
    assert not window.batch_is_running
    assert window.filterList.isEnabled()


def test_closing_the_project_ends_a_running_step(
    qtbot: QtBot, window, plugin, warnings
):
    choose(window, PluginStep(plugin=plugin, settings={"on_second_page": "hang"}))
    window.modified = False
    window.save_prompt = lambda: SaveChoice.DISCARD
    with qtbot.waitSignal(
        window.plugin_steps.progress,
        check_params_cb=lambda _, p: p.done,
        timeout=TIMEOUT_MS,
    ):
        window.startBatchProcessing()

    window.closeProject()

    assert window.project is None
    assert not window.plugin_steps.is_running
    assert not window.batch_is_running
    assert warnings == []


def test_a_batch_runs_the_steps_up_to_the_selected_one(
    qtbot: QtBot, window, plugin, other
):
    choose(window, PluginStep(plugin=other), PluginStep(plugin=plugin))
    window._select_step(0)

    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS) as done:
        window.startBatchProcessing()

    assert len(done.args[0]) == 1
    window._select_step(1)
    assert shown_text(window) == "The plugin has not run on this page."


def test_only_a_batch_writes_the_file_for_the_whole_book_and_names_it(
    qtbot: QtBot, window, tmp_path
):
    writer = install_plugin(write_fake_plugin(tmp_path / "writer", "hocr_writer"))
    choose(window, PluginStep(plugin=writer.id))
    book = Path("plugins", "hocr-writer", "book.html")

    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS):
        click(window, "runStepOnPage")
    assert not (window.project.output_directory / book).exists()

    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS):
        window.startBatchProcessing()
    assert batch_dialog(window).result_lines()[-1] == f"hOCR writer: wrote {book}"
    assert (window.project.output_directory / book).is_file()


def test_a_project_with_a_missing_plugin_opens_and_says_which(
    isolated_application_settings, project_window, warnings
):
    choose(project_window, PluginStep(plugin="gone"))
    assert rows(project_window) == ["gone"]

    project_window.startBatchProcessing()

    problem = project_window.ui.findChild(QtWidgets.QLabel, "stepProblem")
    assert problem.text() == "The plugin gone is not installed."
    assert warnings == [problem.text()]
    assert not project_window.batch_is_running


def test_a_plugin_turned_off_after_it_was_chosen_says_so(window, plugin):
    choose(window, PluginStep(plugin=plugin))
    with PluginRegistry.changing() as registry:
        registry.set_enabled(plugin, False)

    window._refresh_steps()

    problem = window.ui.findChild(QtWidgets.QLabel, "stepProblem")
    assert problem.text() == "The plugin Fake words is turned off."


def test_the_exported_pdf_carries_the_words_of_the_plugin(
    qtbot: QtBot, window, plugin, respond_to_modal: Callable[..., None], tmp_path
):
    choose(window, PluginStep(plugin=plugin, settings={"on_second_page": "fail"}))
    respond_to_modal(accept=True)

    with qtbot.waitSignal(window.pdf_job.finished, timeout=TIMEOUT_MS):
        window.exportPdf()

    result = window.last_pdf_export
    assert (result.text_pages, result.plugin_failures) == (2, 1)
    with pdfium.PdfDocument(result.out_path) as document:
        assert document[0].get_textpage().get_text_range() == "hello"


def label(window: MainWindowManager, name: str) -> QtWidgets.QLabel:
    """Find a label of the options panel.

    Args:
        window (MainWindowManager): The window, at a step.
        name (str): The label's object name.

    Returns:
        QtWidgets.QLabel: The label.
    """
    found = window.ui.findChild(QtWidgets.QLabel, name)
    assert found is not None
    return found


def test_the_thumbnails_show_which_pages_a_step_uses_and_has_run_on(
    qtbot: QtBot, window, plugin
):
    window._select_stage_row(int(FilterStage.OUTPUT))
    of_the_stage = marks(window)
    choose(window, PluginStep(plugin=plugin, pages=window.pages()[1:]))
    assert marks(window) == ["faded", "?", "?"]
    assert label(window, "stepPages").text() == "2 of 3 pages, 2 not run yet"

    window.goNextPage()
    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS):
        click(window, "runStepOnPage")
    assert marks(window) == ["faded", "", "?"]
    assert label(window, "stepPages").text() == "2 of 3 pages, 1 not run yet"

    window.thumbnails.set_order(1)
    first, second, third = window.pages()
    assert window.thumbnails.pages() == [first, second, third]
    window.thumbnails.set_sort_reversed(True)
    assert window.thumbnails.pages()[0] == third

    window._select_stage_row(int(FilterStage.OUTPUT))
    assert marks(window) == of_the_stage == ["?", "?", "?"]


def test_a_page_is_marked_again_when_its_result_no_longer_applies(
    qtbot: QtBot, window, plugin
):
    choose(window, PluginStep(plugin=plugin))
    window.thumbnails.view.selectAll()
    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS):
        click(window, "runStepOnPage")
    assert marks(window) == ["", "", ""]
    assert label(window, "stepPages").text() == "All pages"

    window.plugin_steps.change_settings(0, {"word": "other"})
    assert marks(window) == ["?", "?", "?"]
    window.plugin_steps.change_settings(0, {})
    assert marks(window) == ["", "", ""]

    with PluginRegistry.changing() as registry:
        registry.plugins[0] = registry.plugins[0].model_copy(update={"enabled": False})
    window._refresh_steps()
    assert marks(window) == ["?", "?", "?"]
    assert "turned off" in shown_text(window)


def test_the_pages_of_a_step_are_looked_up_once_when_it_is_selected(
    monkeypatch, window, plugin
):
    window.project.plugin_steps = [PluginStep(plugin=plugin)]
    window._refresh_steps()
    looked_up = []
    select = ResultCache.select_done
    monkeypatch.setattr(
        ResultCache,
        "select_done",
        lambda self, images: looked_up.append(1) or select(self, images),
    )

    window._select_step(0)

    assert looked_up == [1]


@pytest.mark.parametrize(
    ("pages_now", "selected", "first", "chosen"),
    [
        (2, 1, "Keep the 2 pages it has now", "Keep the 2 pages it has now"),
        (1, 1, "Keep the page it has now", "Keep the page it has now"),
        (2, 2, "Keep the 2 pages it has now", "Selected pages"),
        (0, 1, "This page only", "This page only"),
        (None, 1, "This page only", "All pages"),
    ],
)
def test_the_dialog_opens_on_the_pages_the_step_has(
    qtbot, window, pages_now, selected, first, chosen
):
    pages = window.pages()
    dialog = StepPagesDialog(pages[0], pages, pages[:selected], pages_now=pages_now)
    qtbot.addWidget(dialog)
    layout = dialog.findChild(QtWidgets.QGroupBox).layout()
    buttons = dialog.findChildren(QtWidgets.QRadioButton)

    assert layout.itemAt(0).widget().text() == first
    assert [button.text() for button in buttons if button.isChecked()] == [chosen]
    assert dialog.keeps_pages == chosen.startswith("Keep")


def test_keeping_the_pages_of_a_step_changes_nothing(monkeypatch, window, plugin):
    choose(window, PluginStep(plugin=plugin, pages=window.pages()[1:]))
    before = window.has_unsaved_changes()
    steps = list(window.project.plugin_steps)
    monkeypatch.setattr(StepPagesDialog, "exec", lambda _: StepPagesDialog.Accepted)

    click(window, "chooseStepPages")

    assert window.project.plugin_steps == steps
    assert window.has_unsaved_changes() == before


def test_a_step_is_limited_to_the_chosen_pages_and_back_to_all(
    monkeypatch, window, plugin
):
    choose(window, PluginStep(plugin=plugin))
    pages = window.project.get_pages()
    window.goNextPage()
    assert label(window, "stepPages").text() == "All pages, 3 not run yet"

    def pick(scope: ApplyScope) -> None:
        def accept(dialog: StepPagesDialog) -> StepPagesDialog.DialogCode:
            dialog.scope = scope
            return StepPagesDialog.DialogCode.Accepted

        monkeypatch.setattr(StepPagesDialog, "exec", accept)
        click(window, "chooseStepPages")

    pick(ApplyScope.THIS_PAGE_AND_FOLLOWERS)
    assert window.project.plugin_steps == [PluginStep(plugin=plugin, pages=pages[1:])]
    assert window.has_unsaved_changes()
    assert label(window, "stepPages").text() == "2 of 3 pages, 2 not run yet"
    assert label(window, "pageNotUsed").isHidden()

    window.goFirstPage()
    assert not label(window, "pageNotUsed").isHidden()
    assert shown_text(window) == "This step does not use this page."

    pick(ApplyScope.ALL_PAGES)
    assert window.project.plugin_steps == [PluginStep(plugin=plugin)]
    assert label(window, "pageNotUsed").isHidden()


def test_a_batch_runs_each_step_only_on_its_own_pages(
    qtbot: QtBot, window, plugin, other
):
    pages = window.project.get_pages()
    choose(
        window,
        PluginStep(plugin=other),
        PluginStep(plugin=plugin, pages=pages[1:2]),
    )

    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS) as finished:
        window.startBatchProcessing()

    files = list(window._output_files().values())
    assert [list(result.lines) for result in finished.args[0]] == [files, files[1:2]]
    assert [line.split(": ")[1] for line in batch_dialog(window).step_lines()] == [
        "3 done",
        "1 done",
    ]
    assert marks(window) == ["faded", "", "faded"]


def test_the_exported_pdf_uses_a_step_only_on_its_own_pages(
    qtbot: QtBot, window, plugin, other, respond_to_modal: Callable[..., None]
):
    early = PluginStep(plugin=other, settings={"word": "early"})
    late = PluginStep(plugin=plugin, settings={"word": "late"})
    choose(window, early, late)
    window.thumbnails.view.selectAll()
    # Words saved for every page must not be used on those the step leaves out.
    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS):
        click(window, "runStepOnPage")
    window.plugin_steps.set_pages(1, window.project.get_pages()[1:2])
    respond_to_modal(accept=True)

    with qtbot.waitSignal(window.pdf_job.finished, timeout=TIMEOUT_MS):
        window.exportPdf()

    with pdfium.PdfDocument(window.last_pdf_export.out_path) as document:
        texts = [page.get_textpage().get_text_range() for page in document]
    assert texts == ["early", "late", "early"]


def test_a_step_can_be_tried_on_the_selected_pages_also_on_those_it_does_not_use(
    qtbot: QtBot, window, plugin
):
    choose(window, PluginStep(plugin=plugin, settings={"word": "number"}, pages=[]))
    button = window.ui.findChild(QtWidgets.QPushButton, "runStepOnPage")
    assert button.text() == "Run on this page"
    window.thumbnails.view.selectAll()
    assert button.text() == "Run on 3 selected pages"
    files = list(window._output_files().values())
    files[1].unlink()

    with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS) as finished:
        button.click()

    found = finished.args[0][0].lines
    texts = {file: lines[0].words[0].text for file, lines in found.items()}
    assert texts == {files[0]: "1", files[2]: "3"}
    assert shown_text(window) == "1"
    status = window.ui.findChild(QtWidgets.QStatusBar, "statusBar").currentMessage()
    assert status.endswith("left out: 1")


def test_a_plugin_that_failed_to_start_is_marked_until_it_starts(
    qtbot: QtBot, window, plugin, warnings
):
    choose(window, PluginStep(plugin=plugin))
    folder = PluginRegistry.load().find(plugin).folder
    row = window.filterList.model().index(FIRST_STEP_ROW, 0)

    def run() -> str:
        with qtbot.waitSignal(window.plugin_steps.finished, timeout=TIMEOUT_MS):
            click(window, "runStepOnPage")
        return row.data(QtCore.Qt.ItemDataRole.AccessibleTextRole)

    switch_plugin(folder, error="no engine")
    assert "Warning: " in run()
    assert "no engine" in label(window, "stepProblem").text()

    switch_plugin(folder)
    assert run() == "Fake words, Finds words"


@pytest.fixture
def page_view(qtbot: QtBot, tmp_path: Path) -> WordsPageView:
    """Show a page with one line of three words, two of them the same.

    Returns:
        WordsPageView: The view.
    """
    view = WordsPageView()
    qtbot.addWidget(view)
    view.resize(400, 400)
    view.show()
    qtbot.waitExposed(view)
    with qtbot.waitSignal(view._signals.done, timeout=TIMEOUT_MS):
        view.show_page(write_output_page(tmp_path / "page.tif"))
    flush_events()
    boxes = [Box(left=x, top=10, right=x + 60, bottom=40) for x in (10, 100, 200)]
    words = zip(("to", "be", "to"), boxes, strict=True)
    view.show_lines([Line(words=[Word(text=t, box=box) for t, box in words])])
    return view


@pytest.fixture
def themed(qapp: QtWidgets.QApplication) -> Callable[[str], str]:
    """Return a function that switches between the light and the dark look."""
    return partial(theme.apply_theme, qapp)


def test_a_word_has_its_plugins_colour_for_the_look_and_blue_without_one(
    qtbot: QtBot, page_view, themed
):
    color = Color(light="#00ff00", dark="#ff00ff")
    boxes = [Box(left=x, top=10, right=x + 60, bottom=40) for x in (10, 100)]
    words = [
        Word(text="sure", box=boxes[0], confidence=0.1),
        Word(text="odd", box=boxes[1], confidence=1, color=color),
    ]
    themed("light")
    page_view.show_lines([Line(words=words)])

    def hues() -> tuple[int, int, int]:
        view = page_view.image_view
        image = view.viewport().grab().toImage()
        found = []
        for x in (40, 130):
            edge = view.image_to_widget().map(QtCore.QPointF(x, 10)).toPoint()
            across = [image.pixelColor(edge.x(), edge.y() + y) for y in range(-2, 3)]
            found.append(max(across, key=QtGui.QColor.saturation).hue())
        cursor = page_view.text.textCursor()
        cursor.setPosition(len("sure od"))
        return *found, cursor.charFormat().background().color().hue()

    plain, *green = hues()
    assert green == [120, 120]
    assert 200 < plain < 240

    themed("dark")
    flush_events()
    assert hues()[1:] == (300, 300)


def luminance(color: QtGui.QColor) -> float:
    """Return the relative luminance that WCAG measures contrast with.

    Args:
        color (QtGui.QColor): The colour.

    Returns:
        float: 0 for black to 1 for white.
    """
    red, green, blue = (
        part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4
        for part in color.getRgbF()[:3]
    )
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def test_the_colours_with_a_name_come_from_the_theme(page_view, themed):
    themed("light")
    box = Box(left=10, top=10, right=70, bottom=40)
    words = [Word(text="a", box=box, color=name) for name in ("warning", "error")]
    page_view.show_lines([Line(words=words)])

    def tints() -> list[str]:
        cursor = page_view.text.textCursor()
        found = []
        for position in (1, 3):
            cursor.setPosition(position)
            found.append(cursor.charFormat().background().color().name())
        return found

    assert tints() == [LIGHT.view.word_warning, LIGHT.view.word_error]
    themed("dark")
    assert tints() == [DARK.view.word_warning, DARK.view.word_error]


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("picked", ["#000000", "#ffffff"])
def test_the_text_is_readable_on_any_colour_a_plugin_picks(
    page_view, themed, scheme, picked
):
    themed(scheme)
    box = Box(left=10, top=10, right=70, bottom=40)
    color = Color(light=picked, dark=picked)
    page_view.show_lines([Line(words=[Word(text="word", box=box, color=color)])])
    corner = page_view.text.viewport().mapTo(
        page_view, page_view.text.cursorRect().topRight() + QtCore.QPoint(1, 1)
    )
    ground = page_view.grab().toImage().pixelColor(corner)
    text = page_view.text.palette().color(QtGui.QPalette.ColorRole.Text)

    light, dark = sorted((luminance(ground), luminance(text)), reverse=True)
    assert (light + 0.05) / (dark + 0.05) >= 4.5


def test_pointing_at_a_word_says_what_it_is_and_how_sure_the_plugin_is(
    qtbot: QtBot, tmp_path
):
    view = WordsPageView()
    qtbot.addWidget(view)
    view.resize(400, 400)
    view.show()
    qtbot.waitExposed(view)
    with qtbot.waitSignal(view._signals.done, timeout=TIMEOUT_MS):
        view.show_page(write_output_page(tmp_path / "page.tif"))
    flush_events()
    box = Box(left=10, top=10, right=150, bottom=40)
    view.show_lines([Line(words=[Word(text="hello", box=box, confidence=0.71)])])
    to_widget = view.image_view.image_to_widget()

    def point_at(x: float, y: float) -> str:
        qtbot.mouseMove(
            view.image_view.viewport(), to_widget.map(QtCore.QPointF(x, y)).toPoint()
        )
        return view.image_view.status_tip_text

    assert point_at(80, 25) == "hello, 71% sure"
    assert "hello" not in point_at(250, 80)


def test_clicking_a_box_selects_its_word_in_the_text(qtbot: QtBot, page_view):
    centre = page_view.image_view.image_to_widget().map(QtCore.QPointF(230, 25))

    qtbot.mouseClick(
        page_view.image_view.viewport(),
        QtCore.Qt.MouseButton.LeftButton,
        pos=centre.toPoint(),
    )

    cursor = page_view.text.textCursor()
    assert cursor.selectedText() == "to"
    assert cursor.selectionStart() == len("to be ")
    assert page_view.image_view.marked == 2


def test_dragging_the_page_from_a_box_selects_nothing(qtbot: QtBot, page_view):
    viewport = page_view.image_view.viewport()
    start = page_view.image_view.image_to_widget().map(QtCore.QPointF(105, 25))

    left = QtCore.Qt.MouseButton.LeftButton
    qtbot.mousePress(viewport, left, pos=start.toPoint())
    qtbot.mouseRelease(viewport, left, pos=start.toPoint() + QtCore.QPoint(30, 0))

    assert not page_view.text.textCursor().hasSelection()
    assert page_view.image_view.marked is None


def test_clicking_a_word_in_the_text_marks_its_box_and_scrolls_to_it(
    qtbot: QtBot, page_view
):
    view = page_view.image_view
    view.set_zoom(20)
    cursor = page_view.text.textCursor()
    cursor.setPosition(len("to be t"))

    qtbot.mouseClick(
        page_view.text.viewport(),
        QtCore.Qt.MouseButton.LeftButton,
        pos=page_view.text.cursorRect(cursor).center(),
    )

    assert view.marked == 2
    centre = view.image_to_widget().map(QtCore.QPointF(230, 25)).toPoint()
    assert view.viewport().rect().contains(centre)


def test_clicking_where_the_text_begins_marks_the_first_word(qtbot: QtBot, page_view):
    start = page_view.text.cursorRect().center()

    qtbot.mouseClick(
        page_view.text.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=start
    )

    assert page_view.text.textCursor().position() == 0
    assert page_view.image_view.marked == 0
