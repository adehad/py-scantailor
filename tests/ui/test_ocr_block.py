"""The OCR block below the stages, from choosing a plugin to the exported text."""

from collections.abc import Callable
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from PySide6 import QtCore, QtWidgets
from pytestqt.qtbot import QtBot
from scantailor_plugin import Box, Line, Word

from scantailor.app.ui.dialogs.batch_progress import BatchProgressDialog
from scantailor.app.ui.image_views.ocr import Certainty, OcrPageView
from scantailor.app.ui.MainWindow import MainWindowManager
from scantailor.app.ui.options_widgets.plugin_form import PluginForm
from scantailor.app.ui.widgets.collapsible_group_box import CollapsibleGroupBox
from scantailor.app.ui.widgets.stage_list_view import OCR_ROW
from scantailor.core.plugins.environments import ApplicationEnvironment
from scantailor.core.plugins.registry import PluginRegistry
from scantailor.core.project import OcrBlock
from scantailor.core.stage_sequence import FilterStage
from scantailor.filters.page_split.layout_type import LayoutType
from tests.core.fake_ocr_plugin import write_fake_plugin, write_output_page
from tests.ui.conftest import flush_events

TIMEOUT_MS = 60_000


@pytest.fixture
def plugin(tmp_path: Path, isolated_application_settings: Path) -> str:
    """Install and enable the fake plugin.

    Returns:
        str: Its id.
    """
    registry = PluginRegistry()
    added = registry.add(
        write_fake_plugin(tmp_path / "plugin"), ApplicationEnvironment()
    )
    registry.set_enabled(added.id, True)
    registry.save()
    return added.id


@pytest.fixture
def window(plugin: str, project_window: MainWindowManager) -> MainWindowManager:
    """Return a window whose project has an output file per page, and the plugin."""
    assert project_window.project is not None
    project_window.project.output_directory.mkdir(parents=True, exist_ok=True)
    for file in project_window._output_files().values():
        write_output_page(file)
    return project_window


def choose(window: MainWindowManager, block: OcrBlock) -> None:
    """Give the project an OCR block and select its row.

    Args:
        window (MainWindowManager): The window.
        block (OcrBlock): The choice.
    """
    window.ocr.set_block(block)
    window._refresh_ocr()
    window.filterList.selectRow(OCR_ROW)


def shown_text(window: MainWindowManager) -> str:
    """Return what the panel below the page says.

    Args:
        window (MainWindowManager): The window, at the OCR block.

    Returns:
        str: The text.
    """
    text = window.ui.findChild(QtWidgets.QTextEdit, "ocrText")
    assert text is not None
    return text.toPlainText()


def result_lines(window: MainWindowManager) -> list[str]:
    """Return the lines of the batch window.

    Args:
        window (MainWindowManager): The window after a batch.

    Returns:
        list[str]: One per reported page.
    """
    assert isinstance(window.batch_dialog, BatchProgressDialog)
    return window.batch_dialog.result_lines()


def test_the_stage_list_has_no_plugins_group_without_a_plugin(project_window):
    assert project_window.filterList.model().rowCount() == len(FilterStage)


def test_choosing_a_plugin_adds_the_block_to_the_project(window, plugin):
    model = window.filterList.model()
    heading = model.index(OCR_ROW - 1, 0)
    assert not heading.flags() & QtCore.Qt.ItemFlag.ItemIsSelectable
    assert model.index(OCR_ROW, 0).data() == "Add OCR"
    window.filterList.selectRow(OCR_ROW)

    box = window.ui.findChild(QtWidgets.QComboBox, "ocrPluginBox")
    box.setCurrentIndex(box.findData(plugin))

    assert window.project.ocr_block == OcrBlock(plugin=plugin)
    assert window.has_unsaved_changes()
    assert model.index(OCR_ROW, 0).data() == "OCR"


def test_editing_a_setting_stores_it_in_the_project(window, plugin):
    choose(window, OcrBlock(plugin=plugin))

    word = window.ui.findChild(QtWidgets.QLineEdit, "word")
    word.setText("other")
    word.editingFinished.emit()
    window.ui.findChild(QtWidgets.QCheckBox, "ocrReplaceText").setChecked(True)

    assert window.project.ocr_block == OcrBlock(
        plugin=plugin, settings={"word": "other"}, replace_text=True
    )


def test_a_path_setting_is_stored_on_this_computer_and_not_in_the_project(
    window, plugin
):
    choose(window, OcrBlock(plugin=plugin))

    program = window.ui.findChild(QtWidgets.QLineEdit, "program")
    program.setText("mine")
    program.editingFinished.emit()

    assert window.project.ocr_block == OcrBlock(plugin=plugin)
    assert PluginRegistry.load().find(plugin).paths == {"program": "mine"}
    assert window.ocr.settings() == {"program": "mine"}


def test_recognising_a_page_shows_its_words_until_a_setting_changes(
    qtbot: QtBot, window, plugin
):
    choose(window, OcrBlock(plugin=plugin))
    assert shown_text(window) == "This page has not been recognised."

    with qtbot.waitSignal(window.ocr.finished, timeout=TIMEOUT_MS):
        window.ui.findChild(QtWidgets.QPushButton, "ocrRecognisePage").click()
    assert shown_text(window) == "hello"

    word = window.ui.findChild(QtWidgets.QLineEdit, "word")
    word.setText("other")
    word.editingFinished.emit()
    assert shown_text(window) == "This page has not been recognised."


def test_correcting_a_setting_offers_to_recognise_the_page_again(window, plugin):
    choose(window, OcrBlock(plugin=plugin, settings={"on_second_page": "sing"}))
    recognise = window.ui.findChild(QtWidgets.QPushButton, "ocrRecognisePage")
    problem = window.ui.findChild(QtWidgets.QLabel, "ocrProblem")
    assert recognise.isHidden()
    assert "must be one of" in problem.text()

    window.ui.findChild(QtWidgets.QComboBox, "on_second_page").setCurrentText("fail")

    assert not recognise.isHidden()
    assert problem.isHidden()


def test_settings_collapsed_during_a_change_of_plugin_can_be_expanded(
    qtbot: QtBot, window, plugin
):
    choose(window, OcrBlock(plugin=plugin))
    window.ui.show()
    qtbot.waitExposed(window.ui)
    group = window.ui.findChild(CollapsibleGroupBox, "ocrGroupBox")
    group.set_collapsed(True)

    form = window.ui.findChild(PluginForm)
    with qtbot.waitSignal(form.destroyed):
        window._refresh_ocr()
    form = window.ui.findChild(PluginForm)
    assert not form.isVisibleTo(group)
    group.set_collapsed(False)

    assert form.isVisibleTo(group)


def test_a_failure_after_a_batch_is_shown_although_its_window_is_still_open(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, window, plugin
):
    choose(window, OcrBlock(plugin=plugin))
    with qtbot.waitSignal(window.ocr.finished, timeout=TIMEOUT_MS):
        window.startBatchProcessing()
    warnings: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2])
    )

    window.ocr.failed.emit("broken")

    assert warnings == ["broken"]


def test_a_batch_from_the_block_writes_the_pages_and_then_reads_them(
    qtbot: QtBot, plugin, project_window
):
    window = project_window
    choose(window, OcrBlock(plugin=plugin, settings={"on_second_page": "fail"}))

    with qtbot.waitSignal(window.ocr.finished, timeout=TIMEOUT_MS):
        window.startBatchProcessing()

    assert not window.batch_is_running
    assert all(file.is_file() for file in window._output_files().values())
    assert result_lines(window)[-1] == "page_002.tif: no text (RuntimeError: no engine)"
    assert shown_text(window) == "hello"
    window.goNextPage()
    assert shown_text(window) == "No text: RuntimeError: no engine"


def test_a_batch_that_splits_a_page_reads_both_halves(
    qtbot: QtBot, plugin, project_window
):
    window = project_window
    choose(window, OcrBlock(plugin=plugin))
    pages = window.project.get_pages()
    window.stages.page_split_filter.set_layout_type(pages[0], LayoutType.TWO_PAGES)

    with qtbot.waitSignal(window.ocr.finished, timeout=TIMEOUT_MS) as finished:
        window.startBatchProcessing()

    assert len(window.project.get_pages()) == len(pages) + 1
    assert set(finished.args[0].lines) == set(window._output_files().values())


def test_the_last_page_is_hidden_until_the_next_one_has_loaded(qtbot: QtBot, tmp_path):
    view = OcrPageView()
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


def test_a_plugin_that_cannot_start_ends_the_batch_and_is_named_in_its_window(
    qtbot: QtBot, window, plugin
):
    choose(window, OcrBlock(plugin=plugin))
    folder = PluginRegistry.load().find(plugin).folder
    (folder / "plugin.py").write_text('raise RuntimeError("broken")', "utf-8")

    with qtbot.waitSignal(window.ocr.failed, timeout=TIMEOUT_MS):
        window.startBatchProcessing()

    assert "broken" in result_lines(window)[-1]
    assert result_lines(window)[-1].startswith("OCR failed: ")
    assert not window.batch_is_running
    assert window.filterList.isEnabled()


def test_a_batch_from_output_does_not_start_the_plugin(qtbot: QtBot, window, plugin):
    choose(window, OcrBlock(plugin=plugin))
    window._select_stage_row(int(FilterStage.OUTPUT))

    with qtbot.waitSignal(window.batch_runner.finished, timeout=TIMEOUT_MS):
        window.startBatchProcessing()

    assert not window.batch_is_running
    assert not window.ocr.is_running


def test_stopping_ends_a_plugin_that_does_not_answer(qtbot: QtBot, window, plugin):
    choose(window, OcrBlock(plugin=plugin, settings={"on_second_page": "hang"}))
    with qtbot.waitSignal(
        window.ocr.progress, check_params_cb=lambda p: p.done, timeout=TIMEOUT_MS
    ):
        window.startBatchProcessing()

    with qtbot.waitSignal(window.ocr.finished, timeout=TIMEOUT_MS) as finished:
        window.batch_dialog.stop_requested.emit()

    assert finished.args[0].cancelled
    assert not window.batch_is_running
    assert window.filterList.isEnabled()


def test_a_project_with_a_missing_plugin_opens_and_says_which(
    monkeypatch: pytest.MonkeyPatch, project_window
):
    warnings: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2])
    )
    choose(project_window, OcrBlock(plugin="gone"))

    project_window.startBatchProcessing()

    problem = project_window.ui.findChild(QtWidgets.QLabel, "ocrProblem")
    assert problem.text() == "The plugin gone is not installed."
    assert warnings == [problem.text()]
    assert not project_window.batch_is_running


def test_a_plugin_turned_off_after_it_was_chosen_says_so(window, plugin):
    choose(window, OcrBlock(plugin=plugin))
    registry = PluginRegistry.load()
    registry.set_enabled(plugin, False)
    registry.save()

    window._refresh_ocr()

    problem = window.ui.findChild(QtWidgets.QLabel, "ocrProblem")
    assert problem.text() == "The plugin fake-ocr is turned off."


def test_the_exported_pdf_carries_the_words_of_the_plugin(
    qtbot: QtBot, window, plugin, respond_to_modal: Callable[..., None], tmp_path
):
    choose(window, OcrBlock(plugin=plugin, settings={"on_second_page": "fail"}))
    respond_to_modal(accept=True)

    with qtbot.waitSignal(window.pdf_job.finished, timeout=TIMEOUT_MS):
        window.exportPdf()

    result = window.last_pdf_export
    assert (result.text_pages, result.ocr_failures) == (2, 1)
    with pdfium.PdfDocument(result.out_path) as document:
        assert document[0].get_textpage().get_text_range() == "hello"


def test_the_words_are_marked_by_how_sure_the_plugin_is(qtbot: QtBot):
    view = OcrPageView()
    qtbot.addWidget(view)
    box = Box(left=0, top=0, right=10, bottom=10)
    words = [
        Word(text=text, box=box, confidence=confidence)
        for text, confidence in (("a", None), ("b", 0.8), ("c", 0.7), ("d", 0.1))
    ]

    view.show_lines([Line(words=words[:2]), Line(words=words[2:])])
    flush_events()

    assert view.text.toPlainText() == "a b\nc d"
    assert [Certainty.of(word) for word in words] == [
        Certainty.SURE,
        Certainty.SURE,
        Certainty.DOUBTFUL,
        Certainty.UNSURE,
    ]


def test_pointing_at_a_word_says_what_it_is_and_how_sure_the_plugin_is(
    qtbot: QtBot, tmp_path
):
    view = OcrPageView()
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
