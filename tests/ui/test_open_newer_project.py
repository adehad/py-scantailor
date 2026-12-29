"""Opening a project with parts this version does not know."""

import json
from pathlib import Path

import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from scantailor.app.ui.dialogs import unknown_parts
from scantailor.app.ui.dialogs.unknown_parts import UnknownPartsDialog
from scantailor.core.batch import BatchResult
from scantailor.core.image_io import list_image_pages
from scantailor.core.known_values import Loss
from scantailor.core.project import Project
from scantailor.core.relinker import Relinker
from scantailor.core.settings import ApplicationSettings
from scantailor.core.stage_sequence import FilterStage
from scantailor.core.unknown_parts import Place, UnknownPart
from tests.ui.conftest import PageImages

_BOOKMARKS = [UnknownPart(Place.PROJECT, ("bookmarks",))]


@pytest.fixture
def newer_project(tmp_path: Path, page_images: PageImages) -> Path:
    """A project file with a part that no version has."""
    path = tmp_path / "newer.ScanTailor"
    project = Project(output_directory=tmp_path)
    for image in page_images.paths:
        for image_id, metadata in list_image_pages(image):
            project.add_image(image_id, metadata)
    project.save(path)
    data = json.loads(path.read_text("utf-8")) | {"bookmarks": []}
    path.write_text(json.dumps(data), "utf-8")
    return path


def test_cancelling_the_question_keeps_the_current_project(
    project_window, newer_project, respond_to_modal
):
    before = project_window.project
    respond_to_modal(accept=False)

    assert not project_window.open_project_file(newer_project)
    assert project_window.project is before


def test_opening_anyway_leaves_the_file_alone_until_it_is_saved(
    main_window, newer_project, respond_to_modal
):
    before = newer_project.read_bytes()
    respond_to_modal(accept=True)

    assert main_window.open_project_file(newer_project)
    assert not main_window.has_unsaved_changes()
    assert newer_project.read_bytes() == before


def test_auto_save_waits_until_the_user_has_saved_the_project(
    main_window, newer_project, respond_to_modal, monkeypatch
):
    window = main_window
    monkeypatch.setattr(ApplicationSettings.get_instance(), "auto_save_project", True)
    before = newer_project.read_bytes()
    respond_to_modal(accept=True)
    window.open_project_file(newer_project)

    window._auto_save_deferred = True
    window._on_batch_finished(BatchResult(detected=window.pages()))
    window.current_page = window.pages()[-1]
    window.toggleTwoPageSpreadReadingOrder()
    relinker = Relinker()
    relinker.relink(newer_project.parent / "old", newer_project.parent)
    monkeypatch.setattr(window, "_ask_relinker", lambda _folders: relinker)
    window.showRelinkingDialog()
    window._auto_save_project()
    assert window.has_unsaved_changes()
    assert newer_project.read_bytes() == before

    window.save_project()
    window.toggleTwoPageSpreadReadingOrder()
    window._auto_save_project()
    assert Project.load(newer_project).project.layout_direction == "LTR"


def test_enter_cancels_and_only_the_other_button_opens(qtbot):
    dialog = UnknownPartsDialog("book.ScanTailor", _BOOKMARKS, "9.0.0")
    qtbot.addWidget(dialog)
    dialog.show()

    with qtbot.waitSignal(dialog.rejected):
        qtbot.keyClick(dialog, QtCore.Qt.Key.Key_Return)
    dialog.show()
    box = dialog.findChild(QtWidgets.QDialogButtonBox)
    (open_anyway,) = (
        button
        for button in box.buttons()
        if box.buttonRole(button) is QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
    )
    with qtbot.waitSignal(dialog.accepted):
        open_anyway.click()


def test_parts_are_grouped_by_stage_with_what_happens_to_each(qtbot):
    parts = [
        UnknownPart(Place.PROJECT, ("images", "paper"), count=3),
        UnknownPart(Place.ALL_PAGES, ("ocr language",)),
        UnknownPart(Place.UNKNOWN_STAGE, ("text recognition",), count=2),
        UnknownPart(
            FilterStage.OUTPUT, ("color mode",), Loss.REJECTED_VALUE, '"sepia"', 1
        ),
    ]
    dialog = UnknownPartsDialog("book.ScanTailor", parts, None)
    qtbot.addWidget(dialog)
    tree = dialog.findChild(QtWidgets.QTreeWidget)

    def cells(row: QtWidgets.QTreeWidgetItem) -> list[str]:
        return [row.text(column) for column in range(3)]

    shown = {}
    for number in range(tree.topLevelItemCount()):
        group = tree.topLevelItem(number)
        shown[tuple(cells(group))] = [
            cells(group.child(row)) for row in range(group.childCount())
        ]
    assert shown == {
        ("Whole project", "", ""): [
            ["Paper", "Left out", ""],
            ["Ocr language", "Left out", ""],
        ],
        ("Text recognition", "Unknown stage, left out", "2"): [],
        ("Output", "", ""): [["Color mode", '"sepia", replaced by the default', "1"]],
    }


def test_a_stage_that_saving_keeps_is_not_announced_as_lost(qtbot):
    part = UnknownPart(Place.UNKNOWN_STAGE, ("text recognition",), count=2, kept=True)
    dialog = UnknownPartsDialog("book.ScanTailor", [part], "9.0.0")
    qtbot.addWidget(dialog)

    row = dialog.findChild(QtWidgets.QTreeWidget).topLevelItem(0)
    assert row.text(1) == "Unknown stage, kept"
    texts = " ".join(label.text() for label in dialog.findChildren(QtWidgets.QLabel))
    assert "stay in the file" in texts
    assert "for good" not in texts


def test_kept_and_lost_parts_have_different_texts_and_icons(qtbot):
    kept = UnknownPart(Place.UNKNOWN_STAGE, ("text recognition",), count=2, kept=True)
    dialog = UnknownPartsDialog("book.ScanTailor", [kept, *_BOOKMARKS], "9.0.0")
    qtbot.addWidget(dialog)

    texts = " ".join(label.text() for label in dialog.findChildren(QtWidgets.QLabel))
    assert "Saving removes the other parts for good." in texts
    tree = dialog.findChild(QtWidgets.QTreeWidget)
    kept_row, lost_row = tree.topLevelItem(0), tree.topLevelItem(1).child(0)
    assert kept_row.icon(1).name() != lost_row.icon(1).name()


def test_tooltips_show_markup_from_the_file_as_text(qtbot):
    markup = "<i>x</i>"
    part = UnknownPart(Place.PROJECT, (markup,), Loss.REJECTED_VALUE, markup)
    dialog = UnknownPartsDialog("book.ScanTailor", [part], None)
    qtbot.addWidget(dialog)

    row = dialog.findChild(QtWidgets.QTreeWidget).topLevelItem(0).child(0)
    for column in range(2):
        tooltip = QtGui.QTextDocumentFragment.fromHtml(row.toolTip(column))
        assert markup in tooltip.toPlainText()


@pytest.mark.parametrize(
    ("written_by", "is_newer"),
    [
        ("1.10.0", True),
        ("1.9.0", False),
        ("1.2", False),
        ("unknown", False),
        ("9" * 5000, True),
    ],
)
def test_the_title_says_newer_only_of_a_later_release(
    written_by, is_newer, qtbot, monkeypatch
):
    monkeypatch.setattr(unknown_parts, "__version__", "1.9.0")
    dialog = UnknownPartsDialog("book.ScanTailor", _BOOKMARKS, written_by)
    qtbot.addWidget(dialog)

    texts = [label.text() for label in dialog.findChildren(QtWidgets.QLabel)]
    assert ("book.ScanTailor is from a newer version" in texts) is is_newer


def test_a_long_list_scrolls_instead_of_growing_the_dialog(qtbot):
    heights = []
    for count in (60, 200):
        dialog = UnknownPartsDialog("book.ScanTailor", _BOOKMARKS * count, None)
        qtbot.addWidget(dialog)
        heights.append(dialog.sizeHint().height())

    assert heights[0] == heights[1]
