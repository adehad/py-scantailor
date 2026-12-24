"""The Fix DPI dialog: after importing images and from the Fix DPI action."""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest
from PIL import Image
from PySide6 import QtCore, QtGui, QtWidgets

from scantailor.app.ui.dialogs.fix_dpi import FixDpiDialog
from scantailor.app.ui.dialogs.project_files import ProjectFilesDialog
from scantailor.app.ui.MainWindow import MainWindowManager
from scantailor.core.image_io import list_image_pages
from scantailor.core.models import Dpi, ImageId
from scantailor.core.project import ImageInfo, ImageMetadata, Project

if TYPE_CHECKING:
    from conftest import PageImages


def _write_scans(
    directory: pathlib.Path, names: list[str], dpi: int | None
) -> list[pathlib.Path]:
    """Write small grey pages; ``dpi=None`` leaves the resolution undefined."""
    directory.mkdir(exist_ok=True)
    paths = []
    for name in names:
        path = directory / name
        image = Image.new("L", (600, 800), 255)
        if dpi is None:
            image.save(path)
        else:
            image.save(path, dpi=(dpi, dpi))
        paths.append(path)
    return paths


def _files_dialog_factory(
    input_dir: pathlib.Path,
    names: list[str],
    output_dir: pathlib.Path,
    *,
    force_fix_dpi: bool = False,
) -> Callable[[QtWidgets.QWidget], ProjectFilesDialog]:
    def build(parent: QtWidgets.QWidget) -> ProjectFilesDialog:
        dialog = ProjectFilesDialog(
            input_dir=input_dir,
            output_dir=output_dir,
            project_files=names,
            parent=parent,
        )
        dialog._force_fix_dpi_cb.setChecked(force_fix_dpi)
        return dialog

    return build


class FixDpiDriver:
    """Operates the Fix DPI dialog from the event loop while it blocks in exec()."""

    def __init__(self) -> None:
        self.dialogs: list[FixDpiDialog] = []
        self.listed: list[list[str]] = []
        self.ok_enabled_before_apply: list[bool] = []
        self.ok_enabled_after_apply: list[bool] = []

    def schedule(
        self,
        dpi: int | None,
        *,
        tab: int = 0,
        keep_large: bool = False,
        accept: bool = True,
        timeout_ms: int = 5000,
    ) -> None:
        """Answer the next Fix DPI dialog: apply ``dpi`` to every row, then close.

        Args:
            dpi (int | None): Resolution to apply; None changes nothing.
            tab (int): Tab whose rows get it.
            keep_large (bool): Tick the box that keeps large page sizes.
            accept (bool): Close with OK rather than Cancel.
            timeout_ms (int): How long to wait for the dialog.
        """
        deadline = QtCore.QDeadlineTimer(timeout_ms)

        def poll() -> None:
            modal = QtWidgets.QApplication.activeModalWidget()
            if not isinstance(modal, FixDpiDialog):
                if not deadline.hasExpired():
                    QtCore.QTimer.singleShot(10, poll)
                return
            self.dialogs.append(modal)
            if keep_large:
                _keep_box(modal).click()
            self._operate(modal, dpi, tab, accept)

        QtCore.QTimer.singleShot(10, poll)

    def _operate(
        self, dialog: FixDpiDialog, dpi: int | None, tab: int, accept: bool
    ) -> None:
        tabs = dialog.findChild(QtWidgets.QTabWidget, "tabWidget")
        view_name = "undefinedDpiView" if tab == 0 else "allPagesView"
        view = dialog.findChild(QtWidgets.QTreeView, view_name)
        buttons = dialog.findChild(QtWidgets.QDialogButtonBox, "buttonBox")
        ok_button = buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        tabs.setCurrentIndex(tab)
        model = view.model()
        self.listed.append(
            [model.index(row, 0).data() for row in range(model.rowCount())]
        )
        self.ok_enabled_before_apply.append(ok_button.isEnabled())
        if dpi is not None:
            view.selectAll()
            dialog.findChild(QtWidgets.QLineEdit, "xDpi").setText(str(dpi))
            dialog.findChild(QtWidgets.QLineEdit, "yDpi").setText(str(dpi))
            dialog.findChild(QtWidgets.QPushButton, "applyBtn").click()
        self.ok_enabled_after_apply.append(ok_button.isEnabled())
        if accept:
            dialog.accept()
        else:
            dialog.reject()


@pytest.fixture
def fix_dpi() -> FixDpiDriver:
    return FixDpiDriver()


def _new_project(
    window: MainWindowManager,
    factory: Callable[[QtWidgets.QWidget], ProjectFilesDialog],
    respond_to_modal: Callable[..., None],
) -> None:
    window.project_files_dialog_factory = factory
    respond_to_modal(accept=True)
    window.actionNewProject.trigger()


def test_importing_images_with_undefined_dpi_asks_and_stores_the_chosen_dpi(
    main_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    respond_to_modal: Callable[..., None],
    tmp_path: pathlib.Path,
):
    names = ["a.png", "b.png"]
    _write_scans(tmp_path / "raw", names, dpi=None)
    fix_dpi.schedule(300)

    _new_project(
        main_window,
        _files_dialog_factory(tmp_path / "raw", names, tmp_path / "out"),
        respond_to_modal,
    )

    assert len(fix_dpi.dialogs) == 1
    assert fix_dpi.listed == [names]
    assert main_window.project is not None
    assert [info.metadata.dpi for info in main_window.project.images] == [
        Dpi.uniform(300)
    ] * 2


def test_ok_is_only_available_once_every_image_has_a_usable_dpi(
    main_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    respond_to_modal: Callable[..., None],
    tmp_path: pathlib.Path,
):
    _write_scans(tmp_path / "raw", ["a.png"], dpi=None)
    fix_dpi.schedule(300)

    _new_project(
        main_window,
        _files_dialog_factory(tmp_path / "raw", ["a.png"], tmp_path / "out"),
        respond_to_modal,
    )

    assert fix_dpi.ok_enabled_before_apply == [False]
    assert fix_dpi.ok_enabled_after_apply == [True]


def test_images_with_a_low_but_defined_dpi_do_not_open_the_dialog(
    main_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    respond_to_modal: Callable[..., None],
    tmp_path: pathlib.Path,
):
    _write_scans(tmp_path / "raw", ["low.png"], dpi=72)

    _new_project(
        main_window,
        _files_dialog_factory(tmp_path / "raw", ["low.png"], tmp_path / "out"),
        respond_to_modal,
    )

    assert fix_dpi.dialogs == []
    assert main_window.project is not None
    assert main_window.project.images[0].metadata.dpi == Dpi.uniform(72)


def test_images_with_good_dpi_do_not_open_the_dialog(
    main_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    respond_to_modal: Callable[..., None],
    tmp_path: pathlib.Path,
):
    _write_scans(tmp_path / "raw", ["a.png"], dpi=300)
    created: list[ImageInfo] = []
    main_window.fix_dpi_dialog_factory = lambda images, parent: (
        created.extend(images) or FixDpiDialog(images, parent)
    )

    _new_project(
        main_window,
        _files_dialog_factory(tmp_path / "raw", ["a.png"], tmp_path / "out"),
        respond_to_modal,
    )

    assert created == []
    assert main_window.project is not None


def test_fix_dpis_even_if_they_look_ok_opens_the_dialog_for_good_dpis(
    main_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    respond_to_modal: Callable[..., None],
    tmp_path: pathlib.Path,
):
    names = ["a.png", "b.png"]
    _write_scans(tmp_path / "raw", names, dpi=300)
    fix_dpi.schedule(600, tab=1)

    _new_project(
        main_window,
        _files_dialog_factory(
            tmp_path / "raw", names, tmp_path / "out", force_fix_dpi=True
        ),
        respond_to_modal,
    )

    assert fix_dpi.listed == [names]
    assert fix_dpi.ok_enabled_before_apply == [True]
    assert main_window.project is not None
    assert [info.metadata.dpi for info in main_window.project.images] == [
        Dpi.uniform(600)
    ] * 2


def test_cancelling_a_forced_fix_dpi_dialog_abandons_the_new_project(
    main_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    respond_to_modal: Callable[..., None],
    tmp_path: pathlib.Path,
):
    _write_scans(tmp_path / "raw", ["a.png"], dpi=300)
    fix_dpi.schedule(None, accept=False)

    _new_project(
        main_window,
        _files_dialog_factory(
            tmp_path / "raw", ["a.png"], tmp_path / "out", force_fix_dpi=True
        ),
        respond_to_modal,
    )

    assert len(fix_dpi.dialogs) == 1
    assert main_window.project is None


def test_adding_files_with_good_dpi_asks_when_fixing_is_forced(
    project_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    respond_to_modal: Callable[..., None],
    tmp_path: pathlib.Path,
):
    extra = _write_scans(tmp_path / "extra", ["new.png"], dpi=300)
    project_window.project_files_dialog_factory = _files_dialog_factory(
        extra[0].parent, ["new.png"], tmp_path / "out", force_fix_dpi=True
    )
    respond_to_modal(accept=True)
    fix_dpi.schedule(400, tab=1)

    project_window.actionAddFiles.trigger()

    assert fix_dpi.listed == [["new.png"]]
    assert project_window.project is not None
    assert project_window.project.images[-1].metadata.dpi == Dpi.uniform(400)


def test_cancelling_the_fix_dpi_dialog_abandons_the_new_project(
    main_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    respond_to_modal: Callable[..., None],
    tmp_path: pathlib.Path,
):
    _write_scans(tmp_path / "raw", ["a.png"], dpi=None)
    fix_dpi.schedule(None, accept=False)

    _new_project(
        main_window,
        _files_dialog_factory(tmp_path / "raw", ["a.png"], tmp_path / "out"),
        respond_to_modal,
    )

    assert len(fix_dpi.dialogs) == 1
    assert main_window.project is None


def test_adding_files_with_undefined_dpi_asks_only_about_the_new_files(
    project_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    respond_to_modal: Callable[..., None],
    page_images: PageImages,
    tmp_path: pathlib.Path,
):
    extra = _write_scans(tmp_path / "extra", ["new.png"], dpi=None)
    project_window.project_files_dialog_factory = _files_dialog_factory(
        extra[0].parent, ["new.png"], tmp_path / "out"
    )
    respond_to_modal(accept=True)
    fix_dpi.schedule(300)

    project_window.actionAddFiles.trigger()

    assert fix_dpi.listed == [["new.png"]]
    assert project_window.project is not None
    added = project_window.project.images[-1]
    assert added.id.file_path == extra[0]
    assert added.metadata.dpi == Dpi.uniform(300)
    assert len(project_window.project.images) == len(page_images.paths) + 1


def test_fix_dpi_action_applies_the_dpi_to_the_chosen_images_and_marks_modified(
    project_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
):
    project_window.modified = False
    fix_dpi.schedule(600, tab=1)

    project_window.actionFixDpi.trigger()

    assert project_window.project is not None
    assert {info.metadata.dpi for info in project_window.project.images} == {
        Dpi.uniform(600)
    }
    assert project_window.modified


def test_fix_dpi_action_hands_the_new_dpi_to_rendering_and_batch(
    project_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
):
    fix_dpi.schedule(600, tab=1)

    project_window.actionFixDpi.trigger()

    assert project_window.project is not None
    overrides = project_window._dpi_overrides
    assert {overrides[info.id] for info in project_window.project.images} == {
        Dpi.uniform(600)
    }


def test_only_keeping_a_large_size_marks_modified_without_drawing_again(
    project_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    monkeypatch: pytest.MonkeyPatch,
):
    assert project_window.project is not None
    poster = project_window.project.images[0]
    poster.metadata = poster.metadata.with_dpi(Dpi.uniform(20))
    assert poster.metadata.needs_dpi_check()
    project_window.modified = False
    drawn: list[str] = []
    for name in ("_request_render", "_invalidate_thumbnails"):
        monkeypatch.setattr(
            project_window, name, lambda name=name, **_: drawn.append(name)
        )
    fix_dpi.schedule(None, keep_large=True)

    project_window.actionFixDpi.trigger()

    assert poster.metadata.size_confirmed
    assert project_window.modified
    assert drawn == []


def test_fix_dpi_action_without_changes_leaves_the_project_unmodified(
    project_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
):
    project_window.modified = False
    fix_dpi.schedule(None, tab=1)

    project_window.actionFixDpi.trigger()

    assert len(fix_dpi.dialogs) == 1
    assert not project_window.modified


def test_fix_dpi_action_needs_an_open_project(main_window: MainWindowManager):
    assert not main_window.actionFixDpi.isEnabled()


def _dialog_for(infos: list[ImageInfo], qtbot) -> FixDpiDialog:
    dialog = FixDpiDialog(infos)
    qtbot.addWidget(dialog)
    return dialog


def _image(name: str, dpi: Dpi, page: int = 0) -> ImageInfo:
    return ImageInfo(
        id=ImageId(file_path=pathlib.Path(name), page=page),
        metadata=ImageMetadata(width=2480, height=3508, dpi=dpi),
    )


def test_dialog_lists_images_needing_a_fix_apart_from_all_images(qtbot):
    dialog = _dialog_for(
        [_image("ok.png", Dpi.uniform(300)), _image("bad.png", Dpi())], qtbot
    )

    needing = dialog.findChild(QtWidgets.QTreeView, "undefinedDpiView").model()
    everything = dialog.findChild(QtWidgets.QTreeView, "allPagesView").model()
    assert [needing.index(r, 0).data() for r in range(needing.rowCount())] == [
        "bad.png"
    ]
    assert everything.rowCount() == 2


def test_dialog_reports_only_changed_images_keyed_by_image_id(qtbot):
    bad = _image("bad.png", Dpi())
    good = _image("ok.png", Dpi.uniform(300))
    dialog = _dialog_for([good, bad], qtbot)
    dialog.findChild(QtWidgets.QTreeView, "undefinedDpiView").selectAll()
    dialog.findChild(QtWidgets.QLineEdit, "xDpi").setText("400")
    dialog.findChild(QtWidgets.QLineEdit, "yDpi").setText("600")

    dialog.findChild(QtWidgets.QPushButton, "applyBtn").click()

    changes = dialog.get_changes()
    assert {image: meta.dpi for image, meta in changes.items()} == {
        bad.id: Dpi(horizontal=400, vertical=600)
    }
    assert dialog.images_needing_fix() == []


def _select_bad_image_and_type(qtbot, text: str) -> FixDpiDialog:
    dialog = _dialog_for([_image("bad.png", Dpi())], qtbot)
    dialog.findChild(QtWidgets.QTreeView, "undefinedDpiView").selectAll()
    dialog.findChild(QtWidgets.QLineEdit, "xDpi").setText(text)
    dialog.findChild(QtWidgets.QLineEdit, "yDpi").setText(text)
    return dialog


@pytest.mark.parametrize("text", ["", "0", "1", "-5"])
def test_dialog_refuses_an_undefined_dpi(qtbot, text: str):
    dialog = _select_bad_image_and_type(qtbot, text)

    assert not dialog.findChild(QtWidgets.QPushButton, "applyBtn").isEnabled()


@pytest.mark.parametrize("text", ["2", "50", "149", "9999"])
def test_dialog_accepts_any_defined_dpi_like_the_original(qtbot, text: str):
    dialog = _select_bad_image_and_type(qtbot, text)

    assert dialog.findChild(QtWidgets.QPushButton, "applyBtn").isEnabled()


def test_dialog_limits_dpi_fields_to_four_characters(qtbot):
    dialog = _dialog_for([_image("bad.png", Dpi())], qtbot)
    field = dialog.findChild(QtWidgets.QLineEdit, "xDpi")

    assert field.maxLength() == 4


@pytest.mark.parametrize(
    ("text", "warning"),
    [
        ("100", "too small. Even if"),
        ("150", "too small for this pixel size"),
    ],
)
def test_dialog_warns_about_doubtful_dpi_in_the_field_tooltip(
    qtbot, text: str, warning: str
):
    dialog = _select_bad_image_and_type(qtbot, text)

    tooltips = [
        dialog.findChild(QtWidgets.QLineEdit, name).toolTip()
        for name in ("xDpi", "yDpi")
    ]
    assert any(warning in tooltip for tooltip in tooltips)


def test_dialog_has_no_warning_for_a_good_dpi(qtbot):
    dialog = _select_bad_image_and_type(qtbot, "300")

    assert dialog.findChild(QtWidgets.QLineEdit, "xDpi").toolTip() == ""


def _ok_button(dialog: FixDpiDialog) -> QtWidgets.QPushButton:
    """Return the dialog's OK button."""
    buttons = dialog.findChild(QtWidgets.QDialogButtonBox, "buttonBox")
    return buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)


def _keep_box(dialog: FixDpiDialog) -> QtWidgets.QCheckBox:
    """Return the box that keeps the DPI of oversized pages."""
    return dialog.findChild(QtWidgets.QCheckBox, "keepLargeSizes")


def test_dialog_can_apply_the_first_dpi_again_after_another_one(qtbot):
    dialog = _dialog_for([_image("a4.png", Dpi.uniform(300))], qtbot)
    dialog.findChild(QtWidgets.QTabWidget, "tabWidget").setCurrentIndex(1)
    dialog.findChild(QtWidgets.QTreeView, "allPagesView").selectAll()
    apply_button = dialog.findChild(QtWidgets.QPushButton, "applyBtn")

    for preset in ("600", "300"):
        dialog.findChild(QtWidgets.QComboBox, "dpiCombo").setCurrentText(preset)
        apply_button.click()

    assert dialog.get_changes() == {}


def test_dialog_ok_is_available_after_applying_a_low_dpi(qtbot):
    dialog = _select_bad_image_and_type(qtbot, "149")

    dialog.findChild(QtWidgets.QPushButton, "applyBtn").click()

    assert _ok_button(dialog).isEnabled()
    assert _keep_box(dialog).isHidden()


def test_an_oversized_page_blocks_ok_until_its_dpi_is_corrected(qtbot):
    oversized = _image("a4_tagged_72.png", Dpi.uniform(72))
    dialog = _dialog_for([oversized], qtbot)
    view = dialog.findChild(QtWidgets.QTreeView, "undefinedDpiView")
    assert view.model().index(0, 2).data() == "875 x 1238 mm"
    assert not _ok_button(dialog).isEnabled()
    assert not _keep_box(dialog).isHidden()

    view.selectAll()
    dialog.findChild(QtWidgets.QComboBox, "dpiCombo").setCurrentText("300")
    dialog.findChild(QtWidgets.QPushButton, "applyBtn").click()

    assert view.model().index(0, 2).data() == "210 x 297 mm"
    assert _ok_button(dialog).isEnabled()
    assert _keep_box(dialog).isHidden()


def _size_colour(dialog: FixDpiDialog) -> QtGui.QColor | None:
    """Colour of the first listed page's size, None for the default."""
    view = dialog.findChild(QtWidgets.QTreeView, "undefinedDpiView")
    brush = view.model().index(0, 2).data(QtCore.Qt.ItemDataRole.ForegroundRole)
    return brush.color() if brush else None


def test_an_oversized_page_is_red_until_it_is_kept(qtbot):
    dialog = _dialog_for([_image("poster.png", Dpi.uniform(72))], qtbot)
    assert _size_colour(dialog) == QtGui.QColor("red")

    _keep_box(dialog).click()

    assert _size_colour(dialog) is None


def test_an_oversized_dpi_applied_after_the_tick_needs_a_new_tick(qtbot):
    dialog = _dialog_for([_image("poster.png", Dpi.uniform(72))], qtbot)
    _keep_box(dialog).click()
    dialog.findChild(QtWidgets.QTreeView, "undefinedDpiView").selectAll()
    dialog.findChild(QtWidgets.QLineEdit, "xDpi").setText("30")
    dialog.findChild(QtWidgets.QLineEdit, "yDpi").setText("30")

    dialog.findChild(QtWidgets.QPushButton, "applyBtn").click()

    assert not _keep_box(dialog).isChecked()
    assert not _ok_button(dialog).isEnabled()


def test_keeping_large_sizes_confirms_only_the_oversized_pages(qtbot):
    poster = _image("poster.png", Dpi.uniform(72))
    dialog = _dialog_for([poster, _image("a4.png", Dpi.uniform(300))], qtbot)

    _keep_box(dialog).click()

    assert _ok_button(dialog).isEnabled()
    changes = dialog.get_changes()
    assert list(changes) == [poster.id]
    assert changes[poster.id].size_confirmed
    assert changes[poster.id].dpi == Dpi.uniform(72)


def test_keeping_large_sizes_does_not_settle_an_undefined_dpi(qtbot):
    dialog = _dialog_for(
        [_image("poster.png", Dpi.uniform(72)), _image("bad.png", Dpi())], qtbot
    )

    _keep_box(dialog).click()

    assert not _ok_button(dialog).isEnabled()


@pytest.mark.parametrize("confirmed_before", [True, False])
def test_a_scan_that_decodes_larger_while_the_dialog_is_open_stays_unconfirmed(
    qtbot, confirmed_before
):
    poster = _image("poster.png", Dpi.uniform(72))
    poster.metadata.size_confirmed = confirmed_before
    project = Project(images=[poster])
    dialog = _dialog_for(project.images, qtbot)
    if not confirmed_before:
        _keep_box(dialog).click()

    project.store_source_size(poster.id, 20000, 30000)

    assert dialog.get_changes() == {}


def test_a_dpi_applied_before_a_scan_decodes_larger_keeps_the_decoded_size(qtbot):
    scan = _image("a4.png", Dpi())
    project = Project(images=[scan])
    dialog = _dialog_for(project.images, qtbot)
    dialog.findChild(QtWidgets.QTreeView, "undefinedDpiView").selectAll()
    dialog.findChild(QtWidgets.QComboBox, "dpiCombo").setCurrentText("300")
    dialog.findChild(QtWidgets.QPushButton, "applyBtn").click()

    project.store_source_size(scan.id, 2500, 3600)

    assert dialog.get_changes() == {
        scan.id: ImageMetadata(width=2500, height=3600, dpi=Dpi.uniform(300))
    }


def _write_oversized_scan(directory: pathlib.Path) -> None:
    """Write a page whose 72 dpi tag makes it 706 x 1058 mm."""
    directory.mkdir()
    Image.new("1", (2000, 3000), 1).save(directory / "big.png", dpi=(72, 72))


def test_a_kept_poster_is_not_asked_about_again_when_its_project_is_reopened(
    main_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    respond_to_modal: Callable[..., None],
    tmp_path: pathlib.Path,
):
    _write_oversized_scan(tmp_path / "raw")
    fix_dpi.schedule(None, keep_large=True)
    _new_project(
        main_window,
        _files_dialog_factory(tmp_path / "raw", ["big.png"], tmp_path / "out"),
        respond_to_modal,
    )
    assert fix_dpi.listed == [["big.png"]]
    assert main_window.project is not None
    path = tmp_path / "poster.json"
    main_window.project.save(path)
    main_window.modified = False

    assert main_window.open_project_file(path)

    assert len(fix_dpi.dialogs) == 1
    assert main_window.project.images[0].metadata.dpi == Dpi.uniform(72)


def test_opening_a_project_with_an_unconfirmed_oversized_page_asks(
    main_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    tmp_path: pathlib.Path,
):
    _write_oversized_scan(tmp_path / "raw")
    project = Project(output_directory=tmp_path / "out")
    project.output_directory.mkdir()
    for image_id, metadata in list_image_pages(tmp_path / "raw" / "big.png"):
        project.add_image(image_id, metadata)
    project.save(tmp_path / "old.json")
    fix_dpi.schedule(300)

    assert main_window.open_project_file(tmp_path / "old.json")

    assert fix_dpi.listed == [["big.png"]]
    assert main_window.project is not None
    assert main_window.project.images[0].metadata.dpi == Dpi.uniform(300)
    assert main_window.modified


def test_dialog_combo_follows_typed_values(qtbot):
    dialog = _select_bad_image_and_type(qtbot, "600")

    assert dialog.findChild(QtWidgets.QComboBox, "dpiCombo").currentText() == "600"


def test_dialog_tells_pages_of_one_multi_page_file_apart(qtbot):
    first = _image("scan.tif", Dpi(), page=1)
    second = _image("scan.tif", Dpi.uniform(300), page=2)
    dialog = _dialog_for([first, second], qtbot)
    dialog.findChild(QtWidgets.QTreeView, "undefinedDpiView").selectAll()
    dialog.findChild(QtWidgets.QLineEdit, "xDpi").setText("300")
    dialog.findChild(QtWidgets.QLineEdit, "yDpi").setText("300")

    dialog.findChild(QtWidgets.QPushButton, "applyBtn").click()

    assert list(dialog.get_changes()) == [first.id]


def test_dialog_presets_fill_both_dpi_fields(qtbot):
    dialog = _dialog_for([_image("bad.png", Dpi())], qtbot)

    dialog.findChild(QtWidgets.QComboBox, "dpiCombo").setCurrentText("600")

    assert dialog.findChild(QtWidgets.QLineEdit, "xDpi").text() == "600"
    assert dialog.findChild(QtWidgets.QLineEdit, "yDpi").text() == "600"


def test_image_without_dpi_is_read_as_undefined(tmp_path: pathlib.Path):
    [path] = _write_scans(tmp_path / "raw", ["a.png"], dpi=None)

    [(_, metadata)] = list_image_pages(path)

    assert not metadata.is_dpi_ok()


def _save_undefined_dpi_project(tmp_path: pathlib.Path) -> pathlib.Path:
    from scantailor.core.project import Project

    paths = _write_scans(tmp_path / "raw", ["a.png"], dpi=None)
    project = Project(output_directory=tmp_path / "out")
    project.output_directory.mkdir()
    for image_id, metadata in list_image_pages(paths[0]):
        project.add_image(image_id, metadata)
    project_file = tmp_path / "book.ScanTailor"
    project.save(project_file)
    return project_file


def test_opening_a_project_with_undefined_dpi_asks_and_stores_the_chosen_dpi(
    main_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    file_dialogs,
    tmp_path: pathlib.Path,
):
    fix_dpi.schedule(300)
    file_dialogs.open_file = str(_save_undefined_dpi_project(tmp_path))

    main_window.actionOpenProject.trigger()

    assert len(fix_dpi.dialogs) == 1
    assert main_window.project is not None
    assert main_window.project.images[0].metadata.dpi == Dpi.uniform(300)
    assert main_window.modified


def test_cancelling_fix_dpi_while_opening_a_project_leaves_it_unopened(
    main_window: MainWindowManager,
    fix_dpi: FixDpiDriver,
    file_dialogs,
    tmp_path: pathlib.Path,
):
    fix_dpi.schedule(None, accept=False)
    file_dialogs.open_file = str(_save_undefined_dpi_project(tmp_path))

    main_window.actionOpenProject.trigger()

    assert len(fix_dpi.dialogs) == 1
    assert main_window.project is None


def _select_all_pages(dialog: FixDpiDialog) -> None:
    dialog.findChild(QtWidgets.QTabWidget, "tabWidget").setCurrentIndex(1)
    dialog.findChild(QtWidgets.QTreeView, "allPagesView").selectAll()


def test_dialog_prefills_fields_with_the_dpi_of_the_selected_image(qtbot):
    dialog = _dialog_for([_image("ok.png", Dpi.uniform(300))], qtbot)

    _select_all_pages(dialog)

    assert dialog.findChild(QtWidgets.QLineEdit, "xDpi").text() == "300"
    assert dialog.findChild(QtWidgets.QLineEdit, "yDpi").text() == "300"


def test_dialog_leaves_fields_empty_when_selected_images_disagree(qtbot):
    dialog = _dialog_for(
        [_image("a.png", Dpi.uniform(300)), _image("b.png", Dpi.uniform(600))], qtbot
    )

    _select_all_pages(dialog)

    assert dialog.findChild(QtWidgets.QLineEdit, "xDpi").text() == ""


def test_dialog_apply_is_disabled_until_the_value_differs_from_the_selection(qtbot):
    dialog = _dialog_for([_image("ok.png", Dpi.uniform(300))], qtbot)
    _select_all_pages(dialog)
    apply_btn = dialog.findChild(QtWidgets.QPushButton, "applyBtn")
    assert not apply_btn.isEnabled()

    dialog.findChild(QtWidgets.QLineEdit, "xDpi").setText("400")

    assert apply_btn.isEnabled()


def test_dialog_marks_an_empty_dpi_field_as_an_error(qtbot):
    dialog = _select_bad_image_and_type(qtbot, "")
    field = dialog.findChild(QtWidgets.QLineEdit, "xDpi")

    error_colour = field.palette().color(QtGui.QPalette.ColorRole.Text)

    assert error_colour == QtGui.QColor(QtCore.Qt.GlobalColor.red)
