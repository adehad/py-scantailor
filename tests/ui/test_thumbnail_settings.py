"""Thumbnail cell size, render resolution and column mode follow the settings."""

import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QDockWidget, QMainWindow, QWidget
from pytestqt.qtbot import QtBot

from scantailor.app.ui.thumbnails import PictureSize, ThumbnailListWidget
from scantailor.core.models import ImageId, PageId
from scantailor.core.project import ImageMetadata, Project
from scantailor.core.settings import ApplicationSettings
from tests.ui.conftest import flush_events
from tests.ui.hosting import show_in_host

SOURCE_SIZE = QSize(800, 1200)


# Two worker threads making their first PySide call at the same moment deadlock
# in shiboken's per-module feature import.
_RENDER_LOCK = threading.Lock()


def render(_page: PageId, _stage: str, _size: PictureSize) -> QImage:
    with _RENDER_LOCK:
        image = QImage(SOURCE_SIZE, QImage.Format.Format_RGB32)
        image.fill(QColor("steelblue"))
    return image


@pytest.fixture
def project() -> Project:
    project = Project()
    for number in range(1, 5):
        project.add_image(
            ImageId(file_path=Path(f"page_{number}.png")),
            ImageMetadata(width=800, height=1200),
        )
    return project


@pytest.fixture
def widget(qtbot: QtBot, host: QWidget, project: Project) -> ThumbnailListWidget:
    thumbnails = ThumbnailListWidget(
        render,
        project,
        stage="s",
        thumbnail_size=QSize(100, 100),
        minimum_picture_size=QSize(100, 100),
        parent=host,
    )
    show_in_host(qtbot, thumbnails, 700, 700)
    return thumbnails


def rendered_size(qtbot: QtBot, widget: ThumbnailListWidget, row: int = 0) -> QSize:
    index = widget.model.index(row)
    qtbot.waitUntil(
        lambda: widget.model.data(index, Qt.ItemDataRole.DecorationRole) is not None,
        timeout=5000,
    )
    return widget.model.data(index, Qt.ItemDataRole.DecorationRole).size()


def move_to_scaling(
    monkeypatch: pytest.MonkeyPatch, widget: ThumbnailListWidget, ratio: float
) -> None:
    """Do what Qt does when the window reaches a screen with another scaling."""
    monkeypatch.setattr(widget, "devicePixelRatioF", lambda: ratio)
    QApplication.sendEvent(widget, QEvent(QEvent.Type.DevicePixelRatioChange))


def cell(widget: ThumbnailListWidget, row: int) -> tuple[int, int]:
    rect = widget.item_rect(widget.pages()[row])
    return rect.x(), rect.y()


class TestCellSize:
    def test_a_larger_cell_size_makes_the_cells_larger(
        self, widget: ThumbnailListWidget
    ) -> None:
        before = widget.item_rect(widget.pages()[0])

        widget.set_cell_size(QSize(200, 160))

        after = widget.item_rect(widget.pages()[0])
        assert after.width() - before.width() == 100
        assert after.height() - before.height() == 60

    def test_the_view_is_wide_enough_for_one_cell_and_a_scroll_bar(
        self, widget: ThumbnailListWidget
    ) -> None:
        widget.set_cell_size(QSize(300, 160))

        assert widget.view.minimumWidth() > widget.cell_size.width() + 24


class TestPictureSize:
    def test_thumbnails_fit_the_picture_size(
        self, qtbot: QtBot, widget: ThumbnailListWidget
    ) -> None:
        size = rendered_size(qtbot, widget)

        assert size.height() == 100
        assert size.width() == pytest.approx(100 * 800 / 1200, abs=1)

    @pytest.mark.parametrize(
        ("cell_size", "ratio", "minimum", "box"),
        [
            pytest.param((250, 160), 1.0, (200, 200), (250, 200), id="minimum"),
            pytest.param((250, 160), 1.25, (1, 1), (313, 200), id="rounded up"),
            pytest.param((275, 176), 2.0, (200, 200), (550, 352), id="magnified"),
        ],
    )
    def test_the_picture_fills_the_cell_in_device_pixels_or_the_minimum(
        self, monkeypatch, widget, cell_size, ratio, minimum, box
    ):
        widget.set_minimum_picture_size(QSize(*minimum))
        move_to_scaling(monkeypatch, widget, ratio)

        widget.set_cell_size(QSize(*cell_size))

        assert widget.model.picture_size == PictureSize(box, cell_size)

    def test_a_scaling_change_remakes_thumbnails_and_shows_the_old_ones_meanwhile(
        self, qtbot, monkeypatch, widget
    ):
        old = rendered_size(qtbot, widget)
        widget.model.wait_for_idle()
        flush_events()
        index = widget.model.index(0)

        with _RENDER_LOCK:
            move_to_scaling(monkeypatch, widget, 2.0)
            meanwhile = widget.model.data(index, Qt.ItemDataRole.DecorationRole)
            assert meanwhile is not None
            assert meanwhile.size() == old

        qtbot.waitUntil(lambda: rendered_size(qtbot, widget).height() == 200)

    def test_a_lower_scaling_keeps_the_sharper_thumbnails(
        self, qtbot, monkeypatch, widget
    ):
        move_to_scaling(monkeypatch, widget, 2.0)
        qtbot.waitUntil(lambda: rendered_size(qtbot, widget).height() == 200)

        move_to_scaling(monkeypatch, widget, 1.0)
        rendered_size(qtbot, widget)
        widget.model.wait_for_idle()
        flush_events()

        assert rendered_size(qtbot, widget).height() == 200

    def test_a_list_docked_back_follows_the_window_it_returns_to(
        self, qtbot, monkeypatch, project
    ):
        window = QMainWindow()
        qtbot.addWidget(window)
        dock = QDockWidget(window)
        thumbnails = ThumbnailListWidget(
            render, project, thumbnail_size=QSize(100, 100), parent=dock
        )
        dock.setWidget(thumbnails)
        window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        window.show()
        dock.setFloating(True)
        move_to_scaling(monkeypatch, thumbnails, 1.5)
        assert thumbnails.model.picture_size.box == (150, 150)

        monkeypatch.setattr(thumbnails, "devicePixelRatioF", lambda: 1.0)
        dock.setFloating(False)

        assert thumbnails.model.picture_size.box == (100, 100)


class CountedList:
    """A list of portrait pages that counts its renders.

    Args:
        qtbot (QtBot): Waits until the window is exposed.
        host (QWidget): Window to show the list in.
        page_count (int): Pages in the list.
        directory (Path | None): Where thumbnails are kept on disk, if at all.
    """

    def __init__(
        self,
        qtbot: QtBot,
        host: QWidget,
        page_count: int,
        directory: Path | None = None,
    ) -> None:
        """Show the list and let it settle."""
        self.renders = 0
        project = Project()
        for number in range(page_count):
            project.add_image(
                ImageId(file_path=Path(f"page_{number}.png")),
                ImageMetadata(width=800, height=1200),
            )

        def counted(page: PageId, stage: str, size: PictureSize) -> QImage:
            self.renders += 1
            return render(page, stage, size)

        self.widget = ThumbnailListWidget(
            counted,
            project,
            stage="s",
            file_digest=lambda _page, _stage: "digest",
            cache_directory=directory,
            thumbnail_size=QSize(250, 160),
            minimum_picture_size=QSize(200, 200),
            thread_count=1,
            parent=host,
        )
        show_in_host(qtbot, self.widget, 700, 700)
        self.settle()

    def settle(self) -> int:
        """Repaint everything a few times; return how many renders that took."""
        before = self.renders
        for _ in range(5):
            self.widget.grab()
            self.widget.model.wait_for_idle()
            flush_events()
        return self.renders - before

    def cells_in_view(self) -> int:
        """Return how many cells are at least partly visible."""
        area = self.widget.view.viewport().rect()
        return sum(
            self.widget.item_rect(page).intersects(area) for page in self.widget.pages()
        )


def test_cells_in_view_keep_their_pictures_when_they_exceed_the_memory_budget(
    qtbot, host, monkeypatch
):
    shown = CountedList(qtbot, host, page_count=40)
    cache = shown.widget.model.cache
    monkeypatch.setattr(cache, "_memory_budget", 0)
    bar = shown.widget.view.verticalScrollBar()
    row = shown.widget.item_rect(shown.widget.pages()[0]).height()

    for position in (3 * row, row // 2, 2 * row):
        bar.setValue(position)
        # Only the cells that came into view are painted here.
        flush_events()
        shown.widget.model.wait_for_idle()
        flush_events()

        assert shown.settle() == 0
        assert len(cache) == shown.cells_in_view()

    shown.widget.set_stage("t")
    shown.settle()
    assert len(cache) == shown.cells_in_view(), "the other stage's are not kept"


@pytest.mark.parametrize("source", ["memory", "disk"])
def test_a_zoom_step_renders_only_pages_drawn_larger_than_their_pictures(
    qtbot, host, tmp_path, source
):
    shown = CountedList(qtbot, host, page_count=4, directory=tmp_path / "thumbs")

    def renders_at(width: int, height: int) -> int:
        if source == "disk":
            shown.widget.model.cache.clear()
        shown.widget.set_cell_size(QSize(width, height))
        return shown.settle()

    assert [renders_at(225, 144), renders_at(100, 64), renders_at(300, 192)] == [0] * 3
    assert renders_at(325, 208) == 4
    assert renders_at(300, 192) == 0


def test_a_larger_minimum_size_replaces_the_pictures_in_view(qtbot, host):
    shown = CountedList(qtbot, host, page_count=4)

    shown.widget.set_minimum_picture_size(QSize(400, 400))

    qtbot.waitUntil(lambda: shown.renders == 8)


class TestColumns:
    def test_default_fills_the_width_with_several_columns(
        self, widget: ThumbnailListWidget
    ) -> None:
        assert cell(widget, 0)[1] == cell(widget, 1)[1]
        assert cell(widget, 0)[0] != cell(widget, 1)[0]

    def test_single_column_stacks_the_thumbnails(
        self, widget: ThumbnailListWidget
    ) -> None:
        widget.set_single_column(True)

        assert cell(widget, 0)[0] == cell(widget, 1)[0]
        assert cell(widget, 0)[1] < cell(widget, 1)[1]

    def test_multi_column_comes_back(self, widget: ThumbnailListWidget) -> None:
        widget.set_single_column(True)

        widget.set_single_column(False)

        assert cell(widget, 0)[1] == cell(widget, 1)[1]

    def test_a_narrow_view_wraps_to_further_rows(
        self, qtbot: QtBot, widget: ThumbnailListWidget
    ) -> None:
        widget.set_cell_size(QSize(250, 160))
        widget.window().resize(widget.view.minimumWidth() + 40, 700)
        flush_events()

        assert cell(widget, 0)[0] == cell(widget, 1)[0]


class TestApplySettings:
    def test_all_three_options_are_taken_from_the_settings(
        self, qtbot: QtBot, widget: ThumbnailListWidget
    ) -> None:
        settings = ApplicationSettings(
            thumbnail_quality_width=240,
            thumbnail_quality_height=240,
            max_thumbnail_width=300.0,
            max_thumbnail_height=192.0,
            single_column_thumbnail_display=True,
        )

        widget.apply_settings(settings)

        assert widget.model.picture_size == PictureSize((300, 240), (300, 192))
        assert widget.cell_size == QSize(300, 192)
        assert cell(widget, 0)[0] == cell(widget, 1)[0]
        qtbot.waitUntil(lambda: rendered_size(qtbot, widget).height() == 240)

    def test_changed_settings_replace_earlier_ones(
        self, widget: ThumbnailListWidget
    ) -> None:
        widget.apply_settings(ApplicationSettings(single_column_thumbnail_display=True))

        widget.apply_settings(
            ApplicationSettings(
                single_column_thumbnail_display=False,
                max_thumbnail_width=120.0,
                max_thumbnail_height=77.0,
            )
        )

        assert widget.cell_size == QSize(120, 77)
        assert cell(widget, 0)[1] == cell(widget, 1)[1]
