"""Tests for the cross-platform light and dark look."""

import pathlib
import re

import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from scantailor.app.ui import theme
from scantailor.app.ui.theme import docks, fonts, stylesheet
from scantailor.app.ui.theme.tokens import DARK, LIGHT
from tests.ui.conftest import flush_events

SRC_ROOT = pathlib.Path(theme.__file__).resolve().parents[3]


def window_lightness(qapp: QtWidgets.QApplication) -> int:
    return qapp.palette().window().color().lightness()


class FakeSystem:
    """Stands in for the platform colour scheme, which offscreen cannot change."""

    def __init__(self, app: QtWidgets.QApplication, monkeypatch) -> None:
        self._app = app
        self.scheme = QtCore.Qt.ColorScheme.Light
        monkeypatch.setattr(theme, "system_color_scheme", lambda _app: self.scheme)

    def switch(self, scheme: QtCore.Qt.ColorScheme) -> None:
        """Change the scheme and notify as the platform would."""
        self.scheme = scheme
        self._app.styleHints().colorSchemeChanged.emit(scheme)


@pytest.fixture
def system(qapp, monkeypatch) -> FakeSystem:
    return FakeSystem(qapp, monkeypatch)


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_forced_scheme_sets_stylesheet_and_returns_scheme(qapp, scheme):
    assert theme.apply_theme(qapp, scheme) == scheme
    assert qapp.styleSheet().strip()


def test_only_auto_light_and_dark_are_modes(qapp):
    assert theme.THEME_MODES == ("auto", "light", "dark")


def test_unknown_mode_falls_back_to_auto(qapp, system):
    system.scheme = QtCore.Qt.ColorScheme.Dark
    assert theme.apply_theme(qapp, "native") == "dark"


def test_auto_follows_the_operating_system_scheme(qapp, system):
    system.scheme = QtCore.Qt.ColorScheme.Dark
    assert theme.apply_theme(qapp) == "dark"
    dark = window_lightness(qapp)
    system.scheme = QtCore.Qt.ColorScheme.Light
    assert theme.apply_theme(qapp) == "light"
    assert window_lightness(qapp) > dark


def test_auto_updates_live_when_the_scheme_changes(qapp, system):
    theme.apply_theme(qapp)
    light = window_lightness(qapp)
    system.switch(QtCore.Qt.ColorScheme.Dark)
    dark = window_lightness(qapp)
    system.switch(QtCore.Qt.ColorScheme.Light)
    assert dark < light
    assert window_lightness(qapp) == light


def test_unknown_system_scheme_is_treated_as_light(qapp, system):
    system.scheme = QtCore.Qt.ColorScheme.Unknown
    assert theme.resolve_scheme(qapp, "auto") == "light"
    assert theme.resolve_scheme(qapp, "dark") == "dark"


def test_forced_mode_ignores_later_scheme_changes(qapp, system):
    theme.apply_theme(qapp, "light")
    light = window_lightness(qapp)
    system.switch(QtCore.Qt.ColorScheme.Dark)
    assert window_lightness(qapp) == light


def test_settings_force_a_scheme_against_the_system(qapp, system):
    system.scheme = QtCore.Qt.ColorScheme.Dark
    QtCore.QSettings().setValue(theme.SETTINGS_KEY, "light")
    assert theme.apply_theme(qapp) == "light"
    system.switch(QtCore.Qt.ColorScheme.Dark)
    assert qapp.palette().window().color().lightness() > 128


def test_environment_overrides_settings(qapp, monkeypatch):
    QtCore.QSettings().setValue(theme.SETTINGS_KEY, "light")
    monkeypatch.setenv(theme.THEME_ENV_VAR, "dark")
    assert theme.apply_theme(qapp) == "dark"


def test_setting_auto_follows_the_system(qapp, system):
    system.scheme = QtCore.Qt.ColorScheme.Dark
    QtCore.QSettings().setValue(theme.SETTINGS_KEY, "auto")
    assert theme.apply_theme(qapp) == "dark"


def test_unknown_environment_value_falls_back_to_auto(qapp, system, monkeypatch):
    system.scheme = QtCore.Qt.ColorScheme.Dark
    monkeypatch.setenv(theme.THEME_ENV_VAR, "bogus")
    assert theme.resolve_mode() == "auto"
    assert theme.apply_theme(qapp) == "dark"


def test_applying_twice_installs_one_controller(qapp):
    theme.apply_theme(qapp, "light")
    theme.apply_theme(qapp, "dark")
    controllers = qapp.findChildren(QtCore.QObject, "scantailorThemeController")
    assert len(controllers) == 1


def test_palette_accent_matches_the_scheme(qapp):
    theme.apply_theme(qapp, "light")
    light_accent = qapp.palette().color(QtGui.QPalette.ColorRole.Accent)
    theme.apply_theme(qapp, "dark")
    dark_accent = qapp.palette().color(QtGui.QPalette.ColorRole.Accent)
    assert light_accent.isValid()
    assert light_accent != dark_accent


def test_selection_highlight_is_translucent_so_delegates_do_not_paint_solid_blocks(
    qapp,
):
    theme.apply_theme(qapp, "light")
    highlight = qapp.palette().highlight().color()
    assert 0 < highlight.alpha() < 128


def test_stylesheet_glyph_files_exist_and_are_referenced(qapp):
    theme.apply_theme(qapp, "dark")
    sheet = qapp.styleSheet()
    for glyph in ("chevron_down", "chevron_up", "check"):
        assert f"{glyph}.svg" in sheet
    paths = re.findall(r"url\(([^)]+\.svg)\)", sheet)
    assert paths
    assert all(QtCore.QFile.exists(path) for path in paths)


def test_stylesheet_glyphs_are_painted_in_theme_colours_not_black(qapp):
    theme.apply_theme(qapp, "dark")
    path = re.findall(r"url\(([^)]*chevron_down\.svg)\)", qapp.styleSheet())[0]
    content = pathlib.Path(path).read_text("utf-8").lower()
    assert "currentcolor" not in content
    assert "#9aa3b5" in content


def test_stylesheet_has_no_lint_waiver_and_no_font_size_in_points(qapp):
    source = (pathlib.Path(theme.__file__).parent / "stylesheet.py").read_text("utf-8")
    assert "noqa" not in source
    theme.apply_theme(qapp, "light")
    assert "pt;" not in qapp.styleSheet()


def test_no_windows_backdrop_code_remains_anywhere_in_the_sources():
    pattern = re.compile(r"\bDWM|\bMica\b|dwmapi|backdrop", re.IGNORECASE)
    offenders = [
        str(path.relative_to(SRC_ROOT))
        for path in SRC_ROOT.rglob("*.py")
        if path.name != "resources_rc.py" and pattern.search(path.read_text("utf-8"))
    ]
    assert offenders == []
    assert not (pathlib.Path(theme.__file__).parent / "backdrop.py").exists()


def test_thumbnail_current_frame_has_no_hard_coded_colour():
    source = (SRC_ROOT / "app/ui/thumbnails/widget.py").read_text("utf-8")
    assert "#e8a200" not in source.lower()
    assert "ColorRole.Accent" in source


def test_main_window_form_has_no_inline_tool_button_styles():
    form = (SRC_ROOT / "app/ui/MainWindow.ui").read_text("utf-8")
    assert "QToolButton:" not in form


def test_bundled_fonts_load_and_provide_both_families(qapp):
    families = fonts.load_fonts()
    assert "Inter" in families
    assert "Noto Sans KR" in families
    database_styles = QtGui.QFontDatabase.styles("Inter")
    assert {"Regular", "Medium", "SemiBold"} <= set(database_styles)


def test_app_font_is_inter_with_noto_for_hangul_sized_from_the_system_font(qapp):
    theme.apply_theme(qapp, "light")
    font = qapp.font()
    system = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.GeneralFont)
    assert font.families() == ["Inter", "Noto Sans KR"]
    assert QtGui.QFontInfo(font).family() == "Inter"
    assert font.pointSizeF() == pytest.approx(system.pointSizeF() * fonts.BODY_RATIO)


def test_small_text_is_never_below_the_system_font_size(qapp):
    theme.apply_theme(qapp, "light")
    system = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.GeneralFont)
    assert fonts.small(qapp.font()).pointSizeF() >= system.pointSizeF() - 1e-6


def test_stylesheet_sets_no_body_font_size_and_scales_the_rest_from_the_app_font(qapp):
    theme.apply_theme(qapp, "light")
    body = fonts.pixel_size(qapp.font())
    sizes = {int(px) for px in re.findall(r"font-size: (\d+)px", qapp.styleSheet())}
    assert round(body) not in sizes
    assert sizes == {
        round(body * fonts.SMALL_RATIO),
        round(body * fonts.PANEL_HEADING_RATIO),
        round(body * fonts.DISPLAY_RATIO),
    }


def raise_app_font(qapp: QtWidgets.QApplication, points: float) -> None:
    font = qapp.font()
    font.setPointSizeF(font.pointSizeF() + points)
    qapp.setFont(font)
    qapp.processEvents()


def test_raising_the_app_font_grows_headings_body_and_small_text(qapp, qtbot):
    theme.apply_theme(qapp, "light")
    window = QtWidgets.QWidget()
    qtbot.addWidget(window)
    layout = QtWidgets.QVBoxLayout(window)
    body = QtWidgets.QLabel("Body")
    hint = QtWidgets.QLabel("Hint")
    hint.setProperty("textRole", "small")
    spin = QtWidgets.QSpinBox()
    dock = QtWidgets.QDockWidget("Filters")
    for widget in (body, hint, spin, dock):
        layout.addWidget(widget)
    window.show()
    qtbot.waitExposed(window)

    def sizes() -> list[int]:
        return [QtGui.QFontInfo(w.font()).pixelSize() for w in (body, hint, spin, dock)]

    before = sizes()
    raise_app_font(qapp, 4)
    after = sizes()

    assert all(new > old for old, new in zip(before, after, strict=True)), (
        before,
        after,
    )
    assert after[3] > after[0] > after[1]


def test_spin_boxes_use_tabular_figures(qapp, qtbot):
    theme.apply_theme(qapp, "light")
    spin = QtWidgets.QDoubleSpinBox()
    qtbot.addWidget(spin)
    spin.ensurePolished()
    assert spin.font().isFeatureSet(QtGui.QFont.Tag("tnum"))
    assert spin.font().featureValue(QtGui.QFont.Tag("tnum")) == 1


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_a_checked_radio_button_keeps_its_round_ring(qapp, qtbot, scheme):
    theme.apply_theme(qapp, scheme)
    button = QtWidgets.QRadioButton("Auto")
    qtbot.addWidget(button)
    button.setChecked(True)
    button.show()
    option = QtWidgets.QStyleOptionButton()
    button.initStyleOption(option)
    ring = button.style().subElementRect(
        QtWidgets.QStyle.SubElement.SE_RadioButtonIndicator, option, button
    )
    image = QtGui.QImage(button.size(), QtGui.QImage.Format.Format_ARGB32)
    image.fill(QtCore.Qt.GlobalColor.transparent)
    button.render(
        image,
        QtCore.QPoint(),
        QtGui.QRegion(),
        QtWidgets.QWidget.RenderFlag.DrawChildren,
    )
    tokens = LIGHT if scheme == "light" else DARK
    accent = QtGui.QColor(tokens.accent)

    left_edge = image.pixelColor(ring.left(), ring.center().y())
    assert abs(left_edge.blue() - accent.blue()) < 40
    assert image.pixelColor(ring.center()) == accent
    assert image.pixelColor(ring.topLeft()).alpha() == 0


def test_spin_box_text_starts_inside_the_field_padding(qapp, qtbot):
    theme.apply_theme(qapp, "light")
    spin = QtWidgets.QDoubleSpinBox()
    qtbot.addWidget(spin)
    spin.resize(130, stylesheet.CONTROL_HEIGHT)
    spin.show()
    qtbot.waitExposed(spin)
    editor = spin.lineEdit()
    text_left = editor.x() + editor.textMargins().left()
    assert text_left == stylesheet.FIELD_BORDER + stylesheet.FIELD_PADDING_X


def test_spin_box_text_keeps_its_place_when_the_editor_moves(qapp, qtbot):
    theme.apply_theme(qapp, "light")
    spin = QtWidgets.QDoubleSpinBox()
    qtbot.addWidget(spin)
    spin.show()
    qtbot.waitExposed(spin)
    editor = spin.lineEdit()

    editor.move(editor.x() + 3, editor.y())

    text_left = editor.x() + editor.textMargins().left()
    assert text_left == stylesheet.FIELD_BORDER + stylesheet.FIELD_PADDING_X


def test_an_options_dock_is_widened_when_it_first_shows(qapp, qtbot):
    theme.apply_theme(qapp, "light")
    dock = QtWidgets.QDockWidget()
    qtbot.addWidget(dock)

    dock.show()

    assert dock.minimumWidth() == docks.OPTIONS_DOCK_MIN_WIDTH


def test_the_theme_filters_application_events_once(qapp, monkeypatch):
    """Each filter runs Python for every event of every widget."""
    installed = []
    install = qapp.installEventFilter
    monkeypatch.setattr(
        qapp, "installEventFilter", lambda f: (installed.append(f), install(f))
    )

    theme.apply_theme(qapp, "light")

    assert len(installed) == 1


def test_line_edits_keep_proportional_figures(qapp, qtbot):
    theme.apply_theme(qapp, "light")
    edit = QtWidgets.QLineEdit()
    qtbot.addWidget(edit)
    edit.ensurePolished()
    assert not edit.font().isFeatureSet(QtGui.QFont.Tag("tnum"))


def test_semantic_roles_are_green_and_red_for_each_scheme():
    assert (LIGHT.positive, DARK.positive) == ("#008a1a", "#5ccf72")
    for tokens in (LIGHT, DARK):
        positive, danger = QtGui.QColor(tokens.positive), QtGui.QColor(tokens.danger)
        assert positive.green() > positive.red() and positive.green() > positive.blue()
        assert danger.red() > danger.green() and danger.red() > danger.blue()


def test_dark_tab_bar_draws_no_base_line_outside_the_pane_border(qapp):
    theme.apply_theme(qapp, "dark")
    sheet = qapp.styleSheet()

    assert "qproperty-drawBase: 0" in sheet
    assert f"border: 1px solid {DARK.panel_border}; border-radius" in sheet


def test_dark_dialog_tab_bar_shows_no_white_line_beside_the_tabs(qapp, qtbot):
    from scantailor.app.ui.dialogs.settings import SettingsDialog
    from scantailor.core.settings import ApplicationSettings

    theme.apply_theme(qapp, "dark")
    dialog = SettingsDialog(ApplicationSettings())
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.wait_exposed(dialog)
    tabs = dialog.findChild(QtWidgets.QTabWidget)
    assert tabs is not None

    image = dialog.grab().toImage()
    bar = tabs.tabBar()
    top_left = bar.mapTo(dialog, QtCore.QPoint(0, 0))
    last_tab = bar.tabRect(tabs.count() - 1)
    for y in range(top_left.y() - 2, top_left.y() + 2):
        for x in range(top_left.x() + last_tab.right() + 10, image.width() - 20):
            assert image.pixelColor(x, y).lightness() < 150, (x, y)


@pytest.mark.parametrize("scheme", theme.SCHEMES)
def test_deskew_arc_and_handles_are_drawn_in_the_theme_accent(qapp, qtbot, scheme):
    from scantailor.app.ui.image_views.deskew import DeskewImageView

    theme.apply_theme(qapp, scheme)
    view = DeskewImageView()
    qtbot.addWidget(view)
    view.resize(500, 400)
    view.show()
    qtbot.wait_exposed(view)
    accent = QtGui.QColor((DARK if scheme == "dark" else LIGHT).accent)
    size = view.viewport().size()
    image = QtGui.QImage(size, QtGui.QImage.Format.Format_ARGB32)
    image.fill(QtCore.Qt.GlobalColor.transparent)

    painter = QtGui.QPainter(image)
    view._paint_rotation_arcs(painter)
    painter.end()

    opaque = {
        QtGui.QColor(image.pixel(x, y)).rgb()
        for y in range(image.height())
        for x in range(image.width())
        if QtGui.qAlpha(image.pixel(x, y)) == 255
    }
    assert view.palette().color(QtGui.QPalette.ColorRole.Accent) == accent
    assert accent.rgb() in opaque


def test_default_layouts_take_margins_and_gaps_from_the_spacing_scale(qapp, qtbot):
    theme.apply_theme(qapp, "light")
    dialog = QtWidgets.QDialog()
    qtbot.addWidget(dialog)
    dialog_layout = QtWidgets.QVBoxLayout(dialog)
    panel = QtWidgets.QWidget()
    panel_layout = QtWidgets.QVBoxLayout(panel)
    group = QtWidgets.QGroupBox("Group")
    group_layout = QtWidgets.QVBoxLayout(group)
    dialog_layout.addWidget(panel)
    panel_layout.addWidget(group)

    def margins(layout: QtWidgets.QLayout) -> set[int]:
        m = layout.contentsMargins()
        return {m.left(), m.top(), m.right(), m.bottom()}

    assert margins(dialog_layout) == {stylesheet.SPACE_L}
    assert margins(panel_layout) == {stylesheet.SPACE_S}
    assert margins(group_layout) == {0}
    assert dialog_layout.spacing() == stylesheet.SPACE_S


def test_an_untitled_group_reserves_no_title_band(qapp, qtbot):
    theme.apply_theme(qapp, "light")
    titled = QtWidgets.QGroupBox("Title")
    untitled = QtWidgets.QGroupBox()
    untitled.setProperty("untitled", True)
    for group in (titled, untitled):
        qtbot.addWidget(group)
        QtWidgets.QVBoxLayout(group).addWidget(QtWidgets.QLabel("Body"))
        group.ensurePolished()
    assert untitled.contentsRect().top() == stylesheet.SPACE_M + 1
    assert titled.contentsRect().top() > untitled.contentsRect().top() + 24


@pytest.mark.parametrize("scheme", theme.SCHEMES)
def test_dock_splitters_always_show_a_grip(qapp, qtbot, scheme):
    theme.apply_theme(qapp, scheme)
    window = QtWidgets.QMainWindow()
    qtbot.addWidget(window)
    window.setCentralWidget(QtWidgets.QWidget())
    dock = QtWidgets.QDockWidget("Filters")
    dock.setWidget(QtWidgets.QWidget())
    window.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, dock)
    window.resize(600, 400)
    window.show()
    qtbot.waitExposed(window)
    flush_events()

    gutter = QtCore.QRect(
        dock.geometry().right() + 1, 0, stylesheet.SPACE_S, window.height()
    )
    image = window.grab(gutter).toImage()
    background = image.pixelColor(0, 0).lightness()
    grip = [
        (x, y)
        for y in range(image.height())
        for x in range(image.width())
        if abs(image.pixelColor(x, y).lightness() - background) > 60
    ]
    assert grip
    assert all(abs(y - image.height() / 2) < 20 for _x, y in grip)


def test_scroll_bar_handles_are_visible_without_hovering(qapp, qtbot):
    theme.apply_theme(qapp, "light")
    area = QtWidgets.QScrollArea()
    qtbot.addWidget(area)
    content = QtWidgets.QWidget()
    content.setMinimumSize(100, 2000)
    area.setWidget(content)
    area.resize(200, 300)
    area.show()
    qtbot.waitExposed(area)
    bar = area.verticalScrollBar()
    image = bar.grab().toImage()
    background = image.pixelColor(0, 0)
    handle_columns = {
        x
        for y in range(image.height())
        for x in range(image.width())
        if image.pixelColor(x, y) != background
    }
    assert len(handle_columns) >= 6
