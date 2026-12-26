"""The batch processing lower panel is defined by its .ui form."""

import pytest
from PySide6 import QtCore, QtWidgets
from pytestqt.qtbot import QtBot

from scantailor.app.ui.panels import system_load
from scantailor.app.ui.panels.batch_processing import BatchProcessingLowerPanel
from scantailor.app.ui.panels.system_load import SystemLoadWidget


def _control[Control: QtWidgets.QWidget](
    parent: QtWidgets.QWidget, kind: type[Control], name: str
) -> Control:
    found = parent.findChild(kind, name)
    assert found is not None
    return found


def test_panel_shows_the_forms_system_load_widget_and_beep_checkbox(qtbot: QtBot):
    panel = BatchProcessingLowerPanel()
    qtbot.addWidget(panel)

    assert panel.findChild(SystemLoadWidget, "systemLoadWidget") is not None
    beep = panel.findChild(QtWidgets.QCheckBox, "beepWhenFinished")
    assert beep is not None
    assert beep.text() == "Beep when finished"


def test_beep_checkbox_toggle_is_reported_and_readable(qtbot: QtBot):
    panel = BatchProcessingLowerPanel()
    qtbot.addWidget(panel)

    with qtbot.waitSignal(panel.beep_setting_changed) as blocker:
        panel.set_beep_enabled(True)

    assert blocker.args == [True]
    assert panel.is_beep_enabled()


@pytest.mark.usefixtures("sixteen_processors")
def test_load_changes_are_forwarded_from_the_system_load_widget(qtbot: QtBot):
    QtCore.QSettings().setValue(system_load._SETTINGS_KEY, 1)
    panel = BatchProcessingLowerPanel()
    qtbot.addWidget(panel)

    with qtbot.waitSignal(panel.load_changed) as blocker:
        _control(panel, QtWidgets.QSlider, "slider").setValue(2)

    assert blocker.args == [2]
    assert panel.get_load() == 2


@pytest.mark.usefixtures("sixteen_processors")
def test_system_load_shows_the_saved_count_as_manual_without_saving_or_announcing_it(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
):
    QtCore.QSettings().setValue(system_load._SETTINGS_KEY, 3)
    saves: list[int] = []
    monkeypatch.setattr(SystemLoadWidget, "_save_state", lambda self: saves.append(1))
    announced: list[int] = []
    monkeypatch.setattr(
        SystemLoadWidget,
        "_on_value_changed",
        lambda self, value: announced.append(value),
    )

    widget = SystemLoadWidget()
    qtbot.addWidget(widget)

    assert widget.get_load() == 3
    assert not _control(widget, QtWidgets.QCheckBox, "automaticBox").isChecked()
    assert _control(widget, QtWidgets.QSlider, "slider").isEnabled()
    assert saves == []
    assert announced == []


@pytest.mark.usefixtures("sixteen_processors")
def test_system_load_with_nothing_saved_is_automatic_and_locks_the_slider(
    qtbot: QtBot,
):
    widget = SystemLoadWidget()
    qtbot.addWidget(widget)

    automatic = _control(widget, QtWidgets.QCheckBox, "automaticBox")
    assert automatic.isChecked()
    assert automatic.text() == "Automatic (8 on this computer)"
    assert widget.get_load() == 8
    assert not _control(widget, QtWidgets.QSlider, "slider").isEnabled()
    assert not _control(widget, QtWidgets.QToolButton, "minusBtn").isEnabled()
    assert not _control(widget, QtWidgets.QToolButton, "plusBtn").isEnabled()


@pytest.mark.usefixtures("sixteen_processors")
def test_choosing_every_processor_by_hand_is_kept_until_automatic_is_ticked_again(
    qtbot: QtBot,
):
    widget = SystemLoadWidget()
    qtbot.addWidget(widget)
    _control(widget, QtWidgets.QCheckBox, "automaticBox").setChecked(False)
    assert widget.get_load() == 8
    _control(widget, QtWidgets.QSlider, "slider").setValue(16)

    restarted = SystemLoadWidget()
    qtbot.addWidget(restarted)
    automatic = _control(restarted, QtWidgets.QCheckBox, "automaticBox")
    assert not automatic.isChecked()
    assert restarted.get_load() == 16

    automatic.setChecked(True)
    assert restarted.get_load() == 8
    assert not QtCore.QSettings().contains(system_load._SETTINGS_KEY)


def test_system_load_lays_out_its_form_so_the_panel_can_size_it(qtbot: QtBot):
    widget = SystemLoadWidget()
    qtbot.addWidget(widget)

    assert widget.layout() is not None
    assert widget.sizeHint().isValid()
    assert widget.sizeHint().width() > 0
