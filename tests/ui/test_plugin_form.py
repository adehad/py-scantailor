"""The controls drawn from a plugin's manifest."""

from typing import Any

import pytest
from PySide6 import QtWidgets
from pytestqt.qtbot import QtBot
from scantailor_plugin.settings import (
    BoolSetting,
    ChoiceSetting,
    NumberSetting,
    PathSetting,
    Setting,
    TextSetting,
)

from scantailor.app.ui.options_widgets.plugin_form import PluginForm
from tests.ui.conftest import FileDialogStub

FIELDS: list[Setting] = [
    BoolSetting(name="straighten", title="Straighten", default=False),
    ChoiceSetting(
        name="language", title="Language", default="en", choices=["en", "ar"]
    ),
    NumberSetting(
        name="lowest", title="Lowest", default=0.6, whole=False, minimum=0, maximum=1
    ),
    NumberSetting(name="passes", title="Passes", default=2, whole=True, minimum=1),
    TextSetting(name="extra", title="Extra", default=""),
    PathSetting(name="data", title="Data", default=""),
]


def form_with(qtbot: QtBot, **values: Any) -> tuple[PluginForm, list[dict[str, Any]]]:
    """Build a form and record what it reports.

    Args:
        qtbot (QtBot): Deletes the form after the test.
        **values (Any): The chosen settings.

    Returns:
        tuple[PluginForm, list[dict[str, Any]]]: The form and its reports.
    """
    form = PluginForm(FIELDS, values)
    qtbot.addWidget(form)
    reports: list[dict[str, Any]] = []
    form.changed.connect(reports.append)
    return form, reports


def control(form: PluginForm, kind: type, name: str) -> Any:
    """Find a setting's control.

    Args:
        form (PluginForm): The form.
        kind (type): The expected widget class.
        name (str): The setting's name.

    Returns:
        Any: The control.
    """
    found = form.findChild(kind, name)
    assert found is not None
    return found


def test_each_kind_of_setting_has_a_control_that_reports_its_change(qtbot):
    form, reports = form_with(qtbot)

    control(form, QtWidgets.QCheckBox, "straighten").setChecked(True)
    control(form, QtWidgets.QComboBox, "language").setCurrentText("ar")
    control(form, QtWidgets.QDoubleSpinBox, "lowest").setValue(0.5)
    control(form, QtWidgets.QSpinBox, "passes").setValue(3)
    extra = control(form, QtWidgets.QLineEdit, "extra")
    extra.setText("fast")
    extra.editingFinished.emit()

    assert len(reports) == 5
    assert reports[-1] == {
        "straighten": True,
        "language": "ar",
        "lowest": pytest.approx(0.5),
        "passes": 3,
        "extra": "fast",
    }


def test_a_setting_put_back_to_its_default_is_no_longer_reported(qtbot):
    form, reports = form_with(qtbot, language="ar")

    control(form, QtWidgets.QComboBox, "language").setCurrentText("en")

    assert reports == [{}]


def test_a_saved_value_that_is_no_longer_accepted_shows_the_default(qtbot):
    form, _ = form_with(qtbot, language="fr", passes=0, gone=1)

    assert form.values() == {}


def test_a_number_with_both_limits_has_a_slider_that_moves_it(qtbot):
    form, reports = form_with(qtbot)
    slider = form.findChild(QtWidgets.QSlider)
    assert slider is not None

    slider.setValue(slider.maximum())

    assert reports == [{"lowest": pytest.approx(1)}]


def test_a_fraction_with_many_decimals_is_shown_as_it_is_stored(qtbot):
    form, _ = form_with(qtbot, lowest=0.555)
    box = control(form, QtWidgets.QDoubleSpinBox, "lowest")

    assert box.value() == 0.555
    assert box.text() == box.locale().toString(0.555, "f", 3)


@pytest.mark.parametrize("largest", [2**31 - 1, 2**40])
def test_a_slider_over_a_huge_range_reaches_both_ends(qtbot, largest):
    field = NumberSetting(
        name="seed", title="Seed", default=0, whole=True, minimum=-1, maximum=largest
    )
    form = PluginForm([field], {})
    qtbot.addWidget(form)
    slider = form.findChild(QtWidgets.QSlider)
    assert slider is not None

    slider.setValue(slider.maximum())
    assert form.values() == {"seed": largest}
    slider.setValue(0)
    assert form.values() == {"seed": -1}


def test_browsing_stores_the_chosen_file(qtbot, file_dialogs: FileDialogStub):
    form, reports = form_with(qtbot)
    file_dialogs.open_file = "C:/data/ara.traineddata"

    control(form, QtWidgets.QPushButton, "").click()

    assert reports == [{"data": "C:/data/ara.traineddata"}]
