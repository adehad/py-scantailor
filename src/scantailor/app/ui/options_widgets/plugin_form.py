"""The controls of a plugin's settings, drawn from its manifest."""

import math
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from typing import Any

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt
from scantailor_plugin.settings import (
    BoolSetting,
    ChoiceSetting,
    NumberSetting,
    PathSetting,
    Setting,
    TextSetting,
)

from scantailor.app.ui.theme.stylesheet import SPACE_S

_FEWEST_DECIMALS = 2
_USUAL_DECIMALS = 6
_STEPS_ACROSS_A_RANGE = 20
_LARGEST_WHOLE = 2**31 - 1
_LARGEST_FRACTION = 1e12
_MOST_SLIDER_STEPS = 1000


class PluginForm(QtWidgets.QWidget):
    """One control per setting, each with the plugin's own title and description.

    Signals:
        changed: The user changed a setting. Args: values (dict[str, Any]), the
            settings that differ from their default.
    """

    changed = QtCore.Signal(object)

    def __init__(
        self,
        fields: Sequence[Setting],
        values: Mapping[str, Any],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Draw the controls.

        Args:
            fields (Sequence[Setting]): The manifest's settings.
            values (Mapping[str, Any]): Chosen values by setting name. One that the
                setting does not accept is left at its default.
            parent (QtWidgets.QWidget | None): Parent widget.
        """
        super().__init__(parent)
        self._defaults = {field.name: field.default for field in fields}
        self._values = {
            field.name: values[field.name]
            if field.name in values and field.problem_with(values[field.name]) is None
            else field.default
            for field in fields
        }
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for field in fields:
            control = self._control_of(field)
            if not isinstance(field, BoolSetting):
                label = QtWidgets.QLabel(field.title, self)
                label.setTextFormat(Qt.TextFormat.PlainText)
                label.setWordWrap(True)
                layout.addWidget(label)
            layout.addWidget(control)
            if field.description:
                note = QtWidgets.QLabel(field.description, self)
                note.setTextFormat(Qt.TextFormat.PlainText)
                note.setProperty("textRole", "small")
                note.setWordWrap(True)
                note.setContentsMargins(0, 0, 0, SPACE_S)
                layout.addWidget(note)

    def values(self) -> dict[str, Any]:
        """Return the settings that differ from their default."""
        return {
            name: value
            for name, value in self._values.items()
            if value != self._defaults[name]
        }

    def _control_of(self, field: Setting) -> QtWidgets.QWidget:
        value: Any = self._values[field.name]

        def store(new: Any) -> None:
            if new != self._values[field.name]:
                self._values[field.name] = new
                self.changed.emit(self.values())

        match field:
            case BoolSetting():
                control = _check_box(field.title, value, store)
            case ChoiceSetting():
                control = _drop_down(field.choices, value, store)
            case NumberSetting():
                control = _number_box(field, value, store)
            case TextSetting():
                control = _text_box(value, store)
            case PathSetting():
                control = _path_box(value, store, self.tr("Browse..."))
        editor = control
        if type(control) is QtWidgets.QWidget:
            kind = (
                QtWidgets.QLineEdit
                if isinstance(field, PathSetting)
                else QtWidgets.QAbstractSpinBox
            )
            editor = control.findChild(kind) or control
        editor.setObjectName(field.name)
        editor.setAccessibleName(field.title)
        return control


def _check_box(
    title: str, value: bool, store: Callable[[Any], None]
) -> QtWidgets.QWidget:
    box = QtWidgets.QCheckBox(title.replace("&", "&&"))
    box.setChecked(value)
    box.toggled.connect(store)
    return box


def _drop_down(
    choices: list[str], value: str, store: Callable[[Any], None]
) -> QtWidgets.QWidget:
    box = QtWidgets.QComboBox()
    box.addItems(choices)
    box.setCurrentText(value)
    box.currentTextChanged.connect(store)
    return box


def _text_box(value: str, store: Callable[[Any], None]) -> QtWidgets.QLineEdit:
    box = QtWidgets.QLineEdit(value)
    # Each change discards the words found so far, so wait for the whole text.
    box.editingFinished.connect(lambda: store(box.text()))
    return box


def _path_box(
    value: str, store: Callable[[Any], None], browse_text: str
) -> QtWidgets.QWidget:
    row = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    box = _text_box(value, store)
    browse = QtWidgets.QPushButton(browse_text)

    def choose() -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(row, browse_text, box.text())
        if chosen:
            box.setText(chosen)
            store(chosen)

    browse.clicked.connect(choose)
    layout.addWidget(box, 1)
    layout.addWidget(browse)
    return row


class _DecimalBox(QtWidgets.QDoubleSpinBox):
    """A number box that shows only the decimals its value has."""

    def textFromValue(self, value: float) -> str:
        """Write a value.

        Args:
            value (float): The value.

        Returns:
            str: Its text, with at least two decimals unless the box has fewer.
        """
        locale = self.locale()
        locale.setNumberOptions(QtCore.QLocale.NumberOption.OmitGroupSeparator)
        shown = max(_FEWEST_DECIMALS, _decimals_of(value))
        return locale.toString(value, "f", min(self.decimals(), shown))


def _number_box(
    field: NumberSetting, value: float, store: Callable[[Any], None]
) -> QtWidgets.QWidget:
    known = [
        v for v in (value, field.default, field.minimum, field.maximum) if v is not None
    ]
    if field.whole and all(abs(v) <= _LARGEST_WHOLE for v in known):
        box = _whole_box(field)
    else:
        box = _decimal_box(field, known)
    # Typing 12 would otherwise count as choosing 1 first.
    box.setKeyboardTracking(False)
    box.setValue(value)  # type: ignore[arg-type]
    box.valueChanged.connect(lambda new: store(round(new) if field.whole else new))
    if field.minimum is None or field.maximum is None:
        return box
    row = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(_slider_for(box), 1)
    layout.addWidget(box)
    return row


def _whole_box(field: NumberSetting) -> QtWidgets.QSpinBox:
    box = QtWidgets.QSpinBox()
    box.setRange(
        math.ceil(_or(field.minimum, -_LARGEST_WHOLE)),
        math.floor(_or(field.maximum, _LARGEST_WHOLE)),
    )
    return box


def _decimal_box(
    field: NumberSetting, known: Sequence[float]
) -> QtWidgets.QDoubleSpinBox:
    box = _DecimalBox()
    box.setDecimals(
        0 if field.whole else max(_USUAL_DECIMALS, *map(_decimals_of, known))
    )
    box.setRange(
        _or(field.minimum, min(-_LARGEST_FRACTION, *known)),
        _or(field.maximum, max(_LARGEST_FRACTION, *known)),
    )
    if not field.whole and field.minimum is not None and field.maximum is not None:
        box.setSingleStep((field.maximum - field.minimum) / _STEPS_ACROSS_A_RANGE)
    return box


def _slider_for(
    box: QtWidgets.QSpinBox | QtWidgets.QDoubleSpinBox,
) -> QtWidgets.QSlider:
    """Make a slider over the same range, in the box's steps when they are few."""
    slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
    low, span = box.minimum(), box.maximum() - box.minimum()
    steps = min(round(span / box.singleStep()), _MOST_SLIDER_STEPS) if span else 0
    slider.setRange(0, steps)

    def show_value(value: float) -> None:
        with QtCore.QSignalBlocker(slider):
            slider.setValue(round((value - low) / span * steps) if span else 0)

    def choose(place: int) -> None:
        value = low + place * span / steps
        if isinstance(box, QtWidgets.QSpinBox):
            box.setValue(round(value))
        else:
            box.setValue(value)

    show_value(box.value())
    box.valueChanged.connect(show_value)
    slider.valueChanged.connect(choose)
    return slider


def _decimals_of(value: float) -> int:
    exponent = Decimal(repr(value)).normalize().as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def _or(limit: float | None, otherwise: float) -> float:
    return otherwise if limit is None else limit
