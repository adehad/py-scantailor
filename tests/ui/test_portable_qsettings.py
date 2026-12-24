"""QSettings of a portable program stay in its config folder."""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6 import QtCore, QtWidgets

from scantailor.core.portable import PORTABLE_CONFIG_DIR
from scantailor.main import use_portable_qsettings

pytestmark = pytest.mark.usefixtures("restored_qsettings")


@pytest.fixture
def restored_qsettings(qapp: QtWidgets.QApplication) -> Iterator[None]:
    previous_format = QtCore.QSettings.defaultFormat()
    previous_names = (
        QtCore.QCoreApplication.organizationName(),
        QtCore.QCoreApplication.applicationName(),
    )
    QtCore.QCoreApplication.setOrganizationName("ScanTailor")
    QtCore.QCoreApplication.setApplicationName("pyScanTailor")
    yield
    QtCore.QSettings.setDefaultFormat(previous_format)
    QtCore.QCoreApplication.setOrganizationName(previous_names[0])
    QtCore.QCoreApplication.setApplicationName(previous_names[1])


def test_portable_qsettings_write_an_ini_file_in_the_config_folder(tmp_path):
    config = tmp_path / PORTABLE_CONFIG_DIR
    config.mkdir()

    assert use_portable_qsettings(config)
    settings = QtCore.QSettings()
    settings.setValue("mainWindow/maximized", True)
    settings.sync()

    assert Path(settings.fileName()) == config / "ScanTailor" / "pyScanTailor.ini"
    assert Path(settings.fileName()).is_file()


def test_a_program_that_is_not_portable_keeps_the_default_format(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    before = QtCore.QSettings.defaultFormat()

    assert not use_portable_qsettings()
    assert QtCore.QSettings.defaultFormat() == before
