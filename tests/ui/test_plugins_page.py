"""The Plugins page of the Settings dialog."""

import json
import shutil
import socket
import sys
from pathlib import Path

import pytest
from PySide6 import QtWidgets
from pytestqt.qtbot import QtBot

from scantailor.app.ui.dialogs.plugins_page import AddPluginDialog, PluginsPage
from scantailor.core.plugins.environments import (
    ApplicationEnvironment,
    PythonEnvironment,
    UvEnvironment,
)
from scantailor.core.plugins.registry import PluginRegistry
from tests.core.fake_ocr_plugin import SOURCE, write_fake_plugin

TIMEOUT_MS = 60_000


@pytest.fixture
def folder(tmp_path: Path, isolated_application_settings: Path) -> Path:
    """Write the fake plugin and add it, turned off.

    Returns:
        pathlib.Path: Its folder.
    """
    folder = write_fake_plugin(tmp_path / "plugin")
    registry = PluginRegistry()
    registry.add(folder, ApplicationEnvironment())
    registry.save()
    return folder


def open_page(qtbot: QtBot) -> PluginsPage:
    """Build the page.

    Args:
        qtbot (QtBot): Deletes it after the test.

    Returns:
        PluginsPage: The page.
    """
    page = PluginsPage()
    qtbot.addWidget(page, before_close_func=lambda _: page.stop())
    return page


def names(page: PluginsPage) -> list[str]:
    """Return the entries of the list.

    Args:
        page (PluginsPage): The page.

    Returns:
        list[str]: One per plugin.
    """
    found = page.findChild(QtWidgets.QListWidget, "pluginList")
    assert found is not None
    return [found.item(row).text() for row in range(found.count())]


def results(page: PluginsPage) -> list[str]:
    """Return the texts below the Test button.

    Args:
        page (PluginsPage): The page.

    Returns:
        list[str]: Step names, their outcomes and findings.
    """
    area = page.findChild(QtWidgets.QWidget, "pluginResults")
    assert area is not None
    return [
        label.text()
        for label in area.findChildren(QtWidgets.QLabel)
        if not label.isHidden()
    ]


def connection_ended(connection: socket.socket) -> bool:
    """Wait for the program at the other end to close its connection.

    Args:
        connection (socket.socket): A connection on which nothing is sent.

    Returns:
        bool: True once it has ended.
    """
    try:
        return connection.recv(1) == b""
    except ConnectionResetError:
        return True


def test_a_plugin_whose_folder_is_gone_can_still_be_removed(qtbot, tmp_path, folder):
    registry = PluginRegistry()
    registry.add(folder, UvEnvironment())
    registry.save()
    shutil.rmtree(folder)

    page = open_page(qtbot)
    assert names(page) == ["fake-ocr (off)"]
    page.findChild(QtWidgets.QPushButton, "removePlugin").click()

    assert PluginRegistry.load().plugins == []


def test_enabling_a_plugin_is_stored_at_once(qtbot, folder):
    page = open_page(qtbot)
    assert names(page) == ["Fake OCR (off)"]

    with qtbot.waitSignal(page._job.finished, timeout=TIMEOUT_MS):
        page.findChild(QtWidgets.QCheckBox, "pluginEnabled").setChecked(True)

    assert PluginRegistry.load().find("fake-ocr").enabled
    assert names(page) == ["Fake OCR"]


def test_the_test_button_lists_every_step_and_what_failed(qtbot, folder):
    (folder / "plugin.py").write_text("import nothing_like_it\n" + SOURCE, "utf-8")
    page = open_page(qtbot)

    with qtbot.waitSignal(page._job.finished, timeout=TIMEOUT_MS):
        page.findChild(QtWidgets.QPushButton, "testPlugin").click()

    shown = results(page)
    assert [text for text in shown if text in ("Passed", "Failed", "Skipped")] == [
        "Passed",
        "Failed",
        "Skipped",
        "Skipped",
        "Skipped",
    ]
    assert any("plugin.py:1" in t and "nothing_like_it" in t for t in shown)


def test_stopping_a_test_ends_the_plugin(qtbot, folder):
    listener = socket.create_server(("127.0.0.1", 0))
    listener.settimeout(TIMEOUT_MS / 1000)
    hang = f"""
import socket
import threading

connection = socket.create_connection({listener.getsockname()})
threading.Event().wait()
"""
    (folder / "plugin.py").write_text(hang + SOURCE, "utf-8")
    page = open_page(qtbot)
    button = page.findChild(QtWidgets.QPushButton, "testPlugin")
    button.click()
    assert button.text() == "Stop"
    connection, _ = listener.accept()

    with listener, connection:
        with qtbot.waitSignal(page._job.finished, timeout=TIMEOUT_MS):
            button.click()

        connection.settimeout(TIMEOUT_MS / 1000)
        assert connection_ended(connection)
    assert button.text() == "Test"
    assert results(page) == []


def test_removing_a_plugin_keeps_its_folder(qtbot, folder):
    page = open_page(qtbot)

    page.findChild(QtWidgets.QPushButton, "removePlugin").click()

    assert PluginRegistry.load().plugins == []
    assert (folder / "plugin.py").is_file()


def test_a_plugin_that_cannot_be_removed_stays_in_the_list(qtbot, monkeypatch, folder):
    page = open_page(qtbot)
    warnings: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2])
    )

    def refuse(registry):
        raise OSError("read only")

    monkeypatch.setattr(PluginRegistry, "save", refuse)
    before = names(page)
    page._remove()

    assert warnings == ["read only"]
    assert names(page) == before


def test_a_list_that_cannot_be_read_is_reported_and_not_replaced(qtbot, folder):
    PluginRegistry.path().write_text("{", "utf-8")
    page = open_page(qtbot)

    assert "cannot read" in results(page)[0]
    assert not page.findChild(QtWidgets.QPushButton, "addPlugin").isEnabled()


def test_adding_offers_the_environment_inside_the_plugin_folder(qtbot, tmp_path):
    (tmp_path / ".venv").mkdir()
    dialog = AddPluginDialog()
    qtbot.addWidget(dialog)
    ok = dialog.findChild(QtWidgets.QDialogButtonBox).buttons()[0]
    assert not ok.isEnabled()

    dialog.findChild(QtWidgets.QLineEdit, "pluginFolder").setText(str(tmp_path))
    assert dialog.environment() == UvEnvironment()
    dialog.findChild(QtWidgets.QRadioButton, "usePython").setChecked(True)

    assert ok.isEnabled()
    assert dialog.environment() == PythonEnvironment(path=tmp_path / ".venv")


def test_a_packaged_build_does_not_offer_its_own_python(qtbot, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    dialog = AddPluginDialog()
    qtbot.addWidget(dialog)

    assert dialog.findChild(QtWidgets.QRadioButton, "useApplicationPython").isHidden()


def test_an_added_plugin_is_stored_turned_off(
    qtbot, folder, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    other = write_fake_plugin(tmp_path / "other", SOURCE.replace("fake-ocr", "other"))
    monkeypatch.setattr(AddPluginDialog, "exec", lambda _: AddPluginDialog.Accepted)
    monkeypatch.setattr(AddPluginDialog, "folder", lambda _: other)
    page = open_page(qtbot)

    page.findChild(QtWidgets.QPushButton, "addPlugin").click()

    stored = json.loads(PluginRegistry.path().read_text("utf-8"))["plugins"]
    assert [(p["id"], p["enabled"]) for p in stored] == [
        ("fake-ocr", False),
        ("other", False),
    ]
