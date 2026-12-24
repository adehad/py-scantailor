import os
import sys
from pathlib import Path
from threading import Event, Thread

import pytest
from scantailor_plugin import PluginError

from scantailor.core.plugins import environments
from scantailor.core.plugins import registry as registry_module
from scantailor.core.plugins.environments import (
    ApplicationEnvironment,
    PythonEnvironment,
    Stopper,
    UvEnvironment,
    run,
)
from scantailor.core.plugins.registry import PluginRegistry
from scantailor.core.settings import ApplicationSettings
from tests.core.fake_ocr_plugin import SOURCE, write_fake_plugin


@pytest.fixture
def plugin_folder(tmp_path):
    ApplicationSettings.set_config_path(tmp_path / "config" / "settings.json")
    yield write_fake_plugin(tmp_path / "plugin")
    ApplicationSettings.reset_instance()


@pytest.fixture
def uv_calls(monkeypatch):
    """Record what would be run instead of running uv."""
    calls = []

    def record(command, folder, variables, **options):
        calls.append(command[1:])
        return environments.Written("/found/python\n", "")

    monkeypatch.setattr(environments.shutil, "which", lambda name: name)
    monkeypatch.setattr(environments, "run", record)
    monkeypatch.setattr(registry_module, "run", record)
    return calls


def test_an_added_plugin_is_stored_disabled_and_can_be_enabled_and_removed(
    plugin_folder,
):
    registry = PluginRegistry.load()
    registry.add(plugin_folder, PythonEnvironment(path=Path(sys.executable)))
    registry.save()

    stored = PluginRegistry.load()
    with pytest.raises(PluginError, match="not enabled"):
        stored.find_enabled("fake-ocr")
    stored.set_enabled("fake-ocr", True)
    assert stored.find_enabled("fake-ocr").folder == plugin_folder
    stored.remove("fake-ocr")

    assert stored.plugins == []
    assert (plugin_folder / "plugin.py").is_file()


def test_a_project_cannot_choose_the_paths_of_a_plugin(plugin_folder):
    registry = PluginRegistry()
    registry.add(plugin_folder, ApplicationEnvironment())
    plugin = registry.set_paths("fake-ocr", {"program": "mine"})

    settings = plugin.settings_for({"word": "x", "program": "theirs"})

    assert settings == {"word": "x", "program": "mine"}


def test_a_second_plugin_with_the_same_id_is_refused(plugin_folder, tmp_path):
    registry = PluginRegistry()
    registry.add(plugin_folder, ApplicationEnvironment())

    with pytest.raises(PluginError, match="already installed"):
        registry.add(write_fake_plugin(tmp_path / "copy"), ApplicationEnvironment())


def test_a_plugin_that_imports_the_application_cannot_be_added(plugin_folder):
    (plugin_folder / "plugin.py").write_text("import scantailor")

    with pytest.raises(PluginError, match="cannot import scantailor"):
        PluginRegistry().add(plugin_folder, ApplicationEnvironment())


def test_a_folder_that_now_holds_another_plugin_does_not_run_under_the_old_id(
    plugin_folder,
):
    plugin = PluginRegistry().add(plugin_folder, ApplicationEnvironment())
    manifest = plugin_folder / "scantailor-plugin.json"
    manifest.write_text(manifest.read_text().replace("fake-ocr", "other-ocr"))

    with pytest.raises(PluginError, match="now holds the plugin 'other-ocr'"):
        plugin.manifest()


def test_a_damaged_list_is_reported_and_not_replaced(plugin_folder):
    PluginRegistry().save()
    PluginRegistry.path().write_text("{", encoding="utf-8")

    with pytest.raises(PluginError, match="cannot read"):
        PluginRegistry.load()


def test_uv_installs_a_project_from_its_lock_file_when_it_is_enabled(
    plugin_folder, uv_calls
):
    (plugin_folder / "pyproject.toml").touch()
    (plugin_folder / "uv.lock").touch()
    with PluginRegistry.changing() as registry:
        registry.add(plugin_folder, UvEnvironment())

    PluginRegistry.enable("fake-ocr")
    plugin = PluginRegistry.load().find_enabled("fake-ocr")
    python = plugin.environment.python(plugin.folder)

    project = ["--project", str(plugin_folder)]
    assert uv_calls == [
        ["sync", *project, "--compile-bytecode", "--locked"],
        ["python", "find", *project],
    ]
    assert python == Path("/found/python")


def test_a_change_made_during_an_installation_is_kept(
    plugin_folder, tmp_path, monkeypatch
):
    other = write_fake_plugin(
        tmp_path / "other", SOURCE.replace('"fake-ocr"', '"other-ocr"')
    )
    with PluginRegistry.changing() as registry:
        registry.add(plugin_folder, ApplicationEnvironment())

    def add_another(plugin, stopper=None):
        with PluginRegistry.changing() as registry:
            registry.add(other, ApplicationEnvironment())

    monkeypatch.setattr(registry_module.RegisteredPlugin, "prepare", add_another)
    PluginRegistry.enable("fake-ocr")

    stored = PluginRegistry.load().plugins
    assert [(p.id, p.enabled) for p in stored] == [
        ("fake-ocr", True),
        ("other-ocr", False),
    ]


def test_uv_reads_the_packages_from_the_script_when_there_is_no_project(
    plugin_folder, uv_calls
):
    script = plugin_folder / "plugin.py"
    script.write_text("# /// script\n# dependencies = []\n# ///\n")

    UvEnvironment().python(plugin_folder)

    assert uv_calls == [["python", "find", "--script", str(script)]]


def test_uv_refuses_a_plugin_that_declares_no_packages(plugin_folder, uv_calls):
    with pytest.raises(PluginError, match="does not say which packages"):
        UvEnvironment().prepare_command(plugin_folder)


def test_a_missing_uv_is_named(plugin_folder, monkeypatch):
    monkeypatch.setattr(environments.shutil, "which", lambda name: None)
    (plugin_folder / "pyproject.toml").touch()

    with pytest.raises(PluginError, match="uv is not installed"):
        UvEnvironment().prepare_command(plugin_folder)


@pytest.mark.parametrize("layout", ["Scripts/python.exe", "bin/python"])
def test_a_virtual_environment_folder_stands_for_its_python(tmp_path, layout):
    python = tmp_path / layout
    python.parent.mkdir()
    python.touch()

    assert PythonEnvironment(path=tmp_path).python(tmp_path) == python


def test_a_packaged_build_has_no_python_to_lend(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    with pytest.raises(PluginError, match="packaged"):
        ApplicationEnvironment().python(tmp_path)


def test_another_python_does_not_inherit_what_describes_this_one(monkeypatch, tmp_path):
    theirs = os.pathsep.join(["tools", "bin"])
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setenv("QT_PLUGIN_PATH", str(tmp_path / "PySide6" / "plugins"))
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path / "PySide6"), theirs]))
    monkeypatch.setenv("PYTHONPATH", "ours")
    monkeypatch.setenv("LD_LIBRARY_PATH", "bundled")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "theirs")
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    variables = UvEnvironment().variables()

    assert "PYTHONPATH" not in variables
    assert variables["LD_LIBRARY_PATH"] == "theirs"
    assert "QT_PLUGIN_PATH" not in variables
    assert variables["PATH"] == theirs


def test_stopping_ends_a_program_that_would_never_end(tmp_path):
    started = Event()

    class Announced(Stopper):
        def follow(self, process):
            super().follow(process)
            started.set()

    stopper, errors = Announced(), []

    def work():
        forever = "import threading; threading.Event().wait()"
        try:
            run(
                [sys.executable, "-c", forever],
                tmp_path,
                dict(os.environ),
                stopper=stopper,
            )
        except PluginError as error:
            errors.append(str(error))

    job = Thread(target=work)
    job.start()
    started.wait()
    stopper.stop()
    job.join()

    assert errors == ["stopped"]
