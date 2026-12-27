import os
import sys
from pathlib import Path
from threading import Event, Lock, Thread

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
from tests.core.fake_plugin import (
    install_plugin,
    switch_plugin,
    write_fake_plugin,
)


@pytest.fixture
def plugin_folder(tmp_path, monkeypatch):
    """A plugin that is not added yet, and an empty list of plugins."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, sys.path)))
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


def test_adding_a_plugin_does_not_run_it(plugin_folder, tmp_path):
    ran = tmp_path / "ran"
    switch_plugin(plugin_folder, touch=str(ran))
    with PluginRegistry.changing() as registry:
        plugin = registry.add(plugin_folder, ApplicationEnvironment())

    assert (plugin.id, plugin.name, plugin.manifest) == ("plugin", "plugin", None)
    assert not ran.exists()
    with pytest.raises(PluginError, match="not enabled"):
        PluginRegistry.load().find_enabled("plugin")

    PluginRegistry.enable("plugin")
    assert ran.exists()


def test_an_enabled_plugin_is_stored_with_what_it_says_about_itself(plugin_folder):
    with PluginRegistry.changing() as registry:
        registry.add(plugin_folder, ApplicationEnvironment())
    PluginRegistry.enable(str(plugin_folder))

    stored = PluginRegistry.load()
    plugin = stored.find_enabled("fake-words")
    assert (plugin.name, plugin.folder) == ("Fake words", plugin_folder)
    assert [field.name for field in plugin.settings][:2] == ["word", "on_second_page"]
    stored.remove("fake-words")

    assert stored.plugins == []
    assert (plugin_folder / "plugin.py").is_file()


def test_a_project_cannot_choose_the_paths_of_a_plugin(plugin_folder):
    install_plugin(plugin_folder)
    plugin = PluginRegistry.load().set_paths("fake-words", {"program": "mine"})

    settings = plugin.settings_for({"word": "x", "program": "theirs"})

    assert settings == {"word": "x", "program": "mine"}


def test_a_second_plugin_with_the_same_id_cannot_be_enabled(plugin_folder, tmp_path):
    install_plugin(plugin_folder)
    copy = write_fake_plugin(tmp_path / "copy")
    with PluginRegistry.changing() as registry:
        registry.add(copy, ApplicationEnvironment())

    with pytest.raises(PluginError, match="'fake-words' is already installed from"):
        PluginRegistry.enable("copy")

    assert not PluginRegistry.load().find("copy").enabled


def test_folders_of_the_same_name_must_be_told_apart_by_their_path(
    plugin_folder, tmp_path
):
    (tmp_path / "more").mkdir()
    other = write_fake_plugin(tmp_path / "more" / "plugin")
    registry = PluginRegistry()
    registry.add(plugin_folder, ApplicationEnvironment())
    registry.add(other, ApplicationEnvironment())

    with pytest.raises(PluginError, match="Use the path of the folder"):
        registry.look_up("plugin")
    assert registry.look_up(str(other)).folder == other


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda folder: (folder / "plugin.py").unlink(), "has no plugin.py"),
        (lambda folder: install_plugin(folder), "is already added"),
    ],
    ids=["no code", "twice"],
)
def test_a_folder_that_cannot_be_added_says_why(plugin_folder, make, message):
    make(plugin_folder)

    with pytest.raises(PluginError, match=message):
        PluginRegistry.load().add(plugin_folder, ApplicationEnvironment())


def test_a_damaged_list_is_reported_and_not_replaced(plugin_folder):
    PluginRegistry().save()
    PluginRegistry.path().write_text("{", encoding="utf-8")

    with pytest.raises(PluginError, match="cannot read"):
        PluginRegistry.load()


def test_uv_installs_a_project_from_its_lock_file_before_it_is_started(
    plugin_folder, uv_calls
):
    (plugin_folder / "pyproject.toml").touch()
    (plugin_folder / "uv.lock").touch()
    plugin = PluginRegistry().add(plugin_folder, UvEnvironment())

    plugin.prepare()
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
    other = write_fake_plugin(tmp_path / "other")
    with PluginRegistry.changing() as registry:
        registry.add(plugin_folder, ApplicationEnvironment())

    def add_another(plugin, stopper=None):
        with PluginRegistry.changing() as registry:
            registry.add(other, ApplicationEnvironment())

    monkeypatch.setattr(registry_module.RegisteredPlugin, "prepare", add_another)
    PluginRegistry.enable("plugin")

    stored = PluginRegistry.load().plugins
    assert [(p.id, p.enabled) for p in stored] == [
        ("fake-words", True),
        ("other", False),
    ]


def test_what_a_plugin_says_and_a_change_in_the_window_are_both_kept(
    plugin_folder, monkeypatch
):
    waiting = Event()

    class Announced:
        def __init__(self):
            self.lock = Lock()

        def __enter__(self):
            if not self.lock.acquire(blocking=False):
                waiting.set()
                self.lock.acquire()

        def __exit__(self, *_):
            self.lock.release()

    known = install_plugin(plugin_folder)
    newer = known.manifest.model_copy(update={"version": "2"})
    monkeypatch.setattr(registry_module, "_LOCK", Announced())
    job = Thread(target=PluginRegistry.refresh, args=(known, newer))

    with PluginRegistry.changing() as registry:
        job.start()
        assert waiting.wait(60)
        registry.set_enabled("fake-words", False)
    job.join()

    (stored,) = PluginRegistry.load().plugins
    assert (stored.enabled, stored.manifest.version) == (False, "2")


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
