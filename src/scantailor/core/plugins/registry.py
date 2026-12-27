"""The plugins a user has added, stored beside the application's settings.

A plugin is its folder. What it is called and which settings it has are known only once
its code has run, which the user allows by enabling or checking it.
"""

import json
import os
import subprocess
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any, Self

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scantailor_plugin import PluginError
from scantailor_plugin.client import PluginProcess
from scantailor_plugin.manifest import Manifest
from scantailor_plugin.models import FROM_ANY_VERSION
from scantailor_plugin.settings import PathSetting, Setting, find_problems

from scantailor.core.plugins.environments import (
    Environment,
    Stopper,
    run,
    system_libraries,
)
from scantailor.core.settings import ApplicationSettings

PLUGINS_FILE = "plugins.json"
# Held while the file is read or changed, never while a plugin runs.
_LOCK = Lock()


class RegisteredPlugin(BaseModel):
    """A plugin folder and how to run it.

    Attributes:
        folder: The plugin folder.
        environment: The Python that runs it.
        enabled: Whether the user allowed it to run.
        manifest: What the plugin said about itself when it last started, or None
            when it never has.
        paths: Values of its path settings. They can name a program, so they belong
            to the computer and a project cannot choose them.
    """

    model_config = ConfigDict(frozen=True)

    folder: Path
    environment: Environment
    enabled: bool = False
    manifest: Manifest | None = None
    paths: dict[str, str] = Field(default_factory=dict)

    @property
    def id(self) -> str:
        """The plugin's id, or its folder's name until it has said its id."""
        return self.folder.name if self.manifest is None else self.manifest.id

    @property
    def name(self) -> str:
        """The plugin's name, or its folder's until it has said its name."""
        return self.folder.name if self.manifest is None else self.manifest.name

    @property
    def settings(self) -> list[Setting]:
        """What can be set, as far as it is known."""
        return [] if self.manifest is None else self.manifest.settings

    def settings_for(self, chosen: Mapping[str, Any]) -> dict[str, Any]:
        """Join a project's settings with the paths of this computer.

        Args:
            chosen (Mapping[str, Any]): The project's settings. Paths among them are
                left out, and so are values this version of the plugin does not
                accept, because another version may have saved them.

        Returns:
            dict[str, Any]: Settings that differ from their default.
        """
        names = self._path_names()
        left_out = names | find_problems(self.settings, chosen).keys()
        shared = {name: value for name, value in chosen.items() if name not in left_out}
        return shared | {n: path for n, path in self.paths.items() if n in names}

    def warn_of_left_out_settings(self, chosen: Mapping[str, Any]) -> None:
        """Log which of a project's settings will use their default instead.

        Args:
            chosen (Mapping[str, Any]): The project's settings.
        """
        for problem in find_problems(self.settings, chosen).values():
            logger.warning("{}: using the default, {}", self.id, problem)

    def split_settings(
        self, values: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Divide settings into those of the project and the paths of this computer.

        Args:
            values (Mapping[str, Any]): Settings by name.

        Returns:
            tuple[dict[str, Any], dict[str, str]]: The project's part and the paths.
        """
        names = self._path_names()
        shared = {name: value for name, value in values.items() if name not in names}
        return shared, {name: values[name] for name in names & values.keys()}

    def _path_names(self) -> set[str]:
        return {each.name for each in self.settings if isinstance(each, PathSetting)}

    def commands(self) -> list[str]:
        """List the commands ScanTailor runs for this plugin, to show the user.

        Returns:
            list[str]: Command lines in the order they run.

        Raises:
            PluginError: When the environment has no Python or uv is missing.
        """
        prepare = self.environment.prepare_command(self.folder)
        if prepare is None:
            python = str(self.environment.python(self.folder))
        else:
            python = "python"
        serve = [python, "-m", "scantailor_plugin", "serve", str(self.folder)]
        return [subprocess.list2cmdline(c) for c in (prepare, serve) if c is not None]

    def prepare(self, stopper: Stopper | None = None) -> None:
        """Install the plugin's packages, when its environment does that.

        Args:
            stopper (Stopper | None): Lets another thread end it.

        Raises:
            PluginError: When that fails or was stopped.
        """
        command = self.environment.prepare_command(self.folder)
        if command is not None:
            run(command, self.folder, self.environment.variables(), stopper=stopper)

    def start(
        self, stopper: Stopper, log: Callable[[str], None] | None = None
    ) -> PluginProcess:
        """Run the plugin's code and wait until it has loaded.

        Args:
            stopper (Stopper): Lets another thread end it. Tell it to follow nothing
                before closing the process.
            log (Callable[[str], None] | None): Called with each line the plugin
                prints, from another thread.

        Returns:
            PluginProcess: The process, ready for pages.

        Raises:
            PluginError: When it does not start or the folder now holds another
                plugin.
        """
        python = str(self.environment.python(self.folder))
        with system_libraries():
            process = PluginProcess(
                [python], self.folder, env=self.environment.variables(), log=log
            )
        stopper.follow(process.kill)
        try:
            process.wait_until_ready()
        except BaseException:
            stopper.follow(None)
            raise
        if self.manifest is not None and process.manifest.id != self.id:
            stopper.follow(None)
            process.close()
            raise PluginError(
                f"{self.folder} now holds the plugin {process.manifest.id!r}, not "
                f"{self.id!r}. Remove it and add it again"
            )
        return process


class PluginRegistry(BaseModel):
    """Every plugin the user has added."""

    plugins: list[RegisteredPlugin] = Field(default_factory=list)

    @staticmethod
    def path() -> Path:
        """Return the file the plugins are stored in."""
        return ApplicationSettings.get_config_path().with_name(PLUGINS_FILE)

    @classmethod
    def load(cls) -> Self:
        """Read the stored plugins.

        Returns:
            PluginRegistry: The plugins, none when nothing is stored.

        Raises:
            PluginError: When the file cannot be read, so that saving does not
                replace a list the user could still repair.
        """
        with _LOCK:
            return cls._read()

    @classmethod
    def _read(cls) -> Self:
        path = cls.path()
        try:
            return cls.model_validate_json(
                path.read_text(encoding="utf-8"), context=FROM_ANY_VERSION
            )
        except FileNotFoundError:
            return cls()
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            raise PluginError(f"cannot read {path}: {error}") from error

    def save(self) -> None:
        """Store the plugins."""
        path = self.path()
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        os.replace(temporary, path)

    @classmethod
    @contextmanager
    def changing(cls) -> Iterator[Self]:
        """Read the stored plugins, and store them again after the block.

        Keep the block short and start no plugin in it. Other threads wait for it, and
        a change that another process stores meanwhile is lost.

        Yields:
            PluginRegistry: The plugins, to be changed.

        Raises:
            PluginError: When the file cannot be read.
            OSError: When it cannot be written.
        """
        with _LOCK:
            registry = cls._read()
            yield registry
            registry.save()

    @classmethod
    def enable(cls, name: str, stopper: Stopper | None = None) -> None:
        """Install a plugin's packages, ask what it is, and store that it may run.

        Args:
            name (str): Its id or folder.
            stopper (Stopper | None): Lets another thread end it.

        Raises:
            PluginError: When it is not installed, its packages cannot be installed
                or it does not start.
            OSError: When the change cannot be stored.
        """
        stopper = stopper or Stopper()
        plugin = cls.load().look_up(name)
        plugin.prepare(stopper)
        process = plugin.start(stopper)
        stopper.follow(None)
        process.close()
        with cls.changing() as registry:
            registry.set_manifest(plugin.folder, process.manifest)
            registry.set_enabled(str(plugin.folder), True)

    def find(self, plugin_id: str) -> RegisteredPlugin:
        """Look a plugin up.

        Args:
            plugin_id (str): Its id, or the name of its folder when it never ran.

        Returns:
            RegisteredPlugin: The plugin.

        Raises:
            PluginError: When the user has not added it, or two that never ran have
                folders of this name.
        """
        found = [plugin for plugin in self.plugins if plugin.id == plugin_id]
        # An id is certain, unlike the name of a folder.
        found = [p for p in found if p.manifest is not None] or found
        if len(found) > 1:
            raise PluginError(
                f"two plugins are called {plugin_id!r}. Use the path of the folder"
            )
        if not found:
            raise PluginError(f"the plugin {plugin_id!r} is not installed")
        return found[0]

    def look_up(self, name: str) -> RegisteredPlugin:
        """Look up a plugin that the user names.

        Args:
            name (str): As for ``find``, or the path of its folder.

        Returns:
            RegisteredPlugin: The plugin.

        Raises:
            PluginError: As for ``find``.
        """
        folder = Path(name).resolve()
        same = (plugin for plugin in self.plugins if plugin.folder == folder)
        return next(same, None) or self.find(name)

    def find_enabled(self, plugin_id: str) -> RegisteredPlugin:
        """Look up a plugin that is about to run.

        Args:
            plugin_id (str): Its id.

        Returns:
            RegisteredPlugin: The plugin, whose manifest is known.

        Raises:
            PluginError: When it is not installed or not enabled.
        """
        plugin = self.find(plugin_id)
        if not plugin.enabled or plugin.manifest is None:
            raise PluginError(f"the plugin {plugin_id!r} is not enabled")
        return plugin

    def add(self, folder: Path, environment: Environment) -> RegisteredPlugin:
        """Add a plugin without running it. It stays off until the user enables it.

        Args:
            folder (pathlib.Path): The plugin folder.
            environment (Environment): The Python that runs it.

        Returns:
            RegisteredPlugin: The plugin.

        Raises:
            PluginError: When the folder has no ``plugin.py`` or is already added.
        """
        folder = folder.resolve()
        if not (folder / "plugin.py").is_file():
            raise PluginError(f"{folder} has no plugin.py")
        if any(other.folder == folder for other in self.plugins):
            raise PluginError(f"{folder} is already added")
        plugin = RegisteredPlugin(folder=folder, environment=environment)
        self.plugins.append(plugin)
        return plugin

    def set_manifest(self, folder: Path, manifest: Manifest) -> None:
        """Take over what a plugin said about itself, if the user has added it.

        Args:
            folder (pathlib.Path): Its folder.
            manifest (Manifest): What it said.

        Raises:
            PluginError: When another plugin has the same id.
        """
        others = [p for p in self.plugins if p.folder != folder and p.manifest]
        for other in others:
            if other.id == manifest.id:
                raise PluginError(
                    f"the plugin {manifest.id!r} is already installed from "
                    f"{other.folder}"
                )
        for plugin in self.plugins:
            if plugin.folder == folder:
                self._change(plugin, {"manifest": manifest})
                break

    @classmethod
    def refresh(cls, plugin: RegisteredPlugin, manifest: Manifest) -> RegisteredPlugin:
        """Store what a plugin said about itself when it differs from last time.

        Args:
            plugin (RegisteredPlugin): The plugin as it was loaded.
            manifest (Manifest): What it said now.

        Returns:
            RegisteredPlugin: The plugin with its present manifest.

        Raises:
            PluginError: When another plugin has the same id.
        """
        if manifest == plugin.manifest:
            return plugin
        try:
            with cls.changing() as registry:
                registry.set_manifest(plugin.folder, manifest)
        except OSError as error:
            logger.warning("Cannot store the settings of {}: {}", manifest.id, error)
        return plugin.model_copy(update={"manifest": manifest})

    def set_enabled(self, name: str, enabled: bool) -> RegisteredPlugin:
        """Allow a plugin to run, or stop allowing it.

        Args:
            name (str): Its id or folder.
            enabled (bool): Whether it may run.

        Returns:
            RegisteredPlugin: The changed plugin.

        Raises:
            PluginError: When it is not installed.
        """
        return self._change(self.look_up(name), {"enabled": enabled})

    def set_paths(self, plugin_id: str, paths: Mapping[str, str]) -> RegisteredPlugin:
        """Store the values of a plugin's path settings.

        Args:
            plugin_id (str): Its id.
            paths (Mapping[str, str]): Those that differ from their default.

        Returns:
            RegisteredPlugin: The changed plugin.

        Raises:
            PluginError: When it is not installed.
        """
        return self._change(self.find(plugin_id), {"paths": dict(paths)})

    def _change(
        self, plugin: RegisteredPlugin, update: dict[str, Any]
    ) -> RegisteredPlugin:
        changed = plugin.model_copy(update=update)
        self.plugins[self.plugins.index(plugin)] = changed
        return changed

    def remove(self, name: str) -> None:
        """Forget a plugin and leave its folder alone.

        Args:
            name (str): Its id or folder.

        Raises:
            PluginError: When it is not installed.
        """
        self.plugins.remove(self.look_up(name))
