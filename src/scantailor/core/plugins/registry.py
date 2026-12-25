"""The plugins a user has added, stored beside the application's settings."""

import json
import os
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scantailor_plugin import PluginError
from scantailor_plugin.check import check_files
from scantailor_plugin.manifest import Manifest, read_manifest
from scantailor_plugin.settings import PathSetting

from scantailor.core.plugins.environments import Environment, Stopper, run
from scantailor.core.settings import ApplicationSettings

PLUGINS_FILE = "plugins.json"


class RegisteredPlugin(BaseModel):
    """A plugin folder and how to run it.

    Attributes:
        id: The plugin's id when it was added, which projects refer to.
        folder: The plugin folder.
        environment: The Python that runs it.
        enabled: Whether the user allowed it to run.
        paths: Values of its path settings. They can name a program, so they belong
            to the computer and a project cannot choose them.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    folder: Path
    environment: Environment
    enabled: bool = False
    paths: dict[str, str] = Field(default_factory=dict)

    def manifest(self) -> Manifest:
        """Read the plugin's manifest as it is now.

        Returns:
            Manifest: The manifest.

        Raises:
            PluginError: When it is missing or invalid, or now names another plugin.
        """
        manifest = read_manifest(self.folder)
        if manifest.id != self.id:
            raise PluginError(
                f"{self.folder} now holds the plugin {manifest.id!r}, not {self.id!r}. "
                "Remove it and add it again"
            )
        return manifest

    def settings_for(self, chosen: Mapping[str, Any]) -> dict[str, Any]:
        """Join a project's settings with the paths of this computer.

        Args:
            chosen (Mapping[str, Any]): The project's settings. Paths among them are
                left out.

        Returns:
            dict[str, Any]: Settings that differ from their default.

        Raises:
            PluginError: When the manifest cannot be read.
        """
        names = self._path_names()
        shared = {name: value for name, value in chosen.items() if name not in names}
        return shared | {n: path for n, path in self.paths.items() if n in names}

    def split_settings(
        self, values: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Divide settings into those of the project and the paths of this computer.

        Args:
            values (Mapping[str, Any]): Settings by name.

        Returns:
            tuple[dict[str, Any], dict[str, str]]: The project's part and the paths.

        Raises:
            PluginError: When the manifest cannot be read.
        """
        names = self._path_names()
        shared = {name: value for name, value in values.items() if name not in names}
        return shared, {name: values[name] for name in names & values.keys()}

    def _path_names(self) -> set[str]:
        settings = self.manifest().settings
        return {each.name for each in settings if isinstance(each, PathSetting)}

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
        path = cls.path()
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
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

        Keep the block short: a change another window or command stores meanwhile is
        lost.

        Yields:
            PluginRegistry: The plugins, to be changed.

        Raises:
            PluginError: When the file cannot be read.
            OSError: When it cannot be written.
        """
        registry = cls.load()
        yield registry
        registry.save()

    @classmethod
    def enable(cls, plugin_id: str, stopper: Stopper | None = None) -> None:
        """Install a plugin's packages and store that it may run.

        Args:
            plugin_id (str): Its id.
            stopper (Stopper | None): Lets another thread end the installation.

        Raises:
            PluginError: When it is not installed, its manifest is not valid or its
                packages cannot be installed.
            OSError: When the change cannot be stored.
        """
        plugin = cls.load().find(plugin_id)
        plugin.manifest()
        plugin.prepare(stopper)
        with cls.changing() as registry:
            registry.set_enabled(plugin_id, True)

    def find(self, plugin_id: str) -> RegisteredPlugin:
        """Look a plugin up.

        Args:
            plugin_id (str): Its id.

        Returns:
            RegisteredPlugin: The plugin.

        Raises:
            PluginError: When the user has not added it.
        """
        for plugin in self.plugins:
            if plugin.id == plugin_id:
                return plugin
        raise PluginError(f"the plugin {plugin_id!r} is not installed")

    def find_enabled(self, plugin_id: str) -> RegisteredPlugin:
        """Look up a plugin that is about to run.

        Args:
            plugin_id (str): Its id.

        Returns:
            RegisteredPlugin: The plugin.

        Raises:
            PluginError: When it is not installed or not enabled.
        """
        plugin = self.find(plugin_id)
        if not plugin.enabled:
            raise PluginError(f"the plugin {plugin_id!r} is not enabled")
        return plugin

    def add(self, folder: Path, environment: Environment) -> RegisteredPlugin:
        """Add a plugin, which stays disabled until the user enables it.

        Args:
            folder (pathlib.Path): The plugin folder.
            environment (Environment): The Python that runs it.

        Returns:
            RegisteredPlugin: The plugin.

        Raises:
            PluginError: When its files are not valid or its id is taken.
        """
        folder = folder.resolve()
        errors = [f.message for f in check_files(folder) if f.level == "error"]
        if errors:
            raise PluginError("\n".join(errors))
        plugin = RegisteredPlugin(
            id=read_manifest(folder).id, folder=folder, environment=environment
        )
        if any(other.id == plugin.id for other in self.plugins):
            raise PluginError(f"the plugin {plugin.id!r} is already installed")
        self.plugins.append(plugin)
        return plugin

    def set_enabled(self, plugin_id: str, enabled: bool) -> RegisteredPlugin:
        """Allow a plugin to run, or stop allowing it.

        Args:
            plugin_id (str): Its id.
            enabled (bool): Whether it may run.

        Returns:
            RegisteredPlugin: The changed plugin.

        Raises:
            PluginError: When it is not installed.
        """
        return self._change(self.find(plugin_id), {"enabled": enabled})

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

    def remove(self, plugin_id: str) -> None:
        """Forget a plugin and leave its folder alone.

        Args:
            plugin_id (str): Its id.

        Raises:
            PluginError: When it is not installed.
        """
        self.plugins.remove(self.find(plugin_id))
