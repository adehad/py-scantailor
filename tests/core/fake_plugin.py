"""Plugin folders for tests, which read no image and do what they are told."""

import json
import runpy
import shutil
from pathlib import Path

import numpy as np
from scantailor_plugin.plugin import WordsPlugin

from scantailor.core.image_io import write_image
from scantailor.core.models import Dpi
from scantailor.core.plugins.environments import ApplicationEnvironment
from scantailor.core.plugins.registry import PluginRegistry, RegisteredPlugin

PLUGINS = Path(__file__).resolve().parents[1] / "plugins"


def write_fake_plugin(
    folder: Path, name: str = "fake_words", *, plugin_id: str | None = None
) -> Path:
    """Copy a test plugin.

    Args:
        folder (pathlib.Path): A folder to create.
        name (str): The plugin's folder in ``tests/plugins``.
        plugin_id (str | None): An id to give a copy of ``fake_words``.

    Returns:
        pathlib.Path: The folder.
    """
    shutil.copytree(PLUGINS / name, folder)
    if plugin_id is not None:
        switch_plugin(folder, id=plugin_id)
    return folder


def switch_plugin(folder: Path, **switches: object) -> None:
    """Change what a copy of ``fake_words`` is, or keep it from loading.

    Args:
        folder (pathlib.Path): The plugin's folder.
        **switches (object): What ``switches.json`` holds.
    """
    (folder / "switches.json").write_text(json.dumps(switches), encoding="utf-8")


def enabled_plugin(folder: Path) -> RegisteredPlugin:
    """Describe a plugin as if the user had enabled it.

    Args:
        folder (pathlib.Path): The plugin's folder.

    Returns:
        RegisteredPlugin: The plugin, which is not stored.
    """
    plugin = runpy.run_path(str(folder / "plugin.py"))["plugin"]
    assert isinstance(plugin, WordsPlugin)
    return RegisteredPlugin(
        folder=folder.resolve(),
        environment=ApplicationEnvironment(),
        enabled=True,
        manifest=plugin.manifest,
    )


def install_plugin(folder: Path) -> RegisteredPlugin:
    """Store a plugin as if the user had added and enabled it.

    Args:
        folder (pathlib.Path): The plugin's folder.

    Returns:
        RegisteredPlugin: The plugin.
    """
    plugin = enabled_plugin(folder)
    with PluginRegistry.changing() as registry:
        registry.plugins.append(plugin)
    return plugin


def write_output_page(path: Path) -> Path:
    """Write a blank output image.

    Args:
        path (pathlib.Path): The TIFF file, in a folder that exists.

    Returns:
        pathlib.Path: The file.
    """
    write_image(path, np.zeros((100, 300), dtype=bool), Dpi.uniform(300))
    return path
