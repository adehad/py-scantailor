"""Write the files of a new plugin."""

import re
from importlib.resources import files
from pathlib import Path

from .errors import PluginError

TEMPLATE = files(__package__) / "template"
_FILES = {
    "plugin.py": "plugin.py",
    "pyproject.toml": "pyproject.toml",
    # Under its final name pytest would collect it from this package too.
    "example_tests.py": "tests/test_plugin.py",
}
_TEMPLATE_ID, _TEMPLATE_NAME = "example-ocr", "Example OCR"


def create_plugin(folder: Path) -> list[Path]:
    """Write a plugin that works, named after its folder.

    Args:
        folder (Path): A folder that is empty or does not exist.

    Returns:
        The files.

    Raises:
        PluginError: When there is something in the folder, or it cannot be written.
    """
    folder = folder.resolve()
    plugin_id = "-".join(re.findall("[a-z0-9]+", folder.name.lower())) or _TEMPLATE_ID
    name = plugin_id.replace("-", " ").capitalize()
    written = []
    try:
        if folder.exists() and any(folder.iterdir()):
            raise PluginError(f"{folder} is not empty")
        for source, relative in _FILES.items():
            text = TEMPLATE.joinpath(source).read_text(encoding="utf-8")
            text = text.replace(_TEMPLATE_ID, plugin_id).replace(_TEMPLATE_NAME, name)
            file = folder / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf-8")
            written.append(file)
    except OSError as error:
        raise PluginError(f"cannot write the plugin: {error}") from error
    return written
