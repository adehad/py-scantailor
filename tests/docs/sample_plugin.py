"""The plugin folder behind the manual's screenshots of a plugin step."""

import json
from pathlib import Path

from tests.core.fake_plugin import write_fake_plugin


def write_sample_plugin(folder: Path, *pages: list[str]) -> Path:
    """Write the plugin and the text it knows.

    Args:
        folder (pathlib.Path): A folder to create.
        *pages (list[str]): The lines of each page from top to bottom.

    Returns:
        pathlib.Path: The folder.
    """
    write_fake_plugin(folder, "sample_words")
    (folder / "pages.json").write_text(json.dumps(pages), encoding="utf-8")
    return folder
