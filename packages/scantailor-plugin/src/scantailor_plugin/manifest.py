"""The file that tells ScanTailor about a plugin without running it."""

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, field_validator

from .errors import PluginError
from .models import FROM_ANY_VERSION, PluginModel
from .settings import Setting

Kind = Literal["words"]
# Raise this when a key goes away or changes its meaning. Older versions skip a new
# key, and name a new kind or setting type as something they do not know.
API_VERSION = 1
MANIFEST_NAME = "scantailor-plugin.json"
PLUGIN_ID = r"^[a-z0-9]+(-[a-z0-9]+)*$"
_WINDOWS_DEVICE = re.compile(r"con|prn|aux|nul|(com|lpt)[0-9]")


class Manifest(PluginModel):
    """What ScanTailor knows about a plugin.

    Attributes:
        api: Version of the plugin API it was built for.
        kind: What the plugin takes and returns, which decides where it can run.
        id: Name used in projects and on the command line.
        name: Name shown to the user.
        version: The plugin's own version. Changing it discards saved results.
        settings: The plugin's settings.
    """

    api: int = Field(ge=1, strict=True)
    kind: Kind
    id: str = Field(pattern=PLUGIN_ID)
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    settings: list[Setting] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _can_name_a_folder(cls, value: str) -> str:
        if _WINDOWS_DEVICE.fullmatch(value):
            raise ValueError(f"Windows reserves the name {value!r}")
        return value


def read_manifest(folder: Path) -> Manifest:
    """Read a plugin folder's manifest.

    Args:
        folder (Path): The plugin folder.

    Returns:
        The manifest.

    Raises:
        PluginError: When the file is missing or invalid, or was built for an API
            version this package does not support.
    """
    path = folder / MANIFEST_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PluginError(
            f"{path} is missing. Create it with: "
            f'python -m scantailor_plugin build "{folder}"'
        ) from None
    except (OSError, ValueError) as error:
        raise PluginError(f"cannot read {path}: {error}") from error
    api = data.get("api") if isinstance(data, dict) else None
    if isinstance(api, int):
        check_api(api, str(path))
    try:
        return Manifest.model_validate(data, context=FROM_ANY_VERSION)
    except ValidationError as error:
        raise PluginError(f"{path} is not valid: {_explain(error)}") from error


def check_api(api: int, source: str) -> None:
    """Refuse what a newer version of the plugin API made.

    Args:
        api (int): The version it was made for.
        source (str): What it is, for the message.

    Raises:
        PluginError: When this version is too old for it.
    """
    if api > API_VERSION:
        raise PluginError(
            f"{source} uses plugin API {api}, which needs a newer ScanTailor or a "
            f"newer scantailor-plugin package. This one supports up to {API_VERSION}"
        )


def write_manifest(manifest: Manifest, folder: Path) -> Path:
    """Write a manifest into a plugin folder.

    Args:
        manifest (Manifest): The manifest.
        folder (Path): The plugin folder.

    Returns:
        The written file.
    """
    path = folder / MANIFEST_NAME
    text = json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


def check_is_current(manifest: Manifest, folder: Path) -> None:
    """Compare a plugin with the manifest saved in its folder.

    Args:
        manifest (Manifest): The plugin as its code describes it.
        folder (Path): The plugin folder.

    Raises:
        PluginError: When the saved manifest is missing, invalid or out of date.
    """
    saved = read_manifest(folder)
    # Building with another version of this package does not make it out of date.
    if saved.model_copy(update={"api": manifest.api}) != manifest:
        raise PluginError(
            "the manifest does not match plugin.py. Write it again with: "
            "python -m scantailor_plugin build"
        )


def _explain(error: ValidationError) -> str:
    for problem in error.errors():
        if problem["loc"] == ("kind",) and isinstance(problem["input"], str):
            return f"this version cannot run {problem['input']!r} plugins"
        if problem["type"] == "union_tag_invalid":
            tag = problem.get("ctx", {}).get("tag")
            return f"this version has no control for {tag!r} settings"
    return str(error)
