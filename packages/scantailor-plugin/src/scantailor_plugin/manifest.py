"""What a plugin tells ScanTailor about itself each time it starts."""

import re

from pydantic import Field, field_validator

from .errors import PluginError
from .models import PluginModel
from .settings import Setting

# Raise this when a key or message goes away or changes its meaning.
API_VERSION = 1
# The kind of a plugin that finds the words on a page.
WORDS = "words"
PLUGIN_ID = r"^[a-z0-9]+(-[a-z0-9]+)*$"
_WINDOWS_DEVICE = re.compile(r"con|prn|aux|nul|(com|lpt)[0-9]")


class Manifest(PluginModel):
    """What ScanTailor knows about a plugin.

    Attributes:
        kind: What the plugin takes and returns, such as "words". An older ScanTailor
            may not know it.
        id: Name used in projects and on the command line.
        name: Name shown to the user.
        version: The plugin's own version. Changing it discards saved results.
        writes_document: Whether it also writes files for the whole book.
        settings: The plugin's settings.
    """

    kind: str = Field(min_length=1)
    id: str = Field(pattern=PLUGIN_ID)
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    writes_document: bool = False
    settings: list[Setting] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _can_name_a_folder(cls, value: str) -> str:
        if _WINDOWS_DEVICE.fullmatch(value):
            raise ValueError(f"Windows reserves the name {value!r}")
        return value


def check_api(api: int) -> None:
    """Refuse a plugin that uses a newer version of the plugin API.

    Args:
        api (int): The version it uses.

    Raises:
        PluginError: When this version is too old for it.
    """
    if api > API_VERSION:
        raise PluginError(
            f"the plugin uses plugin API {api}, which needs a newer ScanTailor. "
            f"This one supports up to {API_VERSION}"
        )
