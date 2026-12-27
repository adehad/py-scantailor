"""The object a plugin author creates, and how it is loaded."""

import importlib
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import TypeAdapter, ValidationError

from .errors import PluginError, explain
from .manifest import WORDS, Manifest
from .messages import PageRequest, WordsReply
from .models import Line, Page, PluginModel
from .settings import PluginSettings, describe_settings

SettingsT = TypeVar("SettingsT", bound=PluginSettings)
FunctionT = TypeVar("FunctionT", bound=Callable[..., object])
_LINES = TypeAdapter(list[Line])


class Plugin(ABC, Generic[SettingsT, FunctionT]):
    """What every kind of plugin shares. Create one of the kinds below, not this.

    A kind is defined by what its function takes and returns. The same kind can serve
    many purposes.
    """

    kind: ClassVar[str]

    def __init__(
        self, *, id: str, name: str, version: str, settings: type[SettingsT]
    ) -> None:
        """Describe the plugin.

        Args:
            id (str): Lower-case name with hyphens. Projects refer to the plugin by it.
            name (str): Name shown to the user.
            version (str): The plugin's version.
            settings (type[PluginSettings]): Class of the plugin's settings.

        Raises:
            PluginError: When the description or a setting is not valid.
        """
        self._settings = settings
        self._function: FunctionT | None = None
        try:
            self.manifest = Manifest(
                kind=self.kind,
                id=id,
                name=name,
                version=version,
                settings=describe_settings(settings),
            )
        except ValidationError as error:
            raise PluginError(
                f"the plugin's description is not valid: {explain(error)}"
            ) from error

    def on_page(self, function: FunctionT) -> FunctionT:
        """Decorate the function that ScanTailor calls for each page."""
        self._function = function
        return function

    @abstractmethod
    def answer(self, request: PageRequest) -> PluginModel:
        """Call the decorated function for one page.

        Args:
            request (PageRequest): The page and the setting values as JSON data.

        Returns:
            The reply to send, checked.

        Raises:
            PluginError: When no function is decorated, or the settings or what the
                function returned are not valid.
        """

    def _ready(self, settings: Mapping[str, Any]) -> tuple[FunctionT, SettingsT]:
        if self._function is None:
            raise PluginError("no function is marked with @plugin.on_page")
        try:
            return self._function, self._settings.model_validate(settings)
        except ValidationError as error:
            raise PluginError(
                f"the settings are not valid: {explain(error)}"
            ) from error


class WordsPlugin(Plugin[SettingsT, Callable[[Page, SettingsT], list[Line]]]):
    """A plugin that finds words on a page, such as OCR.

    Its function takes a `Page` and the settings, and returns a list of `Line`.
    """

    kind = WORDS

    def answer(self, request: PageRequest) -> WordsReply:
        """Find the words on one page."""
        function, settings = self._ready(request.settings)
        found = function(request.page, settings)
        try:
            lines = _LINES.validate_python(found)
        except ValidationError as error:
            raise PluginError(
                f"the plugin returned invalid lines: {explain(error)}"
            ) from error
        return WordsReply(request=request.request, lines=lines)


def load_plugin(folder: Path) -> Plugin[Any, Any]:
    """Import a folder's `plugin.py` and return the plugin it creates.

    The folder joins the import path, so the plugin can import its own modules.

    Args:
        folder (Path): The plugin folder.

    Returns:
        The plugin.

    Raises:
        PluginError: When there is no `plugin.py` or it does not create exactly one
            plugin.
    """
    folder = folder.resolve()
    if not (folder / "plugin.py").is_file():
        raise PluginError(f"{folder} has no plugin.py")
    sys.path.insert(0, str(folder))
    module = importlib.import_module("plugin")
    found = {id(v): v for v in vars(module).values() if isinstance(v, Plugin)}
    if len(found) != 1:
        raise PluginError(f"plugin.py must create one plugin, but has {len(found)}")
    return next(iter(found.values()))
