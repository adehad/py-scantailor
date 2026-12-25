"""Messages between ScanTailor and a plugin, one JSON object per line."""

from typing import Annotated, Any, Literal, Union

from pydantic import Field, TypeAdapter

from .models import Line, Page, PluginModel


class Hello(PluginModel):
    """The plugin has loaded and is ready for pages.

    Attributes:
        api: Version of the messages it sends.
    """

    type: Literal["hello"] = "hello"
    api: int


class PageRequest(PluginModel):
    """ScanTailor asks for a page."""

    type: Literal["page"] = "page"
    request: int
    page: Page
    settings: dict[str, Any]


class WordsReply(PluginModel):
    """The words the plugin found."""

    type: Literal["words"] = "words"
    request: int
    lines: list[Line]


class PageError(PluginModel):
    """The plugin failed on this page and is ready for the next."""

    type: Literal["error"] = "error"
    request: int
    message: str


PluginMessage = Annotated[
    Union[Hello, WordsReply, PageError],  # noqa: UP007
    Field(discriminator="type"),
]
PLUGIN_MESSAGE: TypeAdapter[Hello | WordsReply | PageError] = TypeAdapter(PluginMessage)
