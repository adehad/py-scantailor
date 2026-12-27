"""Messages between ScanTailor and a plugin, one JSON object per line.

ScanTailor and the plugin each have a copy of this package, and either may be the newer.
So a reader skips a key or a message it does not know, and answers an unknown request
with an error. A new key therefore needs a default, and every request one answer.
"""

import json
from typing import Annotated, Any, Literal, Union

from pydantic import Field, TypeAdapter, ValidationError

from .errors import PluginError, explain
from .manifest import Manifest, check_api
from .models import FROM_ANY_VERSION, Line, Page, PluginModel


class Hello(PluginModel):
    """The plugin has loaded and is ready for pages.

    Attributes:
        api: Version of the messages it sends.
        manifest: The plugin as its code describes it.
    """

    type: Literal["hello"] = "hello"
    api: int = Field(ge=1)
    manifest: Manifest


def read_hello(text: str) -> Manifest:
    """Read the first message of a plugin.

    Args:
        text (str): The message.

    Returns:
        The plugin's manifest.

    Raises:
        PluginError: When it is not a valid greeting, or needs a newer ScanTailor.
    """
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    # A newer API may describe its plugins in a way this version cannot read.
    if isinstance(data, dict) and isinstance(data.get("api"), int):
        check_api(data["api"])
    try:
        return Hello.model_validate(data, context=FROM_ANY_VERSION).manifest
    except ValidationError as error:
        raise PluginError(
            f"the plugin does not describe itself correctly: {explain(error)}"
        ) from error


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
    Union[WordsReply, PageError],  # noqa: UP007
    Field(discriminator="type"),
]
PLUGIN_MESSAGE: TypeAdapter[WordsReply | PageError] = TypeAdapter(PluginMessage)
REQUEST: TypeAdapter[PageRequest] = TypeAdapter(PageRequest)


def is_unknown(error: ValidationError) -> bool:
    """Whether a message was refused only because this version has no such type.

    Args:
        error (ValidationError): The refusal.
    """
    (first, *_) = error.errors(include_url=False)
    return (first["type"], first["loc"]) in (
        ("union_tag_invalid", ()),
        ("literal_error", ("type",)),
    )
