"""Answer ScanTailor's requests until it closes the connection."""

import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, TextIO

from pydantic import ValidationError

from .errors import describe_failure
from .manifest import API_VERSION
from .messages import (
    REQUEST,
    DocumentRequest,
    Hello,
    PageError,
    PageRequest,
    is_unknown,
)
from .models import FROM_ANY_VERSION, PluginModel
from .plugin import Plugin, load_plugin


def serve(folder: Path) -> None:
    """Load a plugin and answer requests on standard input and output.

    Args:
        folder (Path): The plugin folder.

    Raises:
        PluginError: When the plugin cannot load.
    """
    requests, replies = _claim_standard_streams()
    plugin = load_plugin(folder)
    _send(replies, Hello(api=API_VERSION, manifest=plugin.manifest))
    for line in requests:
        try:
            request = REQUEST.validate_json(line, context=FROM_ANY_VERSION)
        except ValidationError as error:
            if not is_unknown(error):
                raise
            _send(replies, _refuse(json.loads(line)))
        else:
            _send(replies, _answer(plugin, request, folder.resolve()))


def _claim_standard_streams() -> tuple[TextIO, TextIO]:
    """Keep the connection private to this module.

    A library that prints, even from C, would corrupt the replies, and a program
    the plugin starts would inherit standard input and could consume requests. Both
    therefore get a harmless stream in place of the real one.
    """
    requests = os.fdopen(os.dup(0), encoding="utf-8", newline="\n")
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    empty = os.open(os.devnull, os.O_RDONLY)
    os.dup2(empty, 0)
    os.close(empty)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return requests, replies


def _refuse(request: dict[str, Any]) -> PageError:
    message = (
        f"the plugin's scantailor-plugin package does not know {request['type']!r} "
        "requests. Update it in the plugin's environment"
    )
    return PageError(request=request["request"], message=message)


def _answer(
    plugin: Plugin, request: PageRequest | DocumentRequest, folder: Path
) -> PluginModel:
    try:
        return plugin.answer(request)
    except Exception as error:
        traceback.print_exc()
        message = describe_failure(error, folder)
        return PageError(request=request.request, message=message)


def _send(replies: TextIO, message: PluginModel) -> None:
    replies.write(message.model_dump_json() + "\n")
    replies.flush()
