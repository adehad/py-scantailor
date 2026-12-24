"""Answer ScanTailor's requests until it closes the connection."""

import os
import sys
import traceback
from pathlib import Path
from typing import TextIO

from .manifest import API_VERSION, check_is_current
from .messages import Hello, PageError, PageRequest
from .models import FROM_ANY_VERSION, PluginModel
from .plugin import Plugin, load_plugin


def serve(folder: Path) -> None:
    """Load a plugin and answer page requests on standard input and output.

    Args:
        folder (Path): The plugin folder.

    Raises:
        PluginError: When the plugin cannot load or its manifest is out of date.
    """
    requests, replies = _claim_standard_streams()
    plugin = load_plugin(folder)
    check_is_current(plugin.manifest, folder)
    _send(replies, Hello(api=API_VERSION))
    for line in requests:
        request = PageRequest.model_validate_json(line, context=FROM_ANY_VERSION)
        _send(replies, _answer(plugin, request))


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


def _answer(plugin: Plugin, request: PageRequest) -> PluginModel:
    try:
        return plugin.answer(request)
    except Exception as error:
        traceback.print_exc()
        message = f"{type(error).__name__}: {error}"
        return PageError(request=request.request, message=message)


def _send(replies: TextIO, message: PluginModel) -> None:
    replies.write(message.model_dump_json() + "\n")
    replies.flush()
