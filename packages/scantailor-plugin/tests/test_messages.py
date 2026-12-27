import json

import pytest

from scantailor_plugin import PluginError
from scantailor_plugin.messages import read_hello

MANIFEST = {"kind": "words", "id": "a", "name": "n", "version": "1"}


def hello(**changes):
    """Return the greeting of a plugin whose manifest has these changes."""
    return json.dumps({"type": "hello", "api": 1, "manifest": MANIFEST | changes})


def test_a_kind_this_version_does_not_know_is_still_described():
    assert read_hello(hello(kind="image")).kind == "image"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("printed by accident", "does not describe itself"),
        ("[]", "does not describe itself"),
        (json.dumps({"api": 99, "manifest": "new shape"}), "uses plugin API 99"),
        (hello(settings=[{"type": "date"}]), "no control for 'date' settings"),
        (hello(id="../up"), "id"),
        (hello(id="nul"), "reserves"),
        (hello(name=""), "name"),
    ],
    ids=[
        "not JSON",
        "not an object",
        "newer API",
        "newer setting",
        "unsafe id",
        "id of a Windows device",
        "no name",
    ],
)
def test_a_greeting_that_cannot_be_used_says_why(text, message):
    with pytest.raises(PluginError, match=message):
        read_hello(text)
