import json

import pytest

from scantailor_plugin import PluginError
from scantailor_plugin.manifest import MANIFEST_NAME, read_manifest


def test_build_writes_a_manifest_that_describes_the_plugin(plugin_folder, run_command):
    done = run_command("build", plugin_folder)

    assert done.returncode == 0, done.stderr
    manifest = read_manifest(plugin_folder)
    assert (manifest.id, manifest.name, manifest.version) == ("fake-ocr", "Fake", "1.2")
    assert [field.name for field in manifest.settings] == ["word"]


def test_build_names_the_problem_and_writes_nothing_without_a_plugin(
    tmp_path, run_command
):
    (tmp_path / "plugin.py").write_text("", encoding="utf-8")

    done = run_command("build", tmp_path)

    assert done.returncode == 1
    assert "must create one plugin" in done.stderr
    assert not (tmp_path / MANIFEST_NAME).exists()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "is missing"),
        ("{", "cannot read"),
        ("[]", "is not valid"),
        (json.dumps({"api": 99, "future": True}), "uses plugin API 99"),
        (json.dumps({"api": 1, "kind": "image"}), "cannot run 'image' plugins"),
        (json.dumps({"api": 1, "settings": [{"type": "date"}]}), "'date' settings"),
        (json.dumps({"api": "99", "id": "a", "name": "n", "version": "1"}), "api"),
        (json.dumps({"api": 1, "id": "../up", "name": "n", "version": "1"}), "id"),
        (json.dumps({"api": 1, "id": "nul", "name": "n", "version": "1"}), "reserves"),
    ],
    ids=[
        "missing",
        "broken",
        "not an object",
        "newer api",
        "newer kind",
        "newer setting",
        "api as text",
        "unsafe id",
        "id of a Windows device",
    ],
)
def test_an_unusable_manifest_says_why(tmp_path, content, message):
    if content is not None:
        (tmp_path / MANIFEST_NAME).write_text(content, encoding="utf-8")

    with pytest.raises(PluginError, match=message):
        read_manifest(tmp_path)
