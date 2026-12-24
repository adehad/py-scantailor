import os
import sys
from pathlib import Path
from threading import Thread

import pytest

import scantailor_plugin
from scantailor_plugin import Page, PluginError
from scantailor_plugin.client import PluginExitedError, PluginProcess
from scantailor_plugin.manifest import API_VERSION

PAGE = Page(image="p.tif", width=40, height=20, dpi_x=300, dpi_y=300)
EXTRA = """

@plugin.on_page
def find_words(page: Page, settings: Settings) -> list[Line]:
    import os
    import threading
    import time

    started_by = os.getpid()
    print("asked for", settings.word)
    if settings.word == "exit":
        os._exit(3)
    if settings.word == "crash":
        raise RuntimeError("no engine")
    if settings.word == "orphan" and os.fork():
        os._exit(3)
    if settings.word == "orphan":
        while os.getppid() == started_by:
            time.sleep(0.01)
        print("orphan ready")
        threading.Event().wait()
    if settings.word == "hang":
        code = "import time; print('child ready', flush=True); time.sleep(600)"
        subprocess.run([sys.executable, "-c", code])
        threading.Event().wait()
    box = Box(left=0, top=0, right=page.width, bottom=page.height)
    return [Line(words=[Word(text=settings.word, box=box)])]
"""

NEWER = """
import json

print(json.dumps({{"type": "hello", "api": {api}, "new": 1}}), flush=True)
input()
box = {{"left": 1, "top": 1, "right": 9, "bottom": 9, "angle": 3}}
line = {{"words": [{{"text": "new", "box": box, "font": "serif"}}], "column": 2}}
print(json.dumps({{"type": "words", "request": 1, "lines": [line], "language": "eng"}}))
"""


@pytest.fixture
def start(plugin_folder, run_command):
    """Return a function that starts a plugin which can exit and hang."""
    with (plugin_folder / "plugin.py").open("a", encoding="utf-8") as file:
        file.write(EXTRA)
    assert run_command("build", plugin_folder).returncode == 0
    source = str(Path(scantailor_plugin.__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": source, "PYTHONUNBUFFERED": "1"}

    def start_plugin(log=None):
        return PluginProcess([sys.executable], plugin_folder, env=env, log=log)

    return start_plugin


def test_a_failed_page_leaves_the_plugin_ready_for_the_next(start):
    with start() as plugin:
        with pytest.raises(PluginError, match="no engine") as failure:
            plugin.find_words(PAGE, {"word": "crash"})
        (line,) = plugin.find_words(PAGE, {"word": "كِتَاب"})

    assert not isinstance(failure.value, PluginExitedError)
    assert line.words[0].text == "كِتَاب"


def test_an_exit_during_a_page_reports_the_code_and_the_last_output(start):
    with start() as plugin, pytest.raises(PluginExitedError) as failure:
        plugin.find_words(PAGE, {"word": "exit"})

    assert "exit code 3" in str(failure.value)
    assert "asked for exit" in str(failure.value)


def test_kill_ends_a_waiting_page_and_the_programs_the_plugin_started(start):
    """The child holds the log open, so the log only ends once the child has."""

    def cancel_when_ready(text):
        if text == "child ready":
            Thread(target=plugin.kill).start()

    with start(cancel_when_ready) as plugin:
        with pytest.raises(PluginExitedError):
            plugin.find_words(PAGE, {"word": "hang"})
        assert plugin._process.stderr.closed


@pytest.mark.skipif(os.name != "posix", reason="Windows cannot fork")
def test_kill_ends_a_copy_of_the_plugin_that_outlived_it(start):
    """The copy holds the reply pipe open, so the page would wait for ever."""

    def cancel_when_ready(text):
        if text == "orphan ready":
            Thread(target=plugin.kill).start()

    with start(cancel_when_ready) as plugin, pytest.raises(PluginExitedError):
        plugin.find_words(PAGE, {"word": "orphan"})


def test_a_python_that_does_not_exist_is_named(plugin_folder):
    with pytest.raises(PluginError, match="cannot start no-such-python"):
        PluginProcess(["no-such-python"], plugin_folder)


@pytest.fixture
def newer(tmp_path):
    """Return a function that starts a plugin whose package is newer than this one."""

    def start_newer(api):
        script = tmp_path / "newer.py"
        script.write_text(NEWER.format(api=api), encoding="utf-8")
        return PluginProcess([sys.executable, str(script)], tmp_path)

    return start_newer


def test_a_reply_with_keys_from_a_newer_package_is_read(newer):
    with newer(api=API_VERSION) as plugin:
        (line,) = plugin.find_words(PAGE, {})

    assert line.words[0].text == "new"


def test_a_plugin_that_needs_a_newer_scantailor_says_so(newer):
    with pytest.raises(PluginError, match="uses plugin API 99"):
        newer(api=99).wait_until_ready()
