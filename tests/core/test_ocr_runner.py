import os
import sys
from collections.abc import Callable
from pathlib import Path
from threading import Thread

import pytest
from loguru import logger
from scantailor_plugin import PluginError

from scantailor.core.plugins.environments import ApplicationEnvironment
from scantailor.core.plugins.ocr_runner import OcrProgress, OcrResult, OcrRunner
from scantailor.core.plugins.registry import RegisteredPlugin
from tests.core.fake_ocr_plugin import SOURCE, write_fake_plugin, write_output_page


@pytest.fixture(autouse=True)
def helper_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the plugin's process find the packages this one does."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, sys.path)))


@pytest.fixture
def pages(tmp_path: Path) -> list[Path]:
    """Return three blank output pages."""
    return [write_output_page(tmp_path / f"page{n}.tif") for n in (1, 2, 3)]


@pytest.fixture
def runner(tmp_path: Path) -> Callable[..., OcrRunner]:
    """Return a function that prepares a run with the given settings."""
    folder = write_fake_plugin(tmp_path / "plugin")
    plugin = RegisteredPlugin(
        id="fake-ocr",
        folder=folder,
        environment=ApplicationEnvironment(),
        enabled=True,
    )
    return lambda **settings: OcrRunner(plugin, settings, tmp_path)


def words(result: OcrResult) -> dict[str, str]:
    """Look up the first word of each page.

    Args:
        result (OcrResult): What a run found.

    Returns:
        dict[str, str]: The words by file name.
    """
    return {file.name: lines[0].words[0].text for file, lines in result.lines.items()}


def starts(runner: OcrRunner, images: list[Path]) -> tuple[OcrResult, int]:
    """Read pages and count how often that started the plugin.

    Args:
        runner (OcrRunner): The run.
        images (list[pathlib.Path]): The pages.

    Returns:
        tuple[OcrResult, int]: The result and the number of starts.
    """
    seen: list[OcrProgress] = []
    result = runner.run(images, seen.append)
    return result, sum(progress.starting for progress in seen)


def test_every_page_is_read_by_one_process_and_progress_reaches_the_end(runner, pages):
    seen = []

    result = runner().run(pages, seen.append)

    assert list(words(result).values()) == ["hello"] * 3
    assert [(p.done, p.starting) for p in seen] == [
        (0, True),
        (1, False),
        (2, False),
        (3, False),
    ]


def test_unchanged_pages_and_settings_do_not_start_the_plugin_again(runner, pages):
    runner().run(pages)

    again, started = starts(runner(), pages)

    assert started == 0
    assert len(again.lines) == 3


def test_a_changed_setting_reads_every_page_again(runner, pages):
    runner().run(pages)

    result, started = starts(runner(word="other"), pages)

    assert started == 1
    assert set(words(result).values()) == {"other"}


def test_a_damaged_saved_result_is_read_again(runner, pages, tmp_path):
    runner().run(pages)
    (tmp_path / "cache/ocr/fake-ocr/page2.tif.json").write_text("{", "utf-8")

    result, started = starts(runner(), pages)

    assert started == 1
    assert len(result.lines) == 3


def test_words_that_cannot_be_saved_are_still_returned(runner, pages, tmp_path):
    (tmp_path / "cache").write_text("a file where the folder should be")

    result = runner().run(pages)

    assert len(result.lines) == 3
    assert result.failed == {}


def test_the_saved_result_does_not_reveal_a_path(runner, pages, tmp_path):
    runner(program="C:/private/engine.exe").run(pages[:1])

    saved = (tmp_path / "cache/ocr/fake-ocr/page1.tif.json").read_text("utf-8")
    assert "private" not in saved


def test_a_new_plugin_version_reads_every_page_again(runner, pages, tmp_path):
    runner().run(pages)
    for name in ("plugin.py", "scantailor-plugin.json"):
        file = tmp_path / "plugin" / name
        text = file.read_text()
        text = text.replace('version="1"', 'version="1.1"')
        file.write_text(text.replace('"version": "1"', '"version": "1.1"'))

    assert starts(runner(), pages)[1] == 1


def test_only_a_changed_page_is_read_again(runner, pages, log_messages):
    runner().run(pages)
    log_messages.clear()
    os.utime(pages[1], ns=(1, 1))

    result = runner().run(pages)

    assert len(result.lines) == 3
    assert log_messages == ["fake-ocr: reading page2.tif"]


def test_a_failed_page_is_listed_and_the_others_are_read(runner, pages):
    result, started = starts(runner(on_second_page="fail"), pages)

    assert set(words(result)) == {"page1.tif", "page3.tif"}
    assert "no engine" in result.failed[pages[1]]
    assert started == 1


def test_a_page_whose_image_is_damaged_does_not_stop_the_others(runner, pages):
    pages[1].write_bytes(b"not an image")

    result = runner().run(pages)

    assert list(result.failed) == [pages[1]]


def test_the_plugin_is_started_once_more_after_it_stopped(runner, pages):
    result, started = starts(runner(on_second_page="exit"), pages)

    assert set(words(result)) == {"page1.tif", "page3.tif"}
    assert "exit code 3" in result.failed[pages[1]]
    assert started == 2


def test_a_plugin_that_keeps_stopping_is_given_up_on(runner, pages):
    result, started = starts(runner(exit_always=True), pages)

    assert started == 2
    assert result.failed[pages[2]] == "the plugin stopped too often"


def test_a_plugin_that_cannot_start_ends_the_run(runner, pages, tmp_path):
    (tmp_path / "plugin" / "plugin.py").write_text("import no_such_module\n" + SOURCE)

    with pytest.raises(PluginError, match="no_such_module"):
        runner().run(pages)


def test_cancel_ends_a_page_that_never_finishes_and_keeps_the_first(runner, pages):
    job = runner(on_second_page="hang")

    def cancel_on_second_page(message):
        if "reading page2.tif" in message:
            Thread(target=job.cancel).start()

    handler = logger.add(cancel_on_second_page)
    result = job.run(pages)
    logger.remove(handler)

    assert result.cancelled
    assert set(words(result)) == {"page1.tif"}
    assert result.failed == {}


def test_a_wrong_setting_is_refused_before_anything_runs(runner):
    with pytest.raises(PluginError, match="must be one of"):
        runner(on_second_page="sing")
