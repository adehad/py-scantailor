import os
import sys
from collections.abc import Callable
from pathlib import Path
from threading import Thread, Timer

import pytest
from loguru import logger
from scantailor_plugin import Box, Line, PluginError, Word
from scantailor_plugin.image_file import read_page
from scantailor_plugin.settings import TextSetting

from scantailor.core.debug_images import DebugImages
from scantailor.core.plugins import cache
from scantailor.core.plugins.pages import page_of
from scantailor.core.plugins.registry import PluginRegistry
from scantailor.core.plugins.runner import StepProgress, StepResult, StepRunner
from scantailor.core.project import FileStamp
from tests.core.fake_plugin import (
    enabled_plugin,
    install_plugin,
    switch_plugin,
    write_fake_plugin,
    write_output_page,
)


@pytest.fixture(autouse=True)
def helper_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the plugin's process find the packages this one does."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, sys.path)))


@pytest.fixture
def pages(tmp_path: Path) -> list[Path]:
    """Return three blank output pages."""
    return [write_output_page(tmp_path / f"page{n}.tif") for n in (1, 2, 3)]


@pytest.fixture
def runner(tmp_path: Path) -> Callable[..., StepRunner]:
    """Return a function that prepares a run with the given settings."""
    plugin = enabled_plugin(write_fake_plugin(tmp_path / "plugin"))
    return lambda **settings: StepRunner(plugin, {}, tmp_path, settings)


def words(result: StepResult) -> dict[str, str]:
    """Look up the first word of each page.

    Args:
        result (StepResult): What a run found.

    Returns:
        dict[str, str]: The words by file name.
    """
    return {file.name: lines[0].words[0].text for file, lines in result.lines.items()}


def starts(runner: StepRunner, images: list[Path]) -> tuple[StepResult, int]:
    """Read pages and count how often that started the plugin.

    Args:
        runner (StepRunner): The run.
        images (list[pathlib.Path]): The pages.

    Returns:
        tuple[StepResult, int]: The result and the number of starts.
    """
    seen: list[StepProgress] = []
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


@pytest.mark.parametrize("chosen", ["models", "models/eng.bin"])
@pytest.mark.parametrize("absolute", [True, False])
def test_a_replaced_file_behind_a_path_setting_reads_every_page_again(
    runner, pages, tmp_path, chosen, absolute
):
    model = tmp_path / "plugin" / "models" / "eng.bin"
    model.parent.mkdir()
    model.write_text("old")
    program = str(tmp_path / "plugin" / chosen) if absolute else chosen
    runner(program=program).run(pages)
    assert starts(runner(program=program), pages)[1] == 0

    model.write_text("newer")

    assert starts(runner(program=program), pages)[1] == 1


def test_a_model_the_plugin_downloads_on_its_first_page_keeps_the_saved_results(
    runner, pages, tmp_path
):
    (tmp_path / "plugin" / "models").mkdir()
    runner(program="models").run(pages)
    assert (tmp_path / "plugin" / "models" / "eng.bin").is_file()

    assert starts(runner(program="models"), pages)[1] == 0


@pytest.mark.parametrize("name", ["plugin.py", "engine.py", "pyproject.toml"])
def test_changed_code_reads_every_page_again(runner, pages, tmp_path, name):
    runner().run(pages)
    with (tmp_path / "plugin" / name).open("a") as file:
        file.write("# changed\n")

    assert starts(runner(), pages)[1] == 1


def test_pages_with_a_result_are_picked_without_reading_words_or_images(
    runner, pages, monkeypatch
):
    runner().run(pages)
    os.utime(pages[1], ns=(1, 1))
    same, other = runner()._cache, runner(word="other")._cache
    stamped = []
    stamp = FileStamp.of

    def count(path: Path) -> FileStamp | None:
        stamped.append(path.name)
        return stamp(path)

    monkeypatch.setattr(FileStamp, "of", count)
    monkeypatch.setattr(cache, "_SavedPage", None)
    monkeypatch.setattr(cache, "page_of", None)

    assert same.select_done(pages) == {pages[0], pages[2]}
    assert stamped.count("plugin.py") == 1
    assert other.select_done(pages) == set()


def test_a_saved_page_of_any_length_is_recognised_by_its_start(pages, tmp_path):
    plugin = enabled_plugin(write_fake_plugin(tmp_path / "plugin"))
    assert plugin.manifest is not None
    results = cache.ResultCache(
        tmp_path, plugin.folder, plugin.manifest, {"program": ""}
    )
    box = Box(left=0, top=0, right=1, bottom=1)
    stamp = FileStamp.of(pages[0])
    assert stamp is not None
    # Three bytes a letter, so that the start ends inside one for some of these.
    for length in range(1, 4):
        word = Word(text="\u4e00" * length, box=box)
        results.save(pages[0], stamp, [Line(words=[word] * 500)])
        assert results.select_done(pages) == {pages[0]}


def test_a_saved_word_outside_the_page_is_read_again(runner, pages, tmp_path):
    runner().run(pages)
    saved = tmp_path / "cache/plugins/fake-words/page2.tif.json"
    text = saved.read_text("utf-8")
    assert '"left":10.0' in text
    saved.write_text(
        text.replace('"left":10.0', '"left":9000.0').replace(
            '"right":150.0', '"right":9100.0'
        ),
        "utf-8",
    )

    result, started = starts(runner(), pages)

    assert started == 1
    assert result.lines[pages[1]][0].words[0].box.left == 10


@pytest.mark.parametrize("saved", ["", ',"color":"info"'], ids=["older", "newer"])
def test_a_result_saved_by_a_version_with_other_colours_still_applies(
    runner, pages, tmp_path, saved
):
    runner().run(pages)
    for file in (tmp_path / "cache/plugins/fake-words").iterdir():
        text = file.read_text("utf-8")
        assert ',"color":null' in text
        file.write_text(text.replace(',"color":null', saved), "utf-8")

    assert starts(runner(), pages)[1] == 0


def test_a_damaged_saved_result_is_read_again(runner, pages, tmp_path):
    runner().run(pages)
    (tmp_path / "cache/plugins/fake-words/page2.tif.json").write_text("{", "utf-8")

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

    saved = (tmp_path / "cache/plugins/fake-words/page1.tif.json").read_text("utf-8")
    assert "private" not in saved


def test_an_updated_plugin_is_stored_and_reads_every_page_again(
    pages, tmp_path, isolated_application_settings
):
    folder = write_fake_plugin(tmp_path / "plugin")
    known = install_plugin(folder)
    StepRunner(known, {}, tmp_path).run(pages)
    switch_plugin(folder, version="1.1", word="bye")
    (folder / "changed.py").touch()

    result, started = starts(StepRunner(known, {}, tmp_path), pages)

    assert started == 1
    assert set(words(result).values()) == {"bye"}
    stored = PluginRegistry.load().find("fake-words").manifest
    assert stored is not None and stored.version == "1.1"


def test_settings_an_updated_plugin_no_longer_accepts_use_the_default(
    pages, tmp_path, isolated_application_settings, log_messages
):
    known = install_plugin(write_fake_plugin(tmp_path / "plugin"))
    removed = TextSetting(name="language", title="Language", default="eng")
    older = known.manifest.model_copy(update={"settings": [removed], "version": "0.9"})
    known = known.model_copy(update={"manifest": older})
    chosen = {"language": "ara", "on_second_page": "sing"}

    result = StepRunner(known, chosen, tmp_path).run(pages)

    assert set(words(result).values()) == {"hello"}
    ignored = [text for text in log_messages if "using the default" in text]
    assert "language" in ignored[-2]
    assert "on_second_page" in ignored[-1]


def test_a_folder_that_now_holds_another_plugin_does_not_run_under_the_old_id(
    runner, pages, tmp_path
):
    switch_plugin(tmp_path / "plugin", id="other")

    result = runner().run(pages)

    assert "now holds the plugin 'other', not 'fake-words'" in result.problem
    assert result.lines == {}


def test_only_a_changed_page_is_read_again(runner, pages, log_messages):
    runner().run(pages)
    log_messages.clear()
    os.utime(pages[1], ns=(1, 1))

    result = runner().run(pages)

    assert len(result.lines) == 3
    assert log_messages == ["fake-words: reading page2.tif"]


def test_a_failed_page_is_listed_and_the_others_are_read(runner, pages):
    result, started = starts(runner(on_second_page="fail"), pages)

    assert set(words(result)) == {"page1.tif", "page3.tif"}
    assert "no engine" in result.failed[pages[1]]
    assert started == 1


def test_the_author_command_describes_a_page_as_the_application_does(pages):
    assert read_page(pages[0], 3) == page_of(pages[0], 3)


def test_a_slow_page_is_named_in_the_log_and_a_finished_one_is_not(
    pages, tmp_path, log_messages
):
    class Clock(Timer):
        """Its time is up at once for the second page and never for the others."""

        def start(self):
            clocks.append(self)
            if len(clocks) == 2:
                self.function()

    clocks = []
    plugin = enabled_plugin(write_fake_plugin(tmp_path / "plugin"))

    result = StepRunner(plugin, {}, tmp_path, timer=Clock).run(pages)

    assert len(result.lines) == 3
    slow = [text for text in log_messages if "still working on" in text]
    assert slow == ["fake-words is still working on page2.tif after 60 seconds"]
    assert all(clock.finished.is_set() for clock in clocks)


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


def test_a_plugin_that_cannot_start_ends_the_run_and_says_why(runner, pages, tmp_path):
    switch_plugin(tmp_path / "plugin", error="no engine")

    result, started = starts(runner(), pages)

    assert "no engine" in result.problem
    assert (result.lines, result.failed, started) == ({}, {}, 1)


def test_debug_images_are_kept_of_a_failed_page_and_of_one_with_a_saved_result(
    runner, pages
):
    runner().run(pages)

    with DebugImages() as debug:
        result = runner(on_second_page="fail").run(pages[:2], debug=debug)
        assert [each.label for each in debug.images] == ["page page1", "page page2"]
        assert all(each.path.is_file() for each in debug.images)
    assert list(result.failed) == [pages[1]]

    with DebugImages() as debug:
        runner().run(pages[2:], debug=debug)
        assert [each.label for each in debug.images] == ["page page3"]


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


def test_a_kind_this_version_does_not_know_is_refused(tmp_path):
    plugin = enabled_plugin(write_fake_plugin(tmp_path / "stains", "image_kind"))

    with pytest.raises(PluginError, match="whose kind is 'image'"):
        StepRunner(plugin, {}, tmp_path)


def test_a_wrong_setting_is_refused_before_anything_runs(runner):
    with pytest.raises(PluginError, match="must be one of"):
        runner(on_second_page="sing")
