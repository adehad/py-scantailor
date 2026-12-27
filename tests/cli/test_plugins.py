"""The plugins commands, and plugins during run and export pdf."""

import json
import os
import sys

import pytest

from scantailor.cli.errors import ExitCode
from scantailor.cli.main import main
from scantailor.core.batch import output_file_names
from scantailor.core.image_io import list_image_pages
from scantailor.core.plugins.registry import PluginRegistry
from scantailor.core.project import PluginStep, Project
from scantailor.core.settings import ApplicationSettings
from tests.cli.source_text import add_source_text
from tests.cli.test_run_and_export import texts
from tests.core.fake_plugin import (
    install_plugin,
    switch_plugin,
    write_fake_plugin,
    write_output_page,
)


@pytest.fixture
def plugin_folder(tmp_path, monkeypatch):
    """A plugin folder, with an empty list of plugins and a usable helper package."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, sys.path)))
    ApplicationSettings.set_config_path(tmp_path / "config" / "settings.json")
    yield write_fake_plugin(tmp_path / "plugin")
    ApplicationSettings.reset_instance()


@pytest.fixture
def command(capsys):
    """Return a function that runs a command and returns its code and report."""

    def run(*argv):
        code = main([str(arg) for arg in argv])
        written = capsys.readouterr()
        return code, json.loads(written.out) if written.out else written.err

    return run


@pytest.fixture
def enabled(plugin_folder):
    """Store the fake plugin as enabled."""
    install_plugin(plugin_folder)


@pytest.fixture
def processed(project_path):
    """The project with an output file per page, as if a batch had run."""
    project = Project.load(project_path)
    project.output_directory.mkdir(parents=True, exist_ok=True)
    for name in output_file_names(project.get_pages(), "LTR").values():
        write_output_page(project.output_directory / name)
    return project_path


def save_steps(project_path, *steps):
    """Give the project plugin steps.

    Args:
        project_path (pathlib.Path): The project file.
        *steps (PluginStep): Its new steps.
    """
    project = Project.load(project_path)
    project.plugin_steps = list(steps)
    project.save(project_path)


def test_an_added_plugin_shows_its_command_and_its_settings_once_enabled(
    plugin_folder, command
):
    _, report = command("plugins", "add", plugin_folder, "--app-python")

    (status,) = report["plugins"]
    assert (status["id"], status["plugin"]["enabled"]) == ("plugin", False)
    assert "scantailor_plugin serve" in status["commands"][0]
    assert status["plugin"]["manifest"] is None

    _, report = command("plugins", "enable", plugin_folder)
    (status,) = report["plugins"]
    manifest = status["plugin"]["manifest"]
    assert (status["id"], status["plugin"]["enabled"]) == ("fake-words", True)
    assert "paths" not in status["plugin"]
    choice = {setting["name"]: setting for setting in manifest["settings"]}[
        "on_second_page"
    ]
    assert choice["type"] == "choice"
    assert choice["default"] == "read"
    assert choice["choices"] == ["read", "fail", "exit", "hang"]


def test_a_plugin_that_is_not_enabled_does_not_run(
    enabled, command, processed, tmp_path
):
    command("plugins", "disable", "fake-words")

    code, error = command(
        "export", "pdf", processed, tmp_path / "b.pdf", "--plugin", "fake-words"
    )

    assert code == ExitCode.PLUGIN
    assert "not enabled" in error
    assert not (tmp_path / "b.pdf").exists()


def test_a_plugin_can_be_turned_off_and_removed_but_its_folder_stays(
    enabled, plugin_folder, command
):
    _, report = command("plugins", "disable", "fake-words")
    assert not report["plugins"][0]["plugin"]["enabled"]

    _, report = command("plugins", "remove", "fake-words")
    assert report["plugins"] == []
    assert plugin_folder.is_dir()


def test_export_writes_the_words_the_plugin_finds(
    enabled, command, processed, tmp_path
):
    add_source_text(processed, tmp_path)
    pdf = tmp_path / "book.pdf"

    code, report = command(
        *("export", "pdf", processed, pdf),
        *("--plugin", "fake-words", "--set", "fake-words.word=كتاب"),
    )

    assert code == ExitCode.OK
    (step,) = report["plugins"]
    assert (step["plugin"], step["pages"]) == ("fake-words", 2)
    assert not step["empty"] and not step["failed"] and not step["files"]
    assert texts(pdf) == ["كتاب", "كتاب"]


@pytest.mark.parametrize(
    ("setting", "field", "code"),
    [
        ("word=none", "empty", ExitCode.OK),
        ("exit_always=true", "failed", ExitCode.FAILED),
    ],
)
def test_a_page_without_found_words_keeps_its_source_text_and_is_reported(
    enabled, processed, command, tmp_path, setting, field, code
):
    add_source_text(processed, tmp_path)

    done, report = command(
        *("export", "pdf", processed, tmp_path / "book.pdf"),
        *("--plugin", "fake-words", "--set", f"fake-words.{setting}"),
    )

    assert done == code
    assert list(report["plugins"][0][field]) == ["page_01.tif", "page_02.tif"]
    assert texts(tmp_path / "book.pdf") == ["source", ""]


def test_settings_on_the_command_line_go_over_a_file_and_that_over_the_project(
    enabled, command, processed, tmp_path
):
    saved = {"word": "project", "on_second_page": "fail"}
    save_steps(processed, PluginStep(plugin="fake-words", settings=saved))
    pdf, file = tmp_path / "book.pdf", tmp_path / "settings.json"
    export = ("export", "pdf", processed, pdf)

    command(*export)
    assert texts(pdf) == ["project", ""]

    file.write_text(json.dumps({"word": "file", "on_second_page": "read"}))
    export = (*export, "--settings", f"fake-words={file}")
    command(*export)
    assert texts(pdf) == ["file", "file"]

    command(*export, "--set", "fake-words.word=typed")
    assert texts(pdf) == ["typed", "typed"]


def test_plugins_on_the_command_line_replace_the_steps_and_the_last_one_wins(
    enabled, command, processed, tmp_path
):
    install_plugin(write_fake_plugin(tmp_path / "second", plugin_id="second"))
    save_steps(processed, PluginStep(plugin="gone"))

    _, report = command(
        *("export", "pdf", processed, tmp_path / "book.pdf"),
        *("--plugin", "fake-words", "--plugin", "second"),
        *("--set", "second.word=later", "--set", "second.on_second_page=fail"),
    )

    assert [step["plugin"] for step in report["plugins"]] == ["fake-words", "second"]
    assert texts(tmp_path / "book.pdf") == ["later", "hello"]


def test_a_path_in_a_project_is_ignored_and_one_on_the_command_line_is_used(
    enabled, command, processed, tmp_path
):
    chosen = {"word": "program", "program": "theirs"}
    save_steps(processed, PluginStep(plugin="fake-words", settings=chosen))
    export = ("export", "pdf", processed, tmp_path / "book.pdf")

    command(*export)
    assert texts(tmp_path / "book.pdf") == ["none", "none"]

    command(*export, "--set", "fake-words.program=mine")
    assert texts(tmp_path / "book.pdf") == ["mine", "mine"]


@pytest.mark.parametrize("named", [(), ("--plugin", "early", "--plugin", "fake-words")])
def test_a_page_outside_a_steps_limit_keeps_the_words_of_the_step_before(
    enabled, command, processed, tmp_path, named
):
    install_plugin(write_fake_plugin(tmp_path / "early", plugin_id="early"))
    pages = Project.load(processed).get_pages()
    late = PluginStep(plugin="fake-words", settings={"word": "late"})
    early = PluginStep(plugin="early", settings={"word": "early"})
    whole, limited = tmp_path / "whole.pdf", tmp_path / "limited.pdf"

    # The words saved for the second page must not be used after the limit.
    save_steps(processed, early, late)
    command("export", "pdf", processed, whole, *named)
    assert texts(whole) == ["late", "late"]
    save_steps(processed, early, late.model_copy(update={"pages": pages[:1]}))
    _, report = command("export", "pdf", processed, limited, *named)

    assert texts(limited) == ["late", "early"]
    counts = [(step["limited_to"], step["pages"]) for step in report["plugins"]]
    assert counts == [(None, 2), (1, 1)]


def test_a_project_with_a_missing_plugin_can_be_exported_without_plugins(
    plugin_folder, command, processed, tmp_path
):
    save_steps(processed, PluginStep(plugin="gone"))
    export = ("export", "pdf", processed, tmp_path / "book.pdf")

    code, error = command(*export)
    assert (code, "'gone' is not installed" in error) == (ExitCode.PLUGIN, True)
    assert command(*export, "--no-plugins")[0] == ExitCode.OK


def test_a_plugin_that_does_not_start_writes_no_pdf(
    enabled, plugin_folder, command, processed, tmp_path
):
    switch_plugin(plugin_folder, error="no engine")

    code, error = command(
        "export", "pdf", processed, tmp_path / "book.pdf", "--plugin", "fake-words"
    )

    assert (code, "no engine" in error) == (ExitCode.PLUGIN, True)
    assert not (tmp_path / "book.pdf").exists()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            ["--set", "fake-words.language=eng"],
            "run: scantailor-cli plugins enable fake-words",
        ),
        (["--set", "fake-words.on_second_page=sing"], "must be one of"),
        (["--set", "word=x"], "ID.NAME=VALUE"),
        (["--set", "other.word=x"], "Add --plugin other"),
        (["--settings", "fake-words"], "ID=FILE.json"),
        (["--settings", "fake-words=missing.json"], "cannot read missing.json"),
        (["--plugin", "fake-words"], "twice"),
    ],
    ids=[
        "unknown setting",
        "refused value",
        "no plugin",
        "not a step",
        "no file",
        "missing file",
        "same plugin twice",
    ],
)
def test_a_wrong_option_is_a_usage_error_before_anything_runs(
    enabled, command, processed, tmp_path, options, message
):
    code, error = command(
        *("export", "pdf", processed, tmp_path / "book.pdf"),
        *("--plugin", "fake-words", *options),
    )

    assert code == ExitCode.USAGE
    assert message in error
    assert not (tmp_path / "book.pdf").exists()


@pytest.mark.slow
def test_run_saves_words_for_the_export_and_leaves_the_steps_of_the_project_alone(
    enabled, command, project_path
):
    code, report = command(
        "run", project_path, "--workers", "1", "--plugin", "fake-words"
    )

    assert code == ExitCode.OK
    assert report["plugins"][0]["pages"] == 2
    project = Project.load(project_path)
    assert project.plugin_steps == []
    saved = project.output_directory / "cache" / "plugins" / "fake-words"
    assert len(list(saved.iterdir())) == 2


def test_run_reports_its_pages_although_a_plugin_does_not_start(
    enabled, plugin_folder, command, project_path
):
    switch_plugin(plugin_folder, error="no engine")

    code, report = command(
        "run", project_path, "--workers", "1", "--plugin", "fake-words"
    )

    assert code == ExitCode.PLUGIN
    assert report["written"] == 2
    assert "no engine" in report["plugins"][0]["problem"]


def test_run_and_export_let_a_plugin_write_one_file_for_the_whole_book(
    plugin_folder, command, project_path, tmp_path
):
    install_plugin(write_fake_plugin(tmp_path / "writer", "hocr_writer"))
    plugin = ("--plugin", "hocr-writer")
    book = "plugins/hocr-writer/book.html"

    _, report = command("run", project_path, "--workers", "1", *plugin)
    assert report["plugins"][0]["files"] == [book]

    pdf = tmp_path / "book.pdf"
    _, report = command("export", "pdf", project_path, pdf, *plugin)
    assert report["plugins"][0]["files"] == []

    output = Project.load(project_path).output_directory
    file = output / book
    file.write_text(file.read_text("utf-8") + "<!-- mine -->", "utf-8")
    other_words = ("--set", "hocr-writer.first_word=other")
    code, report = command("export", "pdf", project_path, pdf, *plugin, *other_words)
    assert code == ExitCode.OK
    assert report["plugins"][0]["kept_files"] == {
        book: "plugins/hocr-writer/book-2.html"
    }
    assert file.read_text("utf-8").endswith("mine -->")


def test_an_export_without_every_page_leaves_the_files_of_the_book_alone(
    plugin_folder, command, processed, tmp_path
):
    install_plugin(write_fake_plugin(tmp_path / "writer", "hocr_writer"))
    output = Project.load(processed).output_directory
    (output / "page_02.tif").unlink()

    pdf = tmp_path / "book.pdf"
    _, report = command("export", "pdf", processed, pdf, "--plugin", "hocr-writer")

    assert report["plugins"][0]["pages"] == 1
    assert not (output / "plugins").exists()


def test_check_reads_the_words_back_from_a_pdf_and_stores_the_settings(
    plugin_folder, command
):
    command("plugins", "add", plugin_folder, "--app-python")

    code, report = command("plugins", "check", "plugin")

    # The fake plugin finds a word on the blank sample page too.
    assert code == ExitCode.OK
    names = [step["name"] for step in report["steps"]]
    assert names == ["Start", "Settings", "Sample pages", "PDF"]
    assert {step["status"] for step in report["steps"]} == {"passed"}
    (stored,) = PluginRegistry.load().plugins
    assert (stored.id, stored.enabled) == ("fake-words", False)


def test_check_reports_a_folder_that_now_holds_another_plugin(
    enabled, plugin_folder, command
):
    switch_plugin(plugin_folder, id="other")

    code, report = command("plugins", "check", "fake-words")

    assert code == ExitCode.FAILED
    assert report["steps"][0]["status"] == "failed"
    assert (
        "now holds the plugin 'other'" in report["steps"][0]["findings"][0]["message"]
    )


def test_check_uses_the_python_named_on_the_command_line(enabled, command, tmp_path):
    code, report = command(
        "plugins", "check", "fake-words", "--python", tmp_path / "other"
    )

    assert code == ExitCode.FAILED
    assert "there is no Python at" in report["steps"][0]["findings"][0]["message"]


def test_check_marks_the_words_on_an_image_of_the_users(
    plugin_folder, command, tmp_path
):
    scan = write_output_page(tmp_path / "scan.tif")
    marked = tmp_path / "marked.png"

    _, report = command(
        "plugins", "check", plugin_folder, "--app-python", "--page", scan, marked
    )

    assert report["page_words"] == 1
    _, metadata = list_image_pages(marked)[0]
    assert (metadata.width, metadata.height) == (300, 100)
    assert PluginRegistry.load().plugins == []


def test_check_of_a_folder_asks_what_should_run_it(plugin_folder, command):
    code, error = command("plugins", "check", plugin_folder)

    assert code == ExitCode.USAGE
    assert "--app-python" in error
