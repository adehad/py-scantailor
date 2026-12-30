"""Projects from a newer version on the command line."""

import json
from pathlib import Path

import pytest

from scantailor.cli.errors import ExitCode
from scantailor.cli.main import main


@pytest.fixture
def newer_project(project_path: Path) -> Path:
    """The sample project with a part and a writer from a later version."""
    data = json.loads(project_path.read_text("utf-8"))
    data |= {"bookmarks": [], "written_by": "9.0.0"}
    data["stage_defaults"]["output_color_mode"] = "sepia"
    project_path.write_text(json.dumps(data), "utf-8")
    return project_path


def test_a_reading_command_warns_and_goes_on(newer_project, log_messages):
    assert main(["status", str(newer_project)]) == ExitCode.OK

    (warning,) = (message for message in log_messages if "bookmarks" in message)
    assert 'Project data "bookmarks"' in warning
    assert "9.0.0" in warning


@pytest.mark.parametrize(
    "command",
    [
        lambda path: ["options", "set", path, "output_color_mode", "mixed"],
        lambda path: ["run", path, "--workers", "1"],
    ],
    ids=["options set", "run"],
)
def test_a_saving_command_refuses_until_it_is_forced(
    command, newer_project, log_messages, capsys
):
    before = newer_project.read_bytes()

    assert main(command(str(newer_project))) == ExitCode.PROJECT
    assert newer_project.read_bytes() == before
    assert "--force" in capsys.readouterr().err
    assert any('Project data "bookmarks"' in message for message in log_messages)

    assert main([*command(str(newer_project)), "--force"]) == ExitCode.OK
    saved = newer_project.read_text("utf-8")
    assert "bookmarks" not in saved
    assert "sepia" not in saved


def _list_stages(project_path: Path, *ids: str) -> None:
    data = json.loads(project_path.read_text("utf-8"))
    data["stages"] = [{"id": stage, "version": 1} for stage in ids]
    project_path.write_text(json.dumps(data), "utf-8")


@pytest.mark.parametrize(
    ("ids", "reason"),
    [
        (("st-deskew", "st-split-pages"), "Move Deskew below Split Pages"),
        (("st-page-numbers",), 'does not have the stage "page numbers"'),
        ((), "The stage list is empty"),
    ],
    ids=["impossible order", "unknown stage", "empty"],
)
def test_a_stage_list_that_cannot_run_opens_and_a_run_says_why(
    ids, reason, project_path, capsys
):
    _list_stages(project_path, *ids)
    before = project_path.read_bytes()

    assert main(["status", str(project_path)]) == ExitCode.OK
    capsys.readouterr()
    code = main(["run", str(project_path), "--workers", "1"])

    assert code == ExitCode.PROJECT
    error = capsys.readouterr().err
    assert reason in error
    assert "Traceback" not in error
    assert project_path.read_bytes() == before


def test_a_run_warns_of_a_worse_order_and_only_notes_a_stage_that_runs_later(
    project_path, log_records
):
    first = ("st-fix-orientation", "st-split-pages", "st-select-content")
    _list_stages(project_path, *first, "st-margins", "st-deskew", "st-output")

    assert main(["run", str(project_path), "--workers", "1"]) == ExitCode.OK

    level_of = {each["message"]: each["level"] for each in log_records}
    assert level_of["Margins runs after Deskew."] == "INFO"
    (worse,) = (each for each in level_of if "Select Content is above Deskew" in each)
    assert level_of[worse] == "WARNING"


@pytest.mark.parametrize("stages", ["broken", [{"id": "st-output"}, {"id": 5}]])
def test_a_forced_run_stops_at_a_stage_list_it_cannot_read(
    stages, project_path, capsys
):
    data = json.loads(project_path.read_text("utf-8")) | {"stages": stages}
    project_path.write_text(json.dumps(data), "utf-8")
    before = project_path.read_bytes()

    code = main(["run", str(project_path), "--workers", "1", "--force"])

    assert code == ExitCode.PROJECT
    assert "cannot read the stage list" in capsys.readouterr().err
    assert project_path.read_bytes() == before


def test_a_saving_command_needs_no_force_when_it_keeps_the_unknown_stage(project_path):
    _list_stages(project_path, "st-page-numbers")

    command = ["options", "set", str(project_path), "output_color_mode", "mixed"]

    assert main(command) == ExitCode.OK
    stages = json.loads(project_path.read_text("utf-8"))["stages"]
    assert stages == [{"id": "st-page-numbers", "version": 1}]
