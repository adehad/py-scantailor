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
