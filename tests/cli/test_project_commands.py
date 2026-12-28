"""Status, stage options and project round trips, without running the batch."""

import json
from pathlib import Path

import pytest

from scantailor.cli.errors import CliError, ExitCode
from scantailor.cli.operations import project_status, set_option, show_options
from scantailor.cli.project_file import load_project, save_project
from scantailor.core.project import Project, StageParamsEntry
from scantailor.core.stage_params import STAGE_DEFAULT_CHOICES, collect_stage_defaults
from scantailor.core.stage_sequence import StageSequence
from scantailor.filters.deskew.dependencies import Dependencies


def test_status_before_any_run_lists_both_pages_with_no_output(
    project_path: Path,
) -> None:
    status = project_status(project_path)

    assert status.page_count == 2
    assert status.outputs_present == 0
    assert [page.page for page in status.pages] == ["page_01.png", "page_02.png"]
    assert all(not page.output_exists for page in status.pages)
    assert all(page.output and page.output.endswith(".tif") for page in status.pages)


def test_status_json_has_the_documented_top_level_keys(project_path: Path) -> None:
    document = json.loads(project_status(project_path).model_dump_json())

    assert set(document) == {
        "project",
        "output_directory",
        "layout_direction",
        "pdf_sources",
        "page_count",
        "outputs_present",
        "stage_params_set",
        "pages",
    }
    assert document["layout_direction"] == "LTR"
    assert document["pdf_sources"] == []


def test_options_show_reports_stage_defaults_by_name(project_path: Path) -> None:
    defaults = show_options(project_path).defaults

    assert defaults["output_color_mode"] == "bw"
    assert "output_dpi" in defaults


def test_set_option_saves_a_valid_value(project_path: Path) -> None:
    report = set_option(project_path, "output_color_mode", "colorOrGray")

    assert report.defaults["output_color_mode"] == "colorOrGray"
    assert show_options(project_path).defaults["output_color_mode"] == "colorOrGray"


def test_set_option_reads_json_values(project_path: Path) -> None:
    report = set_option(project_path, "page_detection_tolerance", "0.25")

    assert report.defaults["page_detection_tolerance"] == pytest.approx(0.25)


def test_an_angle_with_no_recorded_method_is_kept_until_the_method_changes(
    project_path,
):
    outline = ((0.0, 0.0), (9.0, 0.0), (9.0, 9.0), (0.0, 9.0))
    project = Project.load(project_path).project
    page = project.get_pages()[0]
    params = {"deskew_angle_deg": 2.0, "dependencies": {"page_outline": outline}}
    project.stage_params = {"deskew": [StageParamsEntry(page=page, params=params)]}
    project.stage_defaults["deskew_content_based"] = False
    project.save(project_path)
    now = Dependencies(page_outline=outline, dpi=300, measures_polarity=True)

    _, opened = load_project(project_path)
    set_option(project_path, "deskew_content_based", "true")
    _, changed = load_project(project_path)

    assert not opened.deskew_filter.needs_detection(page, now)
    assert changed.deskew_filter.needs_detection(page, now)


@pytest.mark.parametrize("name", STAGE_DEFAULT_CHOICES)
def test_a_refused_value_names_the_ones_that_work_and_leaves_the_file_untouched(
    project_path, name
):
    before = project_path.read_bytes()

    with pytest.raises(CliError) as refused:
        set_option(project_path, name, "not-a-value")

    assert refused.value.code == ExitCode.OPTION
    assert project_path.read_bytes() == before
    listed = refused.value.message.partition("accepted values: ")[2].split(", ")
    returned = []
    saved = []
    for value in listed:
        returned.append(set_option(project_path, name, value).defaults[name])
        saved.append(show_options(project_path).defaults[name])
    # Compared as JSON, because 1 == True in Python.
    expected = json.dumps(STAGE_DEFAULT_CHOICES[name])
    assert json.dumps(returned) == expected
    assert json.dumps(saved) == expected


@pytest.mark.parametrize(
    ("name", "typed"), [("deskew_auto_oblique", "1"), ("page_detection_box", "true")]
)
def test_a_value_of_the_wrong_type_is_refused(project_path, name, typed):
    with pytest.raises(CliError) as refused:
        set_option(project_path, name, typed)

    assert refused.value.code == ExitCode.OPTION


def test_every_default_with_a_fixed_set_has_its_values_listed():
    defaults = collect_stage_defaults(StageSequence())

    fixed = {key for key, value in defaults.items() if isinstance(value, str | bool)}

    assert set(STAGE_DEFAULT_CHOICES) == fixed


def test_set_option_rejects_an_unknown_name_and_lists_the_known_ones(
    project_path: Path,
) -> None:
    with pytest.raises(CliError) as refused:
        set_option(project_path, "no_such_option", "1")

    assert refused.value.code == ExitCode.OPTION
    assert "output_color_mode" in refused.value.message


def test_saved_project_reloads_to_the_same_document(
    tmp_path: Path, project_path: Path
) -> None:
    set_option(project_path, "output_color_mode", "colorOrGray")
    project, stages = load_project(project_path)
    copy = tmp_path / "proj" / "copy.json"

    save_project(project, stages, copy)

    original = json.loads(project_path.read_text(encoding="utf-8"))
    reloaded = json.loads(copy.read_text(encoding="utf-8"))
    assert reloaded == original


def test_load_refuses_a_missing_project_file(tmp_path: Path) -> None:
    with pytest.raises(CliError) as refused:
        load_project(tmp_path / "absent.json")

    assert refused.value.code == ExitCode.PROJECT


def test_load_refuses_a_file_that_is_not_a_project(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{ not json", encoding="utf-8")

    with pytest.raises(CliError) as refused:
        load_project(broken)

    assert refused.value.code == ExitCode.PROJECT
