"""Listing what a project file holds that this version does not know."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from scantailor.core.known_values import read_known_values
from scantailor.core.project import Project
from scantailor.core.project_migrations import PROJECT_FORMAT, default_stage_list
from scantailor.core.stage_params import restore_stages
from scantailor.core.unknown_parts import find_unknown_parts
from scantailor.core.xml_compat import import_xml_project
from scantailor.filters.output.params import Params

_FIXTURES = Path(__file__).parents[1] / "fixtures"
_SAVED_BY_1_0_0 = _FIXTURES / "projects" / "saved_by_1_0_0.json"


def _unknown_parts_of(path: Path) -> list[str]:
    return [str(part) for part in find_unknown_parts(Project.load(path))]


def _add_top_level_part(data: dict[str, Any]) -> None:
    data["bookmarks"] = [{"title": "Chapter 1"}]


def _add_image_detail(data: dict[str, Any]) -> None:
    data["images"][0]["metadata"]["paper"] = "vellum"


def _add_stage(data: dict[str, Any]) -> None:
    entry = data["stage_params"]["deskew"][0]
    data["stage_params"]["text_recognition"] = [entry, entry]


def _list_a_stage(data: dict[str, Any]) -> None:
    data["format"] = 2
    data["stages"] = [*default_stage_list(), {"id": "st-text-recognition"}]


def _list_a_stage_with_a_new_key(data: dict[str, Any]) -> None:
    _list_a_stage(data)
    data["stages"][-1]["reads"] = ["pixels/scan"]


def _list_deskew_with_a_new_key(data: dict[str, Any]) -> None:
    data["format"] = 2
    data["stages"] = default_stage_list()
    data["stages"][2]["reads"] = ["pixels/scan"]


def _list_a_stage_named_like_the_settings_of_deskew(data: dict[str, Any]) -> None:
    data["format"] = 2
    data["stages"] = [*default_stage_list(), {"id": "deskew"}]


def _list_a_newer_deskew(data: dict[str, Any]) -> None:
    data["format"] = 2
    data["stages"] = default_stage_list()
    data["stages"][2]["version"] = 2
    for entry in data["stage_params"]["deskew"]:
        entry["params"]["shear"] = 1


def _add_stage_with_a_broken_page(data: dict[str, Any]) -> None:
    data["stage_params"]["ocr"] = [{"page": {"sub_page": 9}, "params": {}}]


def _add_setting(data: dict[str, Any]) -> None:
    data["stage_params"]["output"][0]["params"]["ink_colour"] = "sepia"


def _add_setting_in_a_group(data: dict[str, Any]) -> None:
    params = data["stage_params"]["deskew"][0]["params"]
    params["detected_rotation"] = {
        "angle_deg": 1.0,
        "dependencies": {"page_outline": [], "scan_side": "back"},
    }


def _add_trim_setting(data: dict[str, Any]) -> None:
    page = data["stage_params"]["deskew"][0]["page"]
    params = {"degrees": 90, "trim": {"enabled": True, "feather": 3}}
    data["stage_params"]["fix_orientation"] = [{"page": page, "params": params}]


def _add_project_wide_setting(data: dict[str, Any]) -> None:
    data["stage_defaults"]["ocr_language"] = "eng"


def _add_setting_of_new_pages(data: dict[str, Any]) -> None:
    data["new_page_params"] = {"page_layout": {"gutter_mm": 5}}


def _add_stage_of_another_shape(data: dict[str, Any]) -> None:
    data["stage_params"]["ocr"] = [{"x": 1}]


def _add_stage_without_a_list(data: dict[str, Any]) -> None:
    data["stage_params"]["ocr"] = {"language": "eng"}


def _add_file_detail(data: dict[str, Any]) -> None:
    (stamp, *_others) = data["output_records"][0]["files"].values()
    stamp["owner"] = "scanner"


def _add_a_long_name(data: dict[str, Any]) -> None:
    data["a" * 400] = 1


def _break_an_entry_of_a_stage(data: dict[str, Any]) -> None:
    entries = data["stage_params"]["output"]
    entries.append({**entries[0], "params": None})


def _break_an_output_record(data: dict[str, Any]) -> None:
    records = data["output_records"]
    broken = {"params_hash": [1], "dewarp_metrics": "good", "owner": "scanner"}
    records.append({**records[0], **broken})


def _store_a_zone_of_another_shape(data: dict[str, Any]) -> None:
    data["stage_params"]["output"][0]["params"]["fill_zones"] = ["round"]


def _store_the_format_as_text(data: dict[str, Any]) -> None:
    data["format"] = "1"


def _raise_format(data: dict[str, Any]) -> None:
    data["version"] = "needs ScanTailor 1.1 or later"
    data["format"] = PROJECT_FORMAT + 1


def _store_an_unknown_value(data: dict[str, Any]) -> None:
    data["stage_params"]["output"][0]["params"]["color_mode"] = "sepia"


def _store_an_unknown_split_type(data: dict[str, Any]) -> None:
    layout = data["stage_params"]["page_split"][0]["params"]["page_layout"]
    layout["layout_type"] = "three-pages"


def _store_an_unknown_project_wide_value(data: dict[str, Any]) -> None:
    data["stage_defaults"]["output_color_mode"] = "sepia"


def _store_an_unknown_resolution(data: dict[str, Any]) -> None:
    data["stage_defaults"]["output_dpi"] = {"horizontal": "future", "vertical": 600}


def _store_an_unknown_reading_order(data: dict[str, Any]) -> None:
    data["layout_direction"] = "TTB"


@pytest.mark.parametrize(
    ("change", "line"),
    [
        (_add_top_level_part, 'Project data "bookmarks"'),
        (_add_image_detail, 'Project data "images > metadata > paper" in 1 place'),
        (
            _add_stage,
            'The stage "text recognition", with settings for 2 pages, kept when saving',
        ),
        (_list_a_stage, 'The stage "text recognition", kept when saving'),
        (
            _list_a_stage_with_a_new_key,
            'The stage "text recognition", kept when saving',
        ),
        (_list_deskew_with_a_new_key, 'Project data "stages > reads" in 1 place'),
        (
            _list_a_stage_named_like_the_settings_of_deskew,
            'The stage "deskew", kept when saving',
        ),
        (
            _list_a_newer_deskew,
            'The stage "Deskew, version 2", with settings for 1 page, kept when saving',
        ),
        (_add_stage_with_a_broken_page, 'The stage "ocr"'),
        (_add_stage_of_another_shape, 'The stage "ocr"'),
        (_add_stage_without_a_list, 'The stage "ocr"'),
        (_add_file_detail, 'Project data "output records > files > owner" in 1 place'),
        (_add_a_long_name, f'Project data "{"a" * 39}\N{HORIZONTAL ELLIPSIS}"'),
        (
            _break_an_entry_of_a_stage,
            'Project data "stage params > output" has an entry this version cannot '
            "read in 1 place",
        ),
        (
            _break_an_output_record,
            'Project data "output records" has an entry this version cannot read '
            "in 1 place",
        ),
        (
            _store_a_zone_of_another_shape,
            'Output: the setting "fill zones" has an entry this version cannot read '
            "on 1 page",
        ),
        (_add_setting, 'Output: the setting "ink colour" on 1 page'),
        (
            _add_setting_in_a_group,
            'Deskew: the setting "detected rotation > dependencies > scan side" '
            "on 1 page",
        ),
        (_add_trim_setting, 'Fix Orientation: the setting "trim > feather" on 1 page'),
        (_add_project_wide_setting, 'The project-wide setting "ocr language"'),
        (
            _add_setting_of_new_pages,
            'The project-wide setting "new page params > page layout > gutter mm"',
        ),
        (_store_the_format_as_text, 'Project data "format" has the unknown value "1"'),
        (_raise_format, "File format 3. This version reads formats up to 2."),
        (
            _store_an_unknown_value,
            'Output: the setting "color mode" has the unknown value "sepia" on 1 page',
        ),
        (
            _store_an_unknown_split_type,
            'Page Split: the setting "page layout" has a value this version cannot '
            "read on 1 page",
        ),
        (
            _store_an_unknown_project_wide_value,
            'The project-wide setting "output color mode" has the unknown value '
            '"sepia"',
        ),
        (
            _store_an_unknown_resolution,
            'The project-wide setting "output dpi" has a value this version cannot '
            "read",
        ),
        (
            _store_an_unknown_reading_order,
            'Project data "layout direction" has the unknown value "TTB"',
        ),
    ],
)
def test_a_part_this_version_does_not_know_is_named(change, line, tmp_path):
    data = json.loads(_SAVED_BY_1_0_0.read_text("utf-8"))
    change(data)
    path = tmp_path / "newer.ScanTailor"
    path.write_text(json.dumps(data), "utf-8")

    assert _unknown_parts_of(path) == [line]


def test_only_the_unknown_value_opens_with_its_default(tmp_path):
    data = json.loads(_SAVED_BY_1_0_0.read_text("utf-8"))
    data["stage_params"]["output"][0]["params"] |= {
        "color_mode": "sepia",
        "depth_perception": 1.5,
    }
    path = tmp_path / "newer.ScanTailor"
    path.write_text(json.dumps(data), "utf-8")

    project = Project.load(path).project
    stages = restore_stages(project.stage_defaults, project.stage_params)

    params = stages.output_filter.get_params(project.stage_params["output"][0].page)
    assert params.color_mode is Params().color_mode
    assert params.depth_perception == 1.5


def test_damaged_entries_leave_the_others_of_their_list(tmp_path):
    """Two in a row show that dropping one does not move the drop of the next."""
    data = json.loads(_SAVED_BY_1_0_0.read_text("utf-8"))
    entry = data["stage_params"]["output"][0]
    broken = {**entry, "params": None}
    data["stage_params"]["output"] = [broken, broken, entry, broken]
    stored = json.dumps(data)
    path = tmp_path / "damaged.ScanTailor"
    path.write_text(stored, "utf-8")

    (kept,) = Project.load(path).project.stage_params["output"]

    assert kept.params == entry["params"]
    assert read_known_values(Project, data, required={"images"}).lost
    assert json.dumps(data) == stored


@pytest.mark.parametrize(
    "damage",
    [
        lambda data: data["images"][0]["id"].update(file_path=5),
        lambda data: data["images"].append("junk"),
        lambda data: data["stage_params"]["output"][0]["page"].update(sub_page=9),
    ],
    ids=["image path", "image", "page id"],
)
def test_a_broken_page_or_image_still_fails_to_load(damage, tmp_path):
    data = json.loads(_SAVED_BY_1_0_0.read_text("utf-8"))
    damage(data)
    path = tmp_path / "damaged.ScanTailor"
    path.write_text(json.dumps(data), "utf-8")

    with pytest.raises(ValidationError):
        Project.load(path)


def test_a_file_nested_too_deeply_to_read_fails_like_any_damaged_file(tmp_path):
    path = tmp_path / "damaged.ScanTailor"
    path.write_text('{"a": ' + "[" * 200_000, "utf-8")

    with pytest.raises(ValueError, match="too deeply"):
        Project.load(path)


def test_the_version_of_an_imported_project_is_no_newer_format(tmp_path):
    """1.0.0 kept the 3 or 4 of a project imported from ScanTailor Advanced."""
    path = tmp_path / "imported.ScanTailor"
    path.write_text('{"version": 4}', "utf-8")

    assert _unknown_parts_of(path) == []


def test_a_project_saved_by_1_0_0_has_no_unknown_parts():
    assert _unknown_parts_of(_SAVED_BY_1_0_0) == []


def test_a_project_this_version_saves_has_no_unknown_parts(tmp_path):
    """The imported project fills in settings that a new project leaves empty."""
    source = _FIXTURES / "xml_projects/split_and_mixed/split_and_mixed.ScanTailor"
    project = import_xml_project(source, source.read_text("utf-8")).project
    path = tmp_path / "current.ScanTailor"
    project.save(path)

    assert _unknown_parts_of(path) == []


def test_saving_a_newer_project_writes_what_1_0_0_opens(tmp_path):
    path = tmp_path / "p.ScanTailor"
    newer = {"version": "needs ScanTailor 1.1 or later", "format": PROJECT_FORMAT + 1}
    path.write_text(json.dumps(newer), "utf-8")

    Project.load(path).project.save(path)

    saved = json.loads(path.read_text("utf-8"))
    assert (saved["version"], saved["format"]) == (1, PROJECT_FORMAT)
