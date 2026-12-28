"""Upgrades of project files that older versions wrote."""

import json

import pytest

from scantailor.core.project import Project


@pytest.mark.parametrize(
    ("black_on_white", "chosen"), [(False, True), (True, None)], ids=["light", "dark"]
)
def test_only_a_light_on_dark_page_stored_without_the_manual_flag_counts_as_chosen(
    black_on_white, chosen, tmp_path
):
    page = {"image_id": {"file_path": "a.png"}}
    entry = {"page": page, "params": {"black_on_white": black_on_white}}
    path = tmp_path / "old.ScanTailor"
    path.write_text(json.dumps({"stage_params": {"output": [entry]}}), "utf-8")

    params = Project.load(path).project.stage_params["output"][0].params

    assert params.get("black_on_white_set_manually") is chosen
