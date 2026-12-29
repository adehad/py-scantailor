"""A project keeps its stage list, and the settings no stage or page uses now."""

import json
from pathlib import Path

import pytest

from scantailor.core import pipeline
from scantailor.core.default_params import (
    DefaultParams,
    PageLayoutDefaults,
    apply_default_params,
)
from scantailor.core.models import ImageId, Margins, PageId, SubPage
from scantailor.core.project import (
    ImageInfo,
    Project,
    StageListEntry,
    StageParamsEntry,
)
from scantailor.core.project_migrations import SPLIT_PAGES, STAGE_PARAMS_KEYS
from scantailor.core.propagation import seed_new_pages, set_page_count
from scantailor.core.stage_list import restore_settings, stages_of, store_settings
from scantailor.core.stage_sequence import StageSequence
from scantailor.core.stages import Stage
from scantailor.filters.page_layout.params import ContentSize
from scantailor.filters.page_layout.params import Params as MarginsParams

_SAVED_BY_1_0_0 = Path(__file__).parents[1] / "fixtures/projects/saved_by_1_0_0.json"
_CONTENT_FIRST = tuple(pipeline.DEFAULT_STAGES[i] for i in (0, 1, 3, 2, 5))


def _entries(*stages: Stage) -> list[StageListEntry]:
    return [StageListEntry(id=stage.id, version=stage.version) for stage in stages]


def _reloaded(project: Project, stages: StageSequence, path: Path) -> Project:
    """Save a project with the settings of its stages and load it again.

    Args:
        project (Project): The project.
        stages (StageSequence): Its settings.
        path (pathlib.Path): Where to save it.
    """
    store_settings(project, stages)
    project.save(path)
    return Project.load(path).project


@pytest.fixture
def spread(tmp_path: Path) -> ImageInfo:
    """A scan that is split into two pages."""
    return ImageInfo(id=ImageId(file_path=tmp_path / "spread.png"), num_sub_pages=2)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    """Where a test saves its project."""
    return tmp_path / "book.ScanTailor"


def test_a_new_project_lists_the_stages_the_pipeline_runs_by_default(path):
    Project().save(path)

    assert json.loads(path.read_text("utf-8"))["version"] == 1
    assert stages_of(Project.load(path).project) == pipeline.DEFAULT_STAGES
    assert tuple(STAGE_PARAMS_KEYS) == tuple(s.id for s in pipeline.DEFAULT_STAGES)


def test_a_changed_list_is_loaded_as_saved_from_a_file_1_0_0_refuses(path):
    Project(stages=_entries(*_CONTENT_FIRST)).save(path)

    assert json.loads(path.read_text("utf-8"))["version"] == (
        "needs ScanTailor 1.1 or later"
    )
    assert stages_of(Project.load(path).project) == _CONTENT_FIRST


def test_the_values_of_stages_this_version_cannot_run_are_saved_as_stored(tmp_path):
    """One stage is unknown and one is a newer version of a known stage."""
    data = json.loads(_SAVED_BY_1_0_0.read_text("utf-8"))
    (entry,) = data["stage_params"]["deskew"]
    entry["params"] = {"deskew_angle_deg": "steep", "shear": [1]}
    data["stage_params"]["st-ocr"] = [{**entry, "params": {"words": ["a", None]}}]
    data["format"] = 2
    data["stages"] = [
        {"id": "st-ocr", "version": 4},
        {"id": "st-deskew", "version": 2},
        {"id": "st-output", "version": 1},
    ]
    path = tmp_path / "newer.ScanTailor"
    path.write_text(json.dumps(data), "utf-8")

    project = Project.load(path).project
    stages = restore_settings(project)
    page = project.get_pages()[0]
    assert not stages.deskew_filter.settings.is_params_set(page)
    stages.deskew_filter.set_manual_angle(page, 3.0)
    store_settings(project, stages)
    project.save(path)

    saved = json.loads(path.read_text("utf-8"))
    assert saved["stages"] == data["stages"]
    for key in ("deskew", "st-ocr"):
        assert saved["stage_params"][key] == data["stage_params"][key]


def _count_as_one_page(project: Project) -> None:
    project.images[0].num_sub_pages = 1


def _split_again(project: Project) -> None:
    project.images[0].num_sub_pages = 2


def _drop_split_pages(project: Project) -> None:
    project.stages = [s for s in project.stages if s.id != SPLIT_PAGES]


def _put_split_pages_back(project: Project) -> None:
    project.stages = _entries(*pipeline.DEFAULT_STAGES)


@pytest.mark.parametrize(
    ("leave", "come_back"),
    [
        (_count_as_one_page, _split_again),
        (_drop_split_pages, _put_split_pages_back),
    ],
    ids=["single page", "split pages dropped"],
)
def test_the_settings_of_the_halves_return_with_them_after_a_reload(
    leave, come_back, spread, path
):
    project, stages = Project(images=[spread]), StageSequence()
    halves = project.get_pages()
    for angle, half in enumerate(halves, 1):
        stages.deskew_filter.set_manual_angle(half, angle)
        size = ContentSize(width_mm=500, height_mm=500)
        stages.page_layout_filter.settings.set_params(
            half,
            MarginsParams(hard_margins_mm=Margins.uniform(90), content_size_mm=size),
        )

    leave(project)
    project = _reloaded(project, stages, path)
    assert project.unlisted_params
    assert project.get_pages() == [PageId(image_id=spread.id)]
    assert halves[0] not in {
        entry.page for entries in project.stage_params.values() for entry in entries
    }
    stages = restore_settings(project)
    shared = stages.page_layout_filter.settings.get_aggregate_hard_size_mm()
    assert shared == ContentSize()
    come_back(project)
    project = _reloaded(project, stages, path)

    assert project.get_pages() == halves
    assert project.unlisted_params == {}
    stages = restore_settings(project)
    for angle, half in enumerate(halves, 1):
        assert stages.deskew_filter.get_params(half).deskew_angle_deg == angle
        margins = stages.page_layout_filter.get_params(half).hard_margins_mm
        assert margins == Margins.uniform(90)


def test_a_removed_half_stays_removed_while_split_pages_is_out(spread, path):
    project, stages = Project(images=[spread]), StageSequence()
    left, right = project.get_pages()
    for half in (left, right):
        stages.deskew_filter.set_manual_angle(half, 1.0)
    project.remove_pages([left])

    _drop_split_pages(project)
    project = _reloaded(project, stages, path)
    assert project.get_pages() == [PageId(image_id=spread.id)]
    assert [entry.page for entry in project.unlisted_params["deskew"]] == [right]
    _put_split_pages_back(project)

    assert project.get_pages() == [right]
    assert right.sub_page is SubPage.RIGHT_PAGE


def _margins_of(*sizes: float) -> list[DefaultParams]:
    return [
        DefaultParams(
            page_layout=PageLayoutDefaults(hard_margins_mm=Margins.uniform(n))
        )
        for n in sizes
    ]


def test_halves_nobody_changed_start_from_the_profile_without_being_stored(
    spread, path
):
    spread.num_sub_pages = 1
    project, stages = Project(images=[spread]), StageSequence()
    (wide,) = _margins_of(42)
    apply_default_params(stages, [spread.id], wide)

    project = _reloaded(project, stages, path)
    assert project.unlisted_params == {}
    stages = restore_settings(project)
    set_page_count(project, stages, spread.id, 2)
    left, right = project.get_pages()
    project.remove_pages([left])
    project = _reloaded(project, stages, path)
    stages = restore_settings(project)
    project.restore_removed_half(spread.id)

    for page in (left, right):
        margins = stages.page_layout_filter.get_params(page).hard_margins_mm
        assert margins == Margins.uniform(42)


def test_halves_listed_again_in_the_file_start_from_the_profile(spread, path):
    project, stages = Project(images=[spread]), StageSequence()
    halves = project.get_pages()
    (wide,) = _margins_of(42)
    apply_default_params(stages, [spread.id], wide)

    _drop_split_pages(project)
    project = _reloaded(project, stages, path)
    assert project.unlisted_params == {}
    _put_split_pages_back(project)
    stages = restore_settings(project)

    assert project.get_pages() == halves
    for half in halves:
        margins = stages.page_layout_filter.get_params(half).hard_margins_mm
        assert margins == Margins.uniform(42)


def test_halves_of_scans_added_with_another_profile_keep_that_one(tmp_path, path):
    images = [ImageInfo(id=ImageId(file_path=tmp_path / name)) for name in "ab"]
    project, stages = Project(images=images), StageSequence()
    first, second = _margins_of(20, 30)
    apply_default_params(stages, [images[0].id], first)
    seed_new_pages(stages, [images[1].id], second)

    stages = restore_settings(_reloaded(project, stages, path))

    for image, size in zip(images, (20, 30), strict=True):
        half = PageId(image_id=image.id, sub_page=SubPage.LEFT_PAGE)
        margins = stages.page_layout_filter.get_params(half).hard_margins_mm
        assert margins == Margins.uniform(size)


def test_the_shared_size_is_the_same_before_and_after_a_reload(spread, path):
    project, stages = Project(images=[spread]), StageSequence()
    settings = stages.page_layout_filter.settings
    size = ContentSize(width_mm=400, height_mm=400)
    for half in project.get_pages():
        settings.set_params(half, MarginsParams(content_size_mm=size))

    set_page_count(project, stages, spread.id, 1)

    assert settings.get_aggregate_hard_size_mm() == ContentSize()
    stages = restore_settings(_reloaded(project, stages, path))
    settings = stages.page_layout_filter.settings
    assert settings.get_aggregate_hard_size_mm() == ContentSize()


def test_removing_a_scan_drops_what_a_kept_stage_stored_for_its_other_pages(spread):
    whole = StageParamsEntry(page=PageId(image_id=spread.id), params={"words": 3})
    project = Project(images=[spread], unlisted_params={"st-ocr": [whole]})
    left, right = project.get_pages()

    project.remove_pages([left])
    assert project.unlisted_params == {"st-ocr": [whole]}

    project.remove_pages([right])
    assert project.unlisted_params == {}


def test_a_listed_stage_without_a_version_is_the_first_version(path):
    listed = [{"id": stage.id} for stage in _CONTENT_FIRST]
    path.write_text(json.dumps({"format": 2, "images": [], "stages": listed}), "utf-8")

    assert stages_of(Project.load(path).project) == _CONTENT_FIRST
