"""A project keeps its stage list, and the settings no stage or page uses now."""

import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scantailor.core import pipeline, propagation
from scantailor.core.default_params import (
    DefaultParams,
    PageLayoutDefaults,
    apply_default_params,
)
from scantailor.core.models import (
    Dpi,
    ImageId,
    Margins,
    OrthogonalRotation,
    PageId,
    SubPage,
)
from scantailor.core.project import (
    ImageInfo,
    ImageMetadata,
    Project,
    StageListEntry,
    StageParamsEntry,
)
from scantailor.core.project_migrations import SPLIT_PAGES, STAGE_PARAMS_KEYS
from scantailor.core.propagation import (
    reset_orientation,
    seed_new_pages,
    set_page_count,
)
from scantailor.core.stage_findings import (
    CANNOT_RETURN,
    SETTINGS_STAY,
    Effect,
    Finding,
    Rule,
    StageListError,
    in_words,
)
from scantailor.core.stage_list import (
    StageList,
    add_stage,
    change_stage_list,
    copy_with_settings,
    left_out_stages,
    move_stage,
    propose_stage_list,
    restore_settings,
    stages_of,
    store_settings,
)
from scantailor.core.stage_params import collect_stage_params
from scantailor.core.stage_sequence import StageSequence
from scantailor.core.stages import Stage, plan, stored_names
from scantailor.filters.page_layout.params import ContentSize
from scantailor.filters.page_layout.params import Params as MarginsParams
from scantailor.filters.select_content.content_box import ContentBox
from scantailor.filters.select_content.detection import ContentDetectionMode
from scantailor.filters.select_content.params import Params as SelectContentParams

_SAVED_BY_1_0_0 = Path(__file__).parents[1] / "fixtures/projects/saved_by_1_0_0.json"
_CONTENT_FIRST = tuple(pipeline.DEFAULT_STAGES[i] for i in (0, 1, 3, 2, 5))


def _entries(*stages: Stage) -> list[StageListEntry]:
    return [StageListEntry(id=stage.id, version=stage.version) for stage in stages]


def _saved_entries(*stages: Stage) -> list[StageListEntry]:
    """Return the entries as this version saves them, with what each stage writes."""
    return [
        StageListEntry(
            id=stage.id, version=stage.version, writes=stored_names(stage.writes)
        )
        for stage in stages
    ]


_DRAWN = SelectContentParams(
    content_box=ContentBox(x=150, y=200, width=600, height=900),
    content_detection_mode=ContentDetectionMode.MANUAL,
)
_CONTENT_FIRST_AND_UNKNOWN = [
    *_entries(*_CONTENT_FIRST),
    StageListEntry(id="st-ocr"),
]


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


@pytest.mark.parametrize("settings_stored", [False, True])
def test_a_new_project_lists_the_stages_the_pipeline_runs_by_default(
    path, settings_stored
):
    project = Project()
    if settings_stored:
        store_settings(project, StageSequence())
    project.save(path)

    saved = json.loads(path.read_text("utf-8"))
    assert saved["version"] == 1
    assert "unlisted_stages" not in saved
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
        {"id": "st-output", "version": 1, "writes": ["pixels/output_page"]},
    ]
    listed = data["stages"]
    path = tmp_path / "newer.ScanTailor"
    path.write_text(json.dumps(data), "utf-8")

    project = Project.load(path).project
    stages = restore_settings(project)
    page = project.get_pages()[0]
    assert not stages.deskew_filter.settings.is_params_set(page)
    stages.deskew_filter.set_manual_angle(page, 3.0)
    change_stage_list(project, stages, [StageListEntry(id=i["id"]) for i in listed])
    store_settings(project, stages)
    project.save(path)

    saved = json.loads(path.read_text("utf-8"))
    assert saved["stages"] == data["stages"]
    for key in ("deskew", "st-ocr"):
        assert saved["stage_params"][key] == data["stage_params"][key]


_FIX, _SPLIT, _DESKEW, _CONTENT, _MARGINS, _OUTPUT = pipeline.DEFAULT_STAGES


def _missing(name: str, *writes: str) -> StageListEntry:
    """List a stage this version does not have, which says what it writes.

    Args:
        name (str): What a row calls it.
        *writes (str): The stored names of its outputs.
    """
    return StageListEntry(id=f"st-{name}", version=4, writes=writes)


def _newer(stage: Stage, *writes: str) -> StageListEntry:
    """List a newer version of a stage, which says what it writes if that is given.

    Args:
        stage (Stage): The stage as this version has it.
        *writes (str): The stored names of its outputs.
    """
    return StageListEntry(id=stage.id, version=2, writes=writes or None)


_SILENT = StageListEntry(id="st-ocr", version=4)


@pytest.mark.parametrize(
    ("listed", "waiting"),
    [
        (
            [
                _FIX,
                _SPLIT,
                _DESKEW,
                _missing("ocr", "measurement/words"),
                _CONTENT,
                _MARGINS,
                _OUTPUT,
            ],
            {},
        ),
        (
            [
                _FIX,
                _SPLIT,
                _DESKEW,
                _CONTENT,
                _MARGINS,
                _missing("dye", "pixels/scan"),
                _OUTPUT,
            ],
            {_OUTPUT: "dye"},
        ),
        (
            [_FIX, _SPLIT, _newer(_DESKEW), _CONTENT, _MARGINS, _OUTPUT],
            dict.fromkeys([_CONTENT, _MARGINS, _OUTPUT], "Deskew, version 2"),
        ),
        (
            [_FIX, _SPLIT, _newer(_CONTENT), _DESKEW, _MARGINS, _OUTPUT],
            dict.fromkeys([_MARGINS, _OUTPUT], "Select Content, version 2"),
        ),
        (
            [_FIX, _SPLIT, _CONTENT, _newer(_MARGINS), _DESKEW, _OUTPUT],
            {_OUTPUT: "Margins, version 2"},
        ),
        ([_FIX, _SPLIT, _DESKEW, _CONTENT, _MARGINS, _newer(_OUTPUT)], {}),
        (
            [_FIX, _SPLIT, _SILENT, _DESKEW, _CONTENT],
            dict.fromkeys([_DESKEW, _CONTENT], "ocr"),
        ),
        (
            [_FIX, _missing("ocr", "aura/content_area"), _DESKEW],
            {_DESKEW: "ocr"},
        ),
        (
            [
                _FIX,
                _SPLIT,
                _DESKEW,
                _missing("finder", "measurement/content_area/columns"),
                _MARGINS,
                _OUTPUT,
            ],
            dict.fromkeys([_MARGINS, _OUTPUT], "finder"),
        ),
        (
            [
                _FIX,
                _missing("finder", "measurement/content_area"),
                _CONTENT,
                _MARGINS,
                _OUTPUT,
            ],
            {},
        ),
        (
            [
                _FIX,
                _CONTENT,
                _MARGINS,
                _missing("dewarp", "transformation/bend"),
                _DESKEW,
                _OUTPUT,
            ],
            dict.fromkeys([_MARGINS, _DESKEW, _OUTPUT], "dewarp"),
        ),
        ([_FIX, _newer(_DESKEW, "measurement/angle"), _CONTENT, _OUTPUT], {}),
        (
            [
                _FIX,
                _missing("finder", "measurement/content_area"),
                _missing("dye", "pixels/scan"),
                _MARGINS,
                _OUTPUT,
            ],
            dict.fromkeys([_MARGINS, _OUTPUT], "finder"),
        ),
        ([_FIX, _DESKEW, _OUTPUT, _SILENT], {}),
        ([_FIX, _DESKEW, StageListEntry(id="deskew", writes=()), _OUTPUT], {}),
    ],
    ids=[
        "text recognition",
        "pixel stage",
        "newer Deskew",
        "newer Select Content above Deskew",
        "newer Margins above Deskew",
        "newer Output",
        "does not say what it writes",
        "writes an output of a kind unknown here",
        "content box in place of Select Content",
        "content box that Select Content replaces",
        "between Margins and Deskew",
        "newer Deskew that only measures",
        "two of them",
        "below Output",
        "id is the key of the settings of Deskew",
    ],
)
def test_only_the_stages_that_depend_on_a_missing_one_wait_for_it(listed, waiting):
    entries = [e if isinstance(e, StageListEntry) else _entries(e)[0] for e in listed]
    running = [e for e in listed if isinstance(e, Stage) and e not in waiting]

    stage_list = StageList.of(Project(stages=entries), StageSequence())

    assert stage_list.refusals == ()
    waits = {r.stage: r.waits_for.name for r in stage_list.rows if r.waits_for}
    assert waits == waiting
    assert list(stage_list.runnable) == running
    assert list(stage_list.order) == pipeline.run_order(running)


@pytest.mark.parametrize(
    ("listed", "refusal"),
    [
        ([_SILENT, *_entries(_FIX, _OUTPUT)], 'does not have the stage "ocr".'),
        ([*_entries(_FIX, _OUTPUT, _MARGINS), _SILENT], "Move Output below Margins."),
    ],
    ids=["missing at the top", "order cannot run"],
)
def test_no_stage_runs_when_all_wait_or_the_order_is_refused(listed, refusal):
    stage_list = StageList.of(Project(stages=listed), StageSequence())

    assert in_words(*stage_list.refusals).endswith(refusal)
    assert stage_list.runnable == stage_list.order == ()


def _proposed(
    project: Project, listed: list[Stage | StageListEntry], stages: StageSequence
) -> list[tuple[Effect, str]]:
    """Return what a change to another list would bring, in words.

    Args:
        project (Project): The project.
        listed (list[Stage | StageListEntry]): The proposed list.
        stages (StageSequence): The project's settings.
    """
    entries = [e if isinstance(e, StageListEntry) else _entries(e)[0] for e in listed]
    found = propose_stage_list(project, stages, entries).findings
    return [(each.effect, in_words(each)) for each in found]


def test_a_proposed_list_tells_what_the_change_brings_and_leaves_the_project_alone():
    project = Project(stages=_entries(*_CONTENT_FIRST))
    stages = StageSequence()
    image = ImageId(file_path=Path("turned.png"))
    project.add_image(image, ImageMetadata())
    stages.fix_orientation_filter.set_rotation(image, OrthogonalRotation(degrees=90))
    before = project.model_copy(deep=True)

    assert _proposed(project, [_CONTENT, _OUTPUT, _DESKEW], stages) == [
        (
            Effect.REFUSED,
            "Deskew changes the page, and Output above it has already written the "
            "page. Move Output below Deskew.",
        ),
        (
            Effect.REFUSED,
            "Rotated or trimmed scans: 1. Reset the rotation and the trim of each "
            "before removing Fix Orientation.",
        ),
        (
            Effect.LOST,
            "Fix Orientation is left out. Scans stay as they were scanned.",
        ),
        (Effect.LOST, "Split Pages is left out. Each scan becomes one page."),
    ]
    assert project == before


@pytest.mark.parametrize(
    ("missing", "listed", "found"),
    [
        (
            _missing("dye", "pixels/scan"),
            [_FIX, _missing("dye", "pixels/scan"), _MARGINS, _OUTPUT],
            "dye changes the scan, and Margins below it still sets up the page. "
            "Move dye below Margins.",
        ),
        (
            _newer(_CONTENT),
            [_FIX, _MARGINS, _CONTENT, _OUTPUT],
            "Margins needs the content box from Select Content, version 2, which is "
            "further down. Move Margins below Select Content, version 2.",
        ),
        (_SILENT, [_SILENT], 'This version does not have the stage "ocr".'),
    ],
    ids=["unknown", "newer", "nothing left to run"],
)
def test_a_stage_this_version_lacks_is_checked_by_what_the_project_says_of_it(
    missing, listed, found
):
    project = Project(
        stages=_entries(_FIX, _MARGINS, _OUTPUT), unlisted_stages=[missing]
    )

    assert _proposed(project, listed, StageSequence())[0] == (Effect.REFUSED, found)


def test_a_change_is_not_blamed_for_what_was_wrong_with_the_list_before():
    project = Project(stages=[*_entries(_OUTPUT, _DESKEW), _SILENT])

    assert _proposed(project, [_FIX, _OUTPUT, _DESKEW], StageSequence()) == [
        (Effect.LOST, f"ocr is left out. {CANNOT_RETURN}")
    ]


def test_a_refusal_that_only_names_another_stage_than_before_is_not_new():
    project = Project(stages=_entries(_DESKEW, _FIX))
    (before,) = StageList.of(project, StageSequence()).refusals

    entries = _entries(_DESKEW, _FIX, _SPLIT)
    (after,) = StageList.of(Project(stages=entries), StageSequence()).refusals

    assert before.stages != after.stages
    assert _proposed(project, [_DESKEW, _FIX, _SPLIT], StageSequence()) == []


def test_a_list_with_a_stage_twice_is_not_taken():
    project = Project()
    before = project.model_copy(deep=True)

    with pytest.raises(StageListError, match="Deskew is in the list twice"):
        change_stage_list(project, StageSequence(), _entries(_FIX, _DESKEW, _DESKEW))

    assert project == before


def _pressed(order: list[Stage], stage: Stage, *, up: bool) -> list[Stage] | Finding:
    """Move a stage with the arrow of its row.

    Args:
        order (list[Stage]): Built-in stages, first to last.
        stage (Stage): The stage to move.
        up (bool): Which arrow.
    """
    moved = move_stage(_entries(*order), order.index(stage), up=up)
    if isinstance(moved, Finding):
        return moved
    return [next(s for s in order if s.id == entry.id) for entry in moved]


def test_a_stage_takes_along_the_ones_that_have_to_stay_on_its_side():
    default = list(pipeline.DEFAULT_STAGES)
    both_above_deskew = [_FIX, _SPLIT, _CONTENT, _MARGINS, _DESKEW, _OUTPUT]

    assert _pressed(default, _MARGINS, up=True) == both_above_deskew
    assert _pressed(both_above_deskew, _CONTENT, up=False) == [
        *(_FIX, _SPLIT, _DESKEW, _CONTENT, _MARGINS, _OUTPUT)
    ]


@pytest.mark.parametrize(
    ("stage", "up", "rule", "reason"),
    [
        (_FIX, True, Rule.FIRST_ALREADY, "Fix Orientation is the first stage already."),
        (_OUTPUT, False, Rule.LAST_ALREADY, "Output is the last stage already."),
        (_DESKEW, True, Rule.HELD_BELOW, "Deskew has to stay below Fix Orientation."),
        (_MARGINS, False, Rule.HELD_ABOVE, "Margins has to stay above Output."),
    ],
)
def test_a_stage_that_cannot_move_says_what_holds_it(stage, up, rule, reason):
    found = _pressed(list(pipeline.DEFAULT_STAGES), stage, up=up)

    assert isinstance(found, Finding)
    assert (found.rule, found.effect) == (rule, Effect.STUCK)
    assert in_words(found) == reason


@pytest.mark.parametrize("row", [-1, 2])
def test_a_row_outside_the_list_has_no_stage_to_move(row):
    with pytest.raises(IndexError, match=f"No row {row} "):
        move_stage(_entries(_FIX, _DESKEW), row, up=False)


def test_a_move_keeps_every_list_running_and_the_other_arrow_takes_it_back():
    """Every list of built-in stages that runs, with each arrow of each row.

    The other arrow gives the first list back when the stage passed its neighbour
    alone. A stage that took others along leaves them behind on its way back.
    """
    running = [
        order
        for count in range(1, len(pipeline.DEFAULT_STAGES) + 1)
        for order in permutations(pipeline.DEFAULT_STAGES, count)
        if not plan(order).refusals
    ]
    for order in running:
        for row, stage in enumerate(order):
            for up in (True, False):
                moved = _pressed(list(order), stage, up=up)
                if isinstance(moved, Finding):
                    continue
                assert not plan(moved).refusals
                assert (moved.index(stage) < row) == up
                alone = list(order)
                alone.insert(row - 1 if up else row + 1, alone.pop(row))
                if moved == alone:
                    assert _pressed(moved, stage, up=not up) == list(order)


@pytest.mark.parametrize("stage", pipeline.DEFAULT_STAGES, ids=lambda s: s.name)
def test_a_stage_that_left_the_default_list_is_added_where_it_was(stage):
    rest = [each for each in pipeline.DEFAULT_STAGES if each is not stage]
    project = Project(stages=_entries(*rest))

    assert left_out_stages(project) == [stage.named]
    assert add_stage(project, stage.id) == _entries(*pipeline.DEFAULT_STAGES)


def test_a_stage_is_added_where_the_other_stages_let_it_work_best():
    entries = [*_entries(_CONTENT, _MARGINS), _missing("words"), *_entries(_OUTPUT)]

    project = Project(stages=entries)

    assert add_stage(project, _DESKEW.id) == [*_entries(_DESKEW), *entries]
    assert add_stage(project, _FIX.id) == [*_entries(_FIX), *entries]


@pytest.mark.parametrize(
    ("entry", "key", "name"),
    [
        (StageListEntry(id=_DESKEW.id, version=9), "deskew", "Deskew, version 9"),
        (_missing("words"), "st-words", "words"),
    ],
    ids=["newer version", "unknown stage"],
)
def test_a_stage_this_version_lacks_returns_only_if_it_has_settings(entry, key, name):
    rest = _entries(_FIX, _SPLIT, _CONTENT, _MARGINS, _OUTPUT)
    page = PageId(image_id=ImageId(file_path=Path("a.png")))
    stored = {key: [StageParamsEntry(page=page, params={"words": 3})]}

    def loss_and_return(project):
        plan = propose_stage_list(project, StageSequence(), rest)
        change_stage_list(project, StageSequence(), rest)
        return plan.losses[0].detail, [each.name for each in left_out_stages(project)]

    empty = Project(stages=[*rest, entry])
    kept = Project(stages=[*rest, entry], unlisted_params=stored)
    detail, offered = loss_and_return(empty)
    assert detail == CANNOT_RETURN
    assert name not in offered

    detail, offered = loss_and_return(kept)
    assert detail == SETTINGS_STAY
    assert name in offered
    assert entry in add_stage(kept, entry.id)


def test_a_copy_gives_back_the_settings_from_before_a_reset_and_a_change(path):
    turned = ImageInfo(id=ImageId(file_path=path.with_name("a.png")))
    project, stages = Project(images=[turned]), StageSequence()
    (page,) = project.get_pages()
    quarter = OrthogonalRotation(degrees=90)
    stages.fix_orientation_filter.set_rotation(turned.id, quarter)
    stages.deskew_filter.set_manual_angle(page, 5.0)
    before = copy_with_settings(project, stages)

    reset_orientation(project, stages, [turned.id])
    change_stage_list(project, stages, _entries(_SPLIT, _OUTPUT))

    assert StageList.of(project, stages).refusals == ()
    assert copy_with_settings(project, stages) != before
    restored = restore_settings(before)
    assert restored.fix_orientation_filter.get_rotation(turned.id) == quarter
    assert copy_with_settings(before, restored) == before


def test_a_reset_counts_the_pages_of_no_other_scan_again():
    wide = ImageMetadata(width=2000, height=1000, dpi=Dpi.uniform(300))
    turned, other = (
        ImageInfo(id=ImageId(file_path=Path(name)), metadata=wide)
        for name in ("a.png", "b.png")
    )

    reset_orientation(Project(images=[turned, other]), StageSequence(), [turned.id])

    assert (turned.num_sub_pages, other.num_sub_pages) == (2, 1)


def test_an_arrow_passes_a_stage_this_version_lacks_where_nothing_depends_on_it():
    entries = [*_entries(_FIX, _DESKEW), _missing("dye", "pixels/scan"), _SILENT]

    assert move_stage(entries, 3, up=True) == [*entries[:2], _SILENT, entries[2]]
    held = move_stage(entries, 2, up=True)
    assert isinstance(held, Finding)
    assert in_words(held) == "dye has to stay below Fix Orientation."


def test_the_file_says_what_each_stage_writes_and_keeps_what_a_later_version_said(
    path,
):
    kept = [
        {
            "id": "st-ocr",
            "version": 4,
            "writes": ["measurement/words", "aura"],
            "reads": ["pixels/scan"],
            "name": {"en": "Text"},
        },
        {"id": "st-stamps", "version": 1},
        {"id": "st-output", "version": 2, "reads": ["transformation/sheet"]},
    ]
    project = Project(stages=_entries(*pipeline.DEFAULT_STAGES[:5]))
    project.stages += [StageListEntry(**entry) for entry in kept]
    project.stages[2] = StageListEntry(id=pipeline.deskew.id, reads=["pixels/scan"])

    _reloaded(_reloaded(project, StageSequence(), path), StageSequence(), path)

    assert json.loads(path.read_text("utf-8"))["stages"] == [
        {"id": "st-fix-orientation", "version": 1, "writes": ["transformation/turn"]},
        {
            "id": "st-split-pages",
            "version": 1,
            "writes": ["transformation/split_line"],
        },
        {"id": "st-deskew", "version": 1, "writes": ["transformation/skew"]},
        {
            "id": "st-select-content",
            "version": 1,
            "writes": ["measurement/content_area"],
        },
        {"id": "st-margins", "version": 1, "writes": ["transformation/sheet"]},
        *kept,
    ]


def test_an_unknown_stage_named_like_the_settings_of_deskew_leaves_them_alone(path):
    listed = [*_entries(_DESKEW, _OUTPUT), StageListEntry(id="deskew", version=3)]
    image = ImageInfo(id=ImageId(file_path=path.with_name("a.png")))
    project, stages = Project(images=[image], stages=listed), StageSequence()
    (page,) = project.get_pages()
    stages.deskew_filter.set_manual_angle(page, 5.0)

    loaded = _reloaded(project, stages, path)

    assert restore_settings(loaded).deskew_filter.get_params(page).deskew_angle_deg == 5
    assert loaded.stages[2] == listed[2]


def test_stages_this_version_cannot_run_leave_the_list_and_return_as_they_were(path):
    image = ImageInfo(id=ImageId(file_path=path.with_name("a.png")))
    kept = [
        StageListEntry(id="st-deskew", version=2, writes=["transformation/skew"]),
        StageListEntry(id="st-ocr", version=4, reads=["pixels/scan"]),
    ]
    project = Project(images=[image], stages=[*_entries(_FIX), *kept])
    (page,) = project.get_pages()
    for key in ("deskew", "st-ocr"):
        values = StageParamsEntry(page=page, params={"deskew_angle_deg": "steep"})
        project.stage_params[key] = [values]
    before = project.model_copy(deep=True)

    stages = restore_settings(project)
    change_stage_list(project, stages, _entries(_FIX))
    stages.deskew_filter.set_manual_angle(page, 3.0)
    project = _reloaded(project, stages, path)
    assert project.stages == _saved_entries(_FIX)
    assert project.stage_params == before.stage_params
    stages = restore_settings(project)
    assert not stages.deskew_filter.settings.is_params_set(page)
    returning = [StageListEntry(id=entry.id) for entry in before.stages]
    change_stage_list(project, stages, returning)
    project = _reloaded(project, stages, path)

    assert project.stages == [*_saved_entries(_FIX), *kept]
    assert project.stage_params == before.stage_params
    assert project.unlisted_stages == []


@pytest.mark.parametrize("held", ["stage_params", "unlisted_params", "new_page_params"])
def test_1_0_0_refuses_the_default_list_while_the_values_of_another_stage_are_kept(
    path, held
):
    image = ImageInfo(id=ImageId(file_path=path.with_name("a.png")))
    project, stages = Project(images=[image]), StageSequence()
    (page,) = project.get_pages()
    project.stages.append(StageListEntry(id="st-ocr", version=4))
    params = {"words": ["a"]}
    is_per_page = held != "new_page_params"
    words = [StageParamsEntry(page=page, params=params)] if is_per_page else params
    getattr(project, held)["st-ocr"] = words

    change_stage_list(project, stages, _entries(*pipeline.DEFAULT_STAGES))
    project = _reloaded(project, stages, path)

    saved = json.loads(path.read_text("utf-8"))
    assert saved["version"] == "needs ScanTailor 1.1 or later"
    assert getattr(project, held)["st-ocr"] == words


def test_1_0_0_opens_the_default_list_after_a_stage_without_values_left_it(path):
    project, stages = Project(), StageSequence()
    default = _saved_entries(*pipeline.DEFAULT_STAGES)
    before = [*default, StageListEntry(id="st-ocr", version=4, writes=())]
    change_stage_list(project, stages, before)

    change_stage_list(project, stages, default)
    _reloaded(project, stages, path)
    assert json.loads(path.read_text("utf-8"))["version"] == 1

    change_stage_list(project, stages, before)
    assert project.stages == before


def test_an_entry_of_a_listed_stage_among_those_that_left_is_ignored(path):
    listed = _saved_entries(*pipeline.DEFAULT_STAGES)
    project = Project(
        stages=listed, unlisted_stages=[StageListEntry(id="st-deskew", version=2)]
    )
    assert project.known_stages == listed

    project = _reloaded(project, restore_settings(project), path)

    assert json.loads(path.read_text("utf-8"))["version"] == 1
    assert (project.stages, project.unlisted_stages) == (listed, [])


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


@pytest.mark.parametrize(
    "saved_under",
    [None, _entries(*_CONTENT_FIRST), _CONTENT_FIRST_AND_UNKNOWN],
    ids=["edited", "saved here", "saved here with an unknown stage"],
)
@pytest.mark.parametrize("size", [(1100, 1500), (0, 0)], ids=["known", "unknown"])
def test_a_box_without_a_view_is_a_default_one_unless_this_version_saved_the_list(
    tmp_path, path, saved_under, size
):
    Image.new("L", (1100, 1500)).save(tmp_path / "a.png")
    metadata = ImageMetadata(width=size[0], height=size[1], dpi=Dpi.uniform(300))
    image = ImageInfo(id=ImageId(file_path=tmp_path / "a.png"), metadata=metadata)
    project, stages = Project(images=[image]), StageSequence()
    (page,) = project.get_pages()
    stages.deskew_filter.set_manual_angle(page, 5.0)
    box = _DRAWN
    stages.select_content_filter.set_params(page, box)

    if saved_under is not None:
        project.stages = saved_under
    project = _reloaded(project, stages, path)
    project.stages = _entries(*_CONTENT_FIRST)
    loaded = restore_settings(project).select_content_filter.get_params(page)

    turned = not np.allclose(loaded.dependencies.view_transform, np.eye(3))
    assert loaded.content_box == box.content_box
    assert turned is (saved_under is None)


def test_a_box_whose_image_was_unread_at_opening_is_not_placed_by_a_later_save(
    tmp_path, path, monkeypatch
):
    scan = tmp_path / "a.png"
    image = ImageInfo(id=ImageId(file_path=scan))
    project = Project(images=[image], stages=_entries(*_CONTENT_FIRST))
    (page,) = project.get_pages()
    project.stage_params["select_content"] = [
        StageParamsEntry(page=page, params=_DRAWN.model_dump(mode="json"))
    ]
    stages = restore_settings(project)
    Image.new("L", (1100, 1500)).save(scan)

    loaded = _reloaded(project, stages, path)

    assert stages.select_content_filter.get_params(page) == _DRAWN
    placed = restore_settings(loaded).select_content_filter.get_params(page)
    assert placed.dependencies.view_transform


def test_a_box_whose_image_was_unread_at_opening_stays_put_once_its_size_is_known(
    tmp_path,
):
    image = ImageInfo(id=ImageId(file_path=tmp_path / "a.png"))
    project = Project(images=[image], stages=_entries(*_CONTENT_FIRST))
    (page,) = project.get_pages()
    turned = StageSequence()
    turned.deskew_filter.set_manual_angle(page, 5.0)
    turned.select_content_filter.set_params(page, _DRAWN)
    project.stage_params = collect_stage_params(turned, [page])
    stages = restore_settings(project)
    assert stages.select_content_filter.get_params(page) == _DRAWN

    project.store_source_size(image.id, 1100, 1500)
    readable = restore_settings(project).select_content_filter.get_params(page)
    change_stage_list(project, stages, _entries(*_CONTENT_FIRST[:-1]))

    placed = stages.select_content_filter.get_params(page)
    assert placed == readable
    assert not np.allclose(placed.dependencies.view_transform, np.eye(3))


@pytest.mark.parametrize(("stage_id", "name"), [("", "?"), ("st-", "st-")])
def test_a_listed_stage_without_a_name_is_shown_as_one_this_version_lacks(
    stage_id, name
):
    project = Project(stages=[StageListEntry(id=stage_id), *_entries(_DESKEW)])

    row, _deskew = StageList.of(project, StageSequence()).rows

    assert (row.name, row.stage) == (name, None)
    with pytest.raises(StageListError):
        stages_of(project)


def test_saving_again_does_not_try_an_unreadable_image_again(tmp_path, monkeypatch):
    image = ImageInfo(id=ImageId(file_path=tmp_path / "gone.png"))
    project = Project(images=[image], stages=_entries(*_CONTENT_FIRST))
    (page,) = project.get_pages()
    stages = StageSequence()
    stages.select_content_filter.set_params(page, _DRAWN)
    tried = []

    def fail(image_id):
        tried.append(image_id)
        raise OSError

    monkeypatch.setattr(propagation, "read_image_metadata", fail)

    store_settings(project, stages)
    store_settings(project, stages)

    assert tried == [image.id]


@pytest.fixture
def below_newer_deskew(tmp_path):
    """A project with a drawn box without a view, below a newer version of Deskew.

    Returns the project, its settings and its page.
    """
    metadata = ImageMetadata(width=1100, height=1500, dpi=Dpi.uniform(300))
    image = ImageInfo(id=ImageId(file_path=tmp_path / "a.png"), metadata=metadata)
    listed = [_newer(_DESKEW), *_entries(_CONTENT, _OUTPUT)]
    project, stages = Project(images=[image], stages=listed), StageSequence()
    (page,) = project.get_pages()
    stages.select_content_filter.set_params(page, _DRAWN)
    return project, stages, page


def test_a_box_stays_without_a_view_below_a_stage_whose_numbers_are_not_read(
    below_newer_deskew, path
):
    project, stages, page = below_newer_deskew

    loaded = restore_settings(_reloaded(project, stages, path))

    assert loaded.select_content_filter.get_params(page) == _DRAWN


@pytest.mark.parametrize(
    "proposed",
    [(_CONTENT, _OUTPUT), (_CONTENT, _DESKEW, _OUTPUT)],
    ids=["left out", "moved below"],
)
def test_a_stage_stays_while_boxes_depend_on_numbers_that_are_not_read(
    below_newer_deskew, proposed
):
    project, stages, page = below_newer_deskew
    listed, entries = list(project.stages), _entries(*proposed)

    (refusal,) = propose_stage_list(project, stages, entries).refusals
    with pytest.raises(StageListError, match=r"would move: 1\. .* Deskew, version 2"):
        change_stage_list(project, stages, entries)

    assert (refusal.rule, refusal.scans) == (
        Rule.BOXES_OF_UNKNOWN_VIEW,
        (page.image_id,),
    )
    assert project.stages == listed


def test_a_stage_whose_numbers_are_not_read_can_leave_when_boxes_have_a_view(
    below_newer_deskew,
):
    project, stages, page = below_newer_deskew
    stages.select_content_filter.set_params(page, _DRAWN.in_view(np.eye(3).tolist()))

    after = change_stage_list(project, stages, _entries(_CONTENT, _OUTPUT))

    assert after.runnable == (_CONTENT, _OUTPUT)


def test_pages_that_leave_with_split_pages_do_not_count_for_the_shared_size(spread):
    project, stages = Project(images=[spread]), StageSequence()
    settings = stages.page_layout_filter.settings
    size = ContentSize(width_mm=400, height_mm=400)
    for half in project.get_pages():
        settings.set_params(half, MarginsParams(content_size_mm=size))
    whole = [stage for stage in pipeline.DEFAULT_STAGES if stage.id != SPLIT_PAGES]

    change_stage_list(project, stages, _entries(*whole))

    assert settings.get_aggregate_hard_size_mm() == ContentSize()


@pytest.mark.parametrize(
    ("listed", "row", "kept"),
    [
        ((0, 1, 3, 2, 4, 5), 2, 3),
        ((0, 1, 3, 4, 5), 2, 2),
        ((0, 1, 2), 4, 2),
        ((), 4, 0),
    ],
    ids=["moved", "next below", "nothing below", "nothing runs"],
)
def test_the_current_row_stays_at_its_stage_or_the_next_one_of_the_old_list(
    listed, row, kept
):
    stages = StageSequence()
    before = StageList.of(Project(), stages)
    entries = _entries(*(pipeline.DEFAULT_STAGES[i] for i in listed))

    after = StageList.of(Project(stages=entries), stages)

    assert after.row_kept_from(before, row) == kept


def test_the_stage_below_a_dropped_one_is_found_in_the_order_of_the_list():
    stages = StageSequence()
    before = StageList.of(Project(stages=_entries(*_CONTENT_FIRST)), stages)
    without = [stage for stage in _CONTENT_FIRST if stage != pipeline.select_content]

    after = StageList.of(Project(stages=_entries(*without)), stages)

    assert after.rows[after.row_kept_from(before, 2)].stage == pipeline.deskew
