"""A batch past Page Split carries a detected spread on as its two halves."""

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import pytest

import scantailor.core.batch as batch_module
from scantailor.core.batch import (
    BatchEvent,
    BatchResult,
    PageDetected,
    PageFailed,
    PagesListed,
    run_batch,
)
from scantailor.core.image_io import list_image_pages, read_image_metadata
from scantailor.core.models import ImageId, OrthogonalRotation, PageId, SubPage
from scantailor.core.project import ImageMetadata, Project
from scantailor.core.propagation import ProjectPageLister
from scantailor.core.stage_params import collect_stage_params
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.page_layout.params import ContentSize
from scantailor.filters.page_layout.params import Params as LayoutParams
from scantailor.filters.page_split.layout_type import LayoutType
from scantailor.filters.select_content.content_box import ContentBox
from scantailor.filters.select_content.params import ContentDetectionMode, Params
from scantailor.imageproc.filters import bgr_to_gray
from scantailor.imageproc.geometry import rotate_orthogonal

SPREAD = Path(__file__).parents[1] / "fixtures/xml_projects/split_and_mixed/scans"


@pytest.fixture
def spread_project(tmp_path: Path) -> Project:
    """A project holding the fixture spread as one page, before Page Split ran."""
    source = tmp_path / "scans" / "spread.tif"
    source.parent.mkdir()
    shutil.copy(SPREAD / "spread.tif", source)
    _, metadata = list_image_pages(source)[0]
    project = Project()
    project.add_image(
        ImageId(file_path=source),
        ImageMetadata(width=metadata.width, height=metadata.height, dpi=metadata.dpi),
    )
    return project


def _halves(project: Project) -> list[PageId]:
    image_id = project.images[0].id
    return [
        PageId(image_id=image_id, sub_page=SubPage.LEFT_PAGE),
        PageId(image_id=image_id, sub_page=SubPage.RIGHT_PAGE),
    ]


def test_a_detected_spread_is_written_as_its_two_halves(
    spread_project: Project, tmp_path: Path
) -> None:
    stages = StageSequence()
    events: list[BatchEvent] = []

    result = run_batch(
        stages,
        spread_project.get_pages(),
        tmp_path / "out",
        max_workers=1,
        on_progress=events.append,
        page_lister=ProjectPageLister(spread_project, stages),
    )

    assert sorted(path.name for path in result.written.values()) == [
        "spread_1L.tif",
        "spread_2R.tif",
    ]
    assert [e.pages for e in events if isinstance(e, PagesListed)] == [
        tuple(_halves(spread_project))
    ]


@pytest.mark.slow
def test_without_a_page_lister_the_spread_stays_one_page(
    spread_project: Project, tmp_path: Path
) -> None:
    result = run_batch(
        StageSequence(), spread_project.get_pages(), tmp_path / "out", max_workers=1
    )

    assert [path.name for path in result.written.values()] == ["spread.tif"]


@pytest.mark.slow
def test_a_batch_to_page_split_lists_no_new_pages(
    spread_project: Project, tmp_path: Path
) -> None:
    stages = StageSequence()
    events: list[BatchEvent] = []

    result = run_batch(
        stages,
        spread_project.get_pages(),
        tmp_path / "out",
        max_workers=1,
        on_progress=events.append,
        end_stage=FilterStage.PAGE_SPLIT,
        page_lister=ProjectPageLister(spread_project, stages),
    )

    assert result.detected == spread_project.get_pages()
    assert not any(isinstance(event, PagesListed) for event in events)


@pytest.mark.slow
def test_an_unreadable_two_page_image_fails_both_of_its_pages(
    spread_project: Project, tmp_path: Path
) -> None:
    spread_project.images[0].num_sub_pages = 2
    spread_project.images[0].id.file_path.write_bytes(b"not an image")
    stages = StageSequence()
    events: list[BatchEvent] = []

    result = run_batch(
        stages,
        spread_project.get_pages(),
        tmp_path / "out",
        max_workers=1,
        page_lister=ProjectPageLister(spread_project, stages),
        on_progress=events.append,
    )

    failures = [event.page for event in events if isinstance(event, PageFailed)]
    assert sorted(failures) == sorted(_halves(spread_project))
    assert sorted(result.failed) == sorted(_halves(spread_project))
    assert result.written == {}


def test_reached_images_name_each_image_once_measured_first(
    spread_project: Project,
) -> None:
    left, right = _halves(spread_project)
    other = PageId(image_id=ImageId(file_path=Path("other.png")))
    result = BatchResult(detected=[left, right], failed={other: "unreadable"})

    assert result.reached_images() == [left.image_id, other.image_id]


@pytest.mark.slow
def test_a_stale_whole_spread_output_is_deleted_and_logged(
    spread_project: Project, tmp_path: Path, log_messages: list[str]
) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "spread.tif").write_bytes(b"stale")
    stages = StageSequence()

    result = run_batch(
        stages,
        spread_project.get_pages(),
        out_dir,
        max_workers=1,
        page_lister=ProjectPageLister(spread_project, stages),
    )

    assert result.replaced == spread_project.get_pages()
    assert sorted(path.name for path in out_dir.iterdir()) == [
        "spread_1L.tif",
        "spread_2R.tif",
    ]
    assert [line for line in log_messages if line.startswith("deleted")] == [
        f"deleted {out_dir / 'spread.tif'}: Page Split replaced its page"
    ]


@pytest.mark.slow
def test_a_source_named_like_the_replaced_output_is_never_deleted(
    spread_project: Project,
) -> None:
    source = spread_project.images[0].id.file_path
    stages = StageSequence()

    run_batch(
        stages,
        spread_project.get_pages(),
        source.parent,
        max_workers=1,
        page_lister=ProjectPageLister(spread_project, stages),
    )

    assert source.is_file()
    assert (source.parent / "spread_1L.tif").is_file()


@pytest.fixture
def split_pass_images(monkeypatch: pytest.MonkeyPatch) -> list[list[ImageId]]:
    """Record the images each batch sends through the Page Split pass."""
    sent: list[list[ImageId]] = []
    run_pool = batch_module.run_pool

    def spy(function: Any, jobs: Any, *args: Any, **kwargs: Any) -> Any:
        if function is batch_module._split_and_detect_image:
            sent.append([job.page.image_id for job in jobs])
        return run_pool(function, jobs, *args, **kwargs)

    monkeypatch.setattr(batch_module, "run_pool", spy)
    return sent


def _run(project: Project, stages: StageSequence, out_dir: Path) -> None:
    run_batch(
        stages,
        project.get_pages(),
        out_dir,
        max_workers=1,
        page_lister=ProjectPageLister(project, stages),
    )


@pytest.mark.slow
def test_a_rerun_decodes_no_scan_for_page_split_when_every_split_is_stored(
    spread_project: Project, tmp_path: Path, split_pass_images: list[list[ImageId]]
) -> None:
    stages = StageSequence()
    _run(spread_project, stages, tmp_path / "out")
    spread_project.images[0].num_sub_pages = 2

    _run(spread_project, stages, tmp_path / "out")

    assert split_pass_images == [[spread_project.images[0].id], []]


@pytest.mark.slow
def test_a_scan_whose_split_changed_since_it_was_stored_goes_through_the_pass(
    spread_project: Project, tmp_path: Path, split_pass_images: list[list[ImageId]]
) -> None:
    stages = StageSequence()
    _run(spread_project, stages, tmp_path / "out")
    spread_project.images[0].num_sub_pages = 2
    stages.page_split_filter.set_layout_type(
        PageId(image_id=spread_project.images[0].id), LayoutType.SINGLE_PAGE_UNCUT
    )

    _run(spread_project, stages, tmp_path / "out")

    image_id = spread_project.images[0].id
    assert split_pass_images == [[image_id], [image_id]]
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["spread.tif"]


@pytest.mark.slow
def test_a_same_named_source_that_fails_page_split_keeps_the_labels_of_the_others(
    spread_project: Project, tmp_path: Path
) -> None:
    unreadable = tmp_path / "earlier" / "spread.tif"
    unreadable.parent.mkdir()
    unreadable.write_bytes(b"not an image")
    spread_project.images.insert(
        0,
        spread_project.images[0].model_copy(
            update={"id": ImageId(file_path=unreadable)}
        ),
    )
    stages = StageSequence()

    result = run_batch(
        stages,
        spread_project.get_pages(),
        tmp_path / "out",
        max_workers=1,
        page_lister=ProjectPageLister(spread_project, stages),
    )

    assert sorted(path.name for path in result.written.values()) == [
        "spread(1)_1L.tif",
        "spread(1)_2R.tif",
    ]


def _measure(
    project: Project,
    stages: StageSequence,
    pages: list[PageId] | None = None,
    end_stage: FilterStage = FilterStage.SELECT_CONTENT,
    **options: Any,
) -> BatchResult:
    """Run a batch that writes nothing on a thread of this process.

    ``pages`` run without a page lister, so they are detected as they are given.
    """
    with ThreadPoolExecutor(1) as pool:
        return run_batch(
            stages,
            pages or project.get_pages(),
            Path("unused"),
            max_workers=1,
            executor=pool,  # type: ignore[arg-type]
            end_stage=end_stage,
            page_lister=None if pages else ProjectPageLister(project, stages),
            **options,
        )


@pytest.mark.parametrize("degrees", [0, 180])
def test_a_spread_decoded_once_measures_as_when_each_step_decodes_it(
    spread_project, monkeypatch, degrees
):
    halves = _halves(spread_project)
    together, apart = StageSequence(), StageSequence()
    for stages in (together, apart):
        stages.fix_orientation_filter.set_rotation(
            halves[0].image_id, OrthogonalRotation(degrees=degrees)
        )
    decoded = []
    load_page = batch_module.load_page
    monkeypatch.setattr(
        batch_module,
        "load_page",
        lambda *args, **kwargs: decoded.append(1) or load_page(*args, **kwargs),
    )

    result = _measure(spread_project, together)

    assert len(decoded) == 1
    assert result.detected == halves
    _measure(spread_project, apart, spread_project.get_pages(), FilterStage.PAGE_SPLIT)
    _measure(spread_project, apart, halves)
    assert collect_stage_params(together, halves) == collect_stage_params(apart, halves)


@pytest.mark.parametrize("degrees", [90, 180, 270])
def test_a_scan_is_turned_as_fix_orientation_turns_it(degrees):
    scan = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)

    gray = batch_module._turned_gray(lambda: scan, degrees)

    np.testing.assert_array_equal(
        gray, rotate_orthogonal(bgr_to_gray(scan), degrees), strict=True
    )


def test_a_half_that_cannot_be_measured_fails_alone(spread_project, monkeypatch):
    left, right = _halves(spread_project)
    detect = batch_module.detect_geometry

    def failing(image: Any, page: PageId, *args: Any, **kwargs: Any) -> None:
        if page == left:
            raise ValueError("no such angle")
        detect(image, page, *args, **kwargs)

    monkeypatch.setattr(batch_module, "detect_geometry", failing)

    result = _measure(spread_project, StageSequence())

    assert result.failed == {left: "ValueError: no such angle"}
    assert result.detected == [right]


def test_a_half_measured_at_the_second_attempt_leaves_a_warning(
    spread_project, monkeypatch, log_records
):
    left, right = _halves(spread_project)
    detect = batch_module.detect_geometry
    failures = [ValueError("no such angle")]

    def failing_once(image: Any, page: PageId, *args: Any, **kwargs: Any) -> None:
        if page == left and failures:
            raise failures.pop()
        detect(image, page, *args, **kwargs)

    monkeypatch.setattr(batch_module, "detect_geometry", failing_once)

    result = _measure(spread_project, StageSequence())

    assert result.failed == {}
    assert result.detected == [right, left]
    [warning] = [line for line in log_records if line["level"] == "WARNING"]
    assert "ValueError: no such angle" in warning["message"]


def test_a_removed_half_stays_out_and_the_other_keeps_its_settings(spread_project):
    """Both halves are in the layout, but the project lists only the left one."""
    left, right = _halves(spread_project)
    spread_project.images[0].right_half_removed = True
    stages = StageSequence()
    settings = stages.select_content_filter.settings
    box = ContentBox(x=20, y=20, width=30, height=40)
    manual = ContentDetectionMode.MANUAL
    settings.set_params(left, Params(content_box=box, content_detection_mode=manual))

    result = _measure(spread_project, stages)

    assert result.detected == [left]
    assert settings.get_params(left).content_box == box
    assert not settings.is_params_set(right)


def test_a_split_of_a_size_the_project_does_not_know_leaves_no_halves(spread_project):
    """The project keeps such a scan as one page, whatever the worker found."""
    spread_project.images[0].metadata.width += 10
    stages = StageSequence()

    result = _measure(spread_project, stages)

    assert result.detected == spread_project.get_pages()
    assert not any(
        stages.deskew_filter.settings.is_params_set(half)
        for half in _halves(spread_project)
    )


def test_cancelling_after_the_first_scan_leaves_the_second_unsplit(spread_project):
    first = spread_project.images[0]
    copy = first.id.file_path.with_name("second.tif")
    shutil.copy(first.id.file_path, copy)
    spread_project.add_image(ImageId(file_path=copy), first.metadata)
    second = PageId(image_id=ImageId(file_path=copy))
    cancel = Event()
    events = []

    def stop_once_measured(event: BatchEvent) -> None:
        events.append(event)
        if isinstance(event, PageDetected):
            cancel.set()

    result = _measure(
        spread_project, StageSequence(), cancel=cancel, on_progress=stop_once_measured
    )

    halves = _halves(spread_project)
    assert events[0] == PagesListed((*halves, second))
    assert [event.page for event in events[1:]] == result.detected == halves
    assert result.cancelled == [second]


@pytest.mark.slow
def test_a_half_outside_the_batch_does_not_size_the_page_its_scan_becomes(
    spread_project, tmp_path
):
    """Only the left half is in the batch, which finds that the scan is one page."""
    spread_project.images[0].num_sub_pages = 2
    left, right = _halves(spread_project)
    stages = StageSequence()
    stages.page_split_filter.set_layout_type(
        PageId(image_id=left.image_id), LayoutType.SINGLE_PAGE_UNCUT
    )
    layout = stages.page_layout_filter
    layout.set_params(
        right, LayoutParams(content_size_mm=ContentSize(width_mm=900, height_mm=10))
    )

    result = run_batch(
        stages,
        [left],
        tmp_path / "out",
        max_workers=1,
        page_lister=ProjectPageLister(spread_project, stages),
    )

    [(page, path)] = result.written.items()
    output = read_image_metadata(ImageId(file_path=path))
    width_mm = output.width / output.dpi.horizontal * 25.4
    assert width_mm == pytest.approx(layout.get_params(page).hard_width_mm(), abs=0.1)
