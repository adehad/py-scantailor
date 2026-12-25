"""A scan handed over to the pipeline is freed once Output has its view."""

import uuid
import weakref
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from scantailor.core import batch, pipeline
from scantailor.core.batch import (
    _PageJob,
    _PhaseConfig,
    _render_page,
    apply_stage_params,
    collect_effective_stage_params,
    collect_stage_defaults,
    collect_stage_params,
)
from scantailor.core.image_io import write_image
from scantailor.core.models import Dpi, ImageId, PageId, SubPage
from scantailor.core.pipeline import (
    PipelineOptions,
    detect_geometry,
    hand_over,
    process_page,
)
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.output import generator
from scantailor.filters.output.dewarping_options import DewarpingMode
from scantailor.filters.page_split.filter import Filter as PageSplitFilter


def _text_page() -> NDArray[np.uint8]:
    """Lines of text on tinted paper, in colour."""
    page = np.full((600, 450, 3), (232, 238, 241), dtype=np.uint8)
    for top in range(60, 560, 34):
        cv2.putText(
            page,
            "The quick brown fox jumps.",
            (40, top),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (40, 35, 30),
            2,
        )
    return page


def _page_id(path: Path = Path("scan.tif")) -> PageId:
    return PageId(image_id=ImageId(file_path=path), sub_page=SubPage.SINGLE_PAGE)


def _stages(page: PageId, dewarping: DewarpingMode) -> StageSequence:
    stages = StageSequence()
    output = stages.output_filter
    params = output.get_params(page)
    output.set_params(
        page,
        params.model_copy(
            update={
                "output_dpi": Dpi.uniform(300),
                "dewarping": params.dewarping.model_copy(update={"mode": dewarping}),
            }
        ),
    )
    return stages


@pytest.mark.parametrize("dewarping", [DewarpingMode.OFF, DewarpingMode.AUTO])
def test_a_scan_handed_over_gives_the_same_page_and_is_then_refused(
    dewarping, monkeypatch
):
    """Automatic dewarping still reads the scan's gray after Output has its view."""
    page = _page_id()
    kept = process_page(
        _text_page(), page, _stages(page, dewarping), PipelineOptions(dpi=300.0)
    )
    states = []
    geometry_bytes = []
    drop = pipeline._PageState.drop_source

    def recording(state, keep_gray=False):
        if not states:
            geometry_bytes.append(len(state.geometry()))
        states.append(state)
        drop(state, keep_gray)

    monkeypatch.setattr(pipeline._PageState, "drop_source", recording)

    given = process_page(
        hand_over(_text_page()),
        page,
        _stages(page, dewarping),
        PipelineOptions(dpi=300.0),
    )

    np.testing.assert_array_equal(given.image, kept.image)
    assert given.metadata == kept.metadata
    state = states[-1]
    assert geometry_bytes[0] < 4096
    with pytest.raises(RuntimeError, match="freed"):
        _ = state.source
    with pytest.raises(RuntimeError, match="freed"):
        _ = state.source_gray


def test_a_batch_worker_frees_its_scan_before_output_works_on_the_page(
    tmp_path, monkeypatch
):
    source = tmp_path / "in" / "a.tif"
    source.parent.mkdir()
    write_image(source, _text_page(), Dpi.uniform(300))
    page = _page_id(source)
    stages = _stages(page, DewarpingMode.OFF)
    config = _PhaseConfig(
        token=uuid.uuid4().hex,
        settings=batch._pack_settings(
            collect_stage_defaults(stages),
            collect_effective_stage_params(stages, [page]),
        ),
        default_dpi=300,
    )
    scans = []
    load_page = batch.load_page

    def loading(*args, **kwargs):
        loaded = load_page(*args, **kwargs)
        scans.append(weakref.ref(loaded.pixels))
        return loaded

    alive_in_output = []
    generate_output = generator.generate_output

    def generating(*args, **kwargs):
        alive_in_output.append(scans[-1]() is not None)
        return generate_output(*args, **kwargs)

    monkeypatch.setattr(batch, "load_page", loading)
    monkeypatch.setattr(generator, "generate_output", generating)

    _render_page(_PageJob(page, config, tmp_path / "out" / "a.tif"))

    assert alive_in_output == [False]


def test_a_batch_worker_frees_its_scan_in_the_geometry_pass_once_it_has_the_gray(
    tmp_path, monkeypatch
):
    source = tmp_path / "a.tif"
    write_image(source, _text_page(), Dpi.uniform(300))
    page = _page_id(source)
    stages = _stages(page, DewarpingMode.OFF)
    config = _PhaseConfig(
        token=uuid.uuid4().hex,
        settings=batch._pack_settings(
            collect_stage_defaults(stages),
            batch._dump_entries(collect_stage_params(stages, [page])),
        ),
        default_dpi=300,
        end_stage=FilterStage.PAGE_LAYOUT,
    )
    scans = []
    load_page = batch.load_page

    def loading(*args, **kwargs):
        loaded = load_page(*args, **kwargs)
        scans.append(weakref.ref(loaded.pixels))
        return loaded

    alive_in_page_split = []
    settle = PageSplitFilter.settle

    def recording(*args, **kwargs):
        alive_in_page_split.append(scans[-1]() is not None)
        return settle(*args, **kwargs)

    monkeypatch.setattr(batch, "load_page", loading)
    monkeypatch.setattr(PageSplitFilter, "settle", recording)

    params, *_ = batch._detect_page(_PageJob(page, config))

    assert alive_in_page_split == [False]
    kept = _stages(page, DewarpingMode.OFF)
    scan = load_page(page.image_id, None, min_dpi=pipeline.DETECTION_DPI)
    options = PipelineOptions(dpi=scan.resolution(), end_stage=config.end_stage)
    detect_geometry(scan.pixels, page, kept, options, full_size=scan.full_size)
    apply_stage_params(stages, batch._load_entries(params))
    assert collect_effective_stage_params(
        stages, [page]
    ) == collect_effective_stage_params(kept, [page])


def test_a_scan_handed_over_is_still_there_to_render_a_stage_before_output():
    page = _page_id()
    options = PipelineOptions(dpi=300.0, end_stage=FilterStage.SELECT_CONTENT)
    kept = process_page(_text_page(), page, _stages(page, DewarpingMode.OFF), options)

    given = process_page(
        hand_over(_text_page()), page, _stages(page, DewarpingMode.OFF), options
    )

    assert np.array_equal(given.image, kept.image)


def test_a_scan_handed_over_still_reaches_output_in_a_run_that_does_not_render():
    page = _page_id()
    options = PipelineOptions(dpi=300.0, render_image=False)
    kept = process_page(_text_page(), page, _stages(page, DewarpingMode.OFF), options)

    given = process_page(
        hand_over(_text_page()), page, _stages(page, DewarpingMode.OFF), options
    )

    assert np.array_equal(given.image, kept.image)
