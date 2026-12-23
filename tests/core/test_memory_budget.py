"""Memory a page takes through the pipeline, and how many pages a batch runs at once."""

import tracemalloc
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from scantailor.core import batch, pipeline
from scantailor.core.batch import (
    COLOR_SEGMENTATION_BYTES_PER_PIXEL,
    DEWARPED_PAGE_BYTES_PER_PIXEL,
    PAGE_BYTES_PER_PIXEL,
    SCAN_BYTES_PER_PIXEL,
    WORKER_BASE_BYTES,
    PageLister,
    largest_page_bytes,
    memory_worker_limit,
)
from scantailor.core.image_io import write_image
from scantailor.core.models import Dpi, ImageId, Margins, PageId, SubPage
from scantailor.core.page_source import load_page
from scantailor.core.pipeline import PipelineOptions, process_page
from scantailor.core.settings import BlackOnWhiteDetection
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.output.binarization import BinarizationMethod
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.output.despeckle import DespeckleLevel
from scantailor.filters.output.dewarping_options import DewarpingMode
from scantailor.filters.page_layout.alignment import Alignment
from scantailor.filters.page_layout.params import ContentSize
from scantailor.filters.page_split.layout_type import LayoutType
from scantailor.filters.select_content import content_finder

_SLACK = 64 << 10
_GIB = 1 << 30


def _book_page(
    height: int, width: int, *, to_the_edges: bool = False
) -> NDArray[np.uint8]:
    """Lines of text over tinted paper, a photograph and scattered specks.

    Args:
        height (int): Page height in pixels.
        width (int): Page width in pixels.
        to_the_edges (bool): Fill the sheet with text, where the page
            otherwise keeps white margins and an empty lower half.

    Returns:
        NDArray[np.uint8]: BGR page.
    """
    rng = np.random.default_rng(3)
    page = np.full((height, width, 3), (232, 238, 241), dtype=np.uint8)
    if to_the_edges:
        tops = range(height // 60, height, height // 70)
        text = "The quick brown fox jumps over the lazy dog 0123456789 " * 3
        left, scale, thickness = width // 450, width / 2000, max(1, width // 900)
    else:
        tops = range(height // 12, height * 11 // 20, height // 40)
        text = "The quick brown fox jumps."
        left, scale, thickness = width // 10, width / 1500, max(1, width // 600)
    for top in tops:
        cv2.putText(
            page,
            text,
            (left, top),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (40, 35, 30),
            thickness,
        )
    top, left = height * 3 // 5, width // 6
    picture = (height // 4, width * 2 // 3, 3)
    page[top : top + picture[0], left : left + picture[1]] = rng.integers(
        30, 230, picture, dtype=np.uint8
    )
    specks = height * width // 4000
    page[rng.integers(0, height, specks), rng.integers(0, width, specks)] = 0
    return page


def _page_id(name: str = "budget.tif") -> PageId:
    return PageId(image_id=ImageId(file_path=Path(name)), sub_page=SubPage.SINGLE_PAGE)


def _stages(
    page: PageId,
    mode: ColorMode,
    despeckle: DespeckleLevel = DespeckleLevel.CAUTIOUS,
    dewarping: DewarpingMode = DewarpingMode.OFF,
    method: BinarizationMethod = BinarizationMethod.OTSU,
    wiener_coef: float = 0.0,
    color_segmentation: bool = False,
) -> StageSequence:
    stages = StageSequence()
    output = stages.output_filter
    params = output.get_params(page)
    segmenter = params.binarization.color_segmenter.model_copy(
        update={"enabled": color_segmentation}
    )
    output.set_params(
        page,
        params.model_copy(
            update={
                "color_mode": mode,
                "despeckle_level": despeckle,
                "output_dpi": Dpi.uniform(300),
                "dewarping": params.dewarping.model_copy(update={"mode": dewarping}),
                "binarization": params.binarization.model_copy(
                    update={"method": method, "color_segmenter": segmenter}
                ),
                "color_common": params.color_common.model_copy(
                    update={"wiener_coef": wiener_coef}
                ),
            }
        ),
    )
    return stages


def _load_and_render_peak(page: PageId, stages: StageSequence) -> int:
    """Bytes a worker allocates at most to load a page and render it."""
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        loaded = load_page(page.image_id)
        options = PipelineOptions(dpi=float(loaded.resolution().horizontal))
        process_page(loaded.pixels, page, stages, options)
        return tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()


@pytest.fixture
def warm_pipeline(one_opencv_thread: None) -> None:
    """Render a small page first: a process's first render keeps a few megabytes."""
    page = _page_id("warm.tif")
    stages = _stages(page, ColorMode.MIXED)
    process_page(_book_page(240, 180), page, stages, PipelineOptions(dpi=300.0))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("mode", "settings"),
    [
        pytest.param(ColorMode.BLACK_AND_WHITE, {}, id="bw"),
        pytest.param(
            ColorMode.BLACK_AND_WHITE,
            {"despeckle": DespeckleLevel.AGGRESSIVE},
            id="bw-aggressive-despeckle",
        ),
        # Window thresholds from a window mean and deviation, Fox from the
        # mean alone; the other local methods take one of these two routes.
        pytest.param(
            ColorMode.BLACK_AND_WHITE,
            {"method": BinarizationMethod.WINDOW},
            id="bw-window",
        ),
        pytest.param(
            ColorMode.BLACK_AND_WHITE, {"method": BinarizationMethod.FOX}, id="bw-fox"
        ),
        pytest.param(
            ColorMode.BLACK_AND_WHITE,
            {"color_segmentation": True},
            id="bw-colour-segmentation",
        ),
        pytest.param(
            ColorMode.MIXED,
            {"color_segmentation": True, "dewarping": DewarpingMode.AUTO},
            id="mixed-colour-segmentation-dewarped",
        ),
        # Colour output skips despeckling, so one level covers it.
        pytest.param(
            ColorMode.COLOR_GRAYSCALE, {"wiener_coef": 0.5}, id="colour-wiener"
        ),
        pytest.param(
            ColorMode.COLOR_GRAYSCALE,
            {"dewarping": DewarpingMode.AUTO},
            id="colour-dewarped",
        ),
    ],
)
def test_a_page_through_every_stage_stays_within_its_price(
    warm_pipeline, tmp_path, mode, settings
):
    source = tmp_path / "budget.tif"
    write_image(source, _book_page(2400, 1800, to_the_edges=True), Dpi.uniform(300))
    page = _page_id(str(source))
    stages = _stages(page, mode, **settings)
    price = largest_page_bytes(stages, [page])

    peak = _load_and_render_peak(page, stages)

    assert peak <= price + _SLACK


@pytest.mark.slow
def test_a_page_upscaled_to_its_output_resolution_stays_within_its_price(
    warm_pipeline, tmp_path
):
    height, width = 1200, 900
    source = tmp_path / "budget.tif"
    write_image(source, _book_page(height, width), Dpi.uniform(150))
    page = _page_id(str(source))
    stages = _stages(page, ColorMode.MIXED, DespeckleLevel.CAUTIOUS)
    price = largest_page_bytes(stages, [page])

    peak = _load_and_render_peak(page, stages)

    assert peak <= price + _SLACK


def _select_content_peak(
    image: NDArray[np.uint8], dpi: float, monkeypatch: pytest.MonkeyPatch
) -> int:
    """Bytes Select Content allocates at most beyond what it starts with.

    The page is left uncut, because Page Split may cut a scan differently at
    each resolution and Select Content sees only the part that is kept.
    """
    page = _page_id()
    stages = StageSequence()
    stages.page_split_filter.set_layout_type(page, LayoutType.SINGLE_PAGE_UNCUT)
    peaks: dict[FilterStage, int] = {}
    process_stage = pipeline._process_stage

    def measured(state, page_id, sequence, stage, options, detect):
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        result = process_stage(state, page_id, sequence, stage, options, detect)
        peaks[stage] = tracemalloc.get_traced_memory()[1] - before
        return result

    monkeypatch.setattr(pipeline, "_process_stage", measured)
    content_finder._CONTENT_MEMO.clear()
    tracemalloc.start()
    try:
        process_page(
            image,
            page,
            stages,
            PipelineOptions(
                dpi=dpi, end_stage=FilterStage.SELECT_CONTENT, render_image=False
            ),
        )
    finally:
        tracemalloc.stop()
    return peaks[FilterStage.SELECT_CONTENT]


@pytest.mark.slow
@pytest.mark.parametrize("black_on_white", [True, False])
def test_select_content_needs_no_more_memory_at_600_dpi_than_at_150_dpi(
    warm_pipeline: None, monkeypatch: pytest.MonkeyPatch, black_on_white: bool
) -> None:
    """Select Content detects at 150 dpi, so a finer scan must not cost it more."""
    height, width = 4000, 2800
    page = _book_page(height, width)
    monkeypatch.setattr(
        pipeline._PageState, "is_black_on_white", lambda self, dbg=None: black_on_white
    )
    at_150_dpi = cv2.resize(
        page, (width // 4, height // 4), interpolation=cv2.INTER_AREA
    )

    at_600 = _select_content_peak(page, 600.0, monkeypatch)
    at_150 = _select_content_peak(at_150_dpi, 150.0, monkeypatch)

    assert at_600 <= at_150 + _SLACK
    bytes_per_pixel = 21.6 if black_on_white else 25.9
    assert at_150 <= bytes_per_pixel * at_150_dpi.shape[0] * at_150_dpi.shape[1]


def _detection_view_peak(
    page: NDArray[np.uint8], black_on_white: bool, monkeypatch: pytest.MonkeyPatch
) -> int:
    """Bytes building the 150 dpi detection view of a 600 dpi page allocates at most.

    The gray is converted beforehand, as the stages before Select Content do.
    """
    state = pipeline._PageState(page, 600.0)
    monkeypatch.setattr(state, "is_black_on_white", lambda dbg=None: black_on_white)
    assert state.source_gray.shape == page.shape[:2]
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        state.detection_view(BlackOnWhiteDetection(), dpi=150.0)
        return tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()


def test_a_light_on_dark_detection_view_costs_no_more_memory_than_a_dark_on_light_one(
    one_opencv_thread: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The inverted view is filtered from the gray itself, not an inverted copy."""
    page = _book_page(2000, 1400)

    dark_on_light = _detection_view_peak(page, True, monkeypatch)
    light_on_dark = _detection_view_peak(255 - page, False, monkeypatch)

    assert light_on_dark <= dark_on_light + _SLACK


class TestMemoryWorkerLimit:
    @pytest.fixture
    def machine(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, int | None]:
        """Stand in for the machine's RAM and this process's resident memory."""
        memory: dict[str, int | None] = {"ram": 16 * _GIB, "rss": _GIB // 2}
        monkeypatch.setattr(batch, "total_ram_bytes", lambda: memory["ram"])
        monkeypatch.setattr(batch, "process_rss_bytes", lambda: memory["rss"])
        return memory

    def test_pages_that_fit_in_three_quarters_of_ram_run_at_once(
        self, machine: dict[str, int | None]
    ) -> None:
        page_bytes = _GIB

        limit = memory_worker_limit(32, page_bytes)

        expected = int((0.75 * 16 * _GIB - _GIB // 2) // (WORKER_BASE_BYTES + _GIB))
        assert limit == expected == 10

    def test_the_cpu_count_caps_the_limit_when_memory_is_plenty(
        self, machine: dict[str, int | None]
    ) -> None:
        machine["ram"] = 1024 * _GIB

        assert memory_worker_limit(8, _GIB) == 8

    def test_one_page_runs_even_when_none_fits(
        self, machine: dict[str, int | None]
    ) -> None:
        machine["ram"] = _GIB

        assert memory_worker_limit(8, 4 * _GIB) == 1

    def test_without_a_reading_of_the_ram_every_worker_runs(
        self, machine: dict[str, int | None]
    ) -> None:
        machine["ram"] = None

        assert memory_worker_limit(6, 100 * _GIB) == 6

    def test_an_unknown_resident_size_counts_as_nothing(
        self, machine: dict[str, int | None]
    ) -> None:
        machine["rss"] = None

        limit = memory_worker_limit(32, _GIB)

        assert limit == int(0.75 * 16 * _GIB // (WORKER_BASE_BYTES + _GIB))


def _without_margins(stages: StageSequence, page: PageId) -> None:
    """Make the page's sheet its source, so only its pixels are priced."""
    layout = stages.page_layout_filter
    layout.set_params(page, layout.get_params(page).with_margins(Margins()))


class TestLargestPageBytes:
    def test_the_largest_page_is_priced_by_its_pixels_and_mode(
        self, tmp_path: Path
    ) -> None:
        small, large = tmp_path / "small.tif", tmp_path / "large.tif"
        write_image(small, np.zeros((100, 80), np.uint8), Dpi.uniform(300))
        write_image(large, np.zeros((300, 200), np.uint8), Dpi.uniform(300))
        pages = [_page_id(str(small)), _page_id(str(large))]
        stages = StageSequence()
        for page in pages:
            stages.output_filter.set_params(
                page,
                stages.output_filter.get_params(page).model_copy(
                    update={
                        "color_mode": ColorMode.MIXED,
                        "output_dpi": Dpi.uniform(300),
                    }
                ),
            )
            _without_margins(stages, page)

        priced = largest_page_bytes(stages, pages)

        per_pixel = PAGE_BYTES_PER_PIXEL[ColorMode.MIXED] + SCAN_BYTES_PER_PIXEL
        assert priced == int(per_pixel * 300 * 200)

    @pytest.mark.parametrize(
        ("file_dpi", "override", "default_dpi", "upscale"),
        [
            (150, None, 300.0, 16),
            (600, None, 300.0, 1),
            (1200, None, 300.0, 1),
            (600, Dpi.uniform(200), 300.0, 9),
            (0, None, 100.0, 36),
            (Dpi(horizontal=300, vertical=150), None, 300.0, 8),
        ],
    )
    def test_a_page_is_priced_at_the_finer_of_its_scan_and_output_resolutions(
        self,
        tmp_path: Path,
        file_dpi: int | Dpi,
        override: Dpi | None,
        default_dpi: float,
        upscale: int,
    ) -> None:
        source = tmp_path / "page.tif"
        dpi = file_dpi if isinstance(file_dpi, Dpi) else Dpi.uniform(file_dpi)
        write_image(source, np.zeros((30, 20), np.uint8), dpi)
        page = _page_id(str(source))
        stages = _stages(page, ColorMode.BLACK_AND_WHITE, DespeckleLevel.CAUTIOUS)
        _without_margins(stages, page)
        overrides = {} if override is None else {page.image_id: override}
        stages.output_filter.set_params(
            page,
            stages.output_filter.get_params(page).model_copy(
                update={"output_dpi": Dpi.uniform(600)}
            ),
        )

        priced = largest_page_bytes(stages, [page], default_dpi, overrides)

        bytes_per_pixel = PAGE_BYTES_PER_PIXEL[ColorMode.BLACK_AND_WHITE]
        scan = SCAN_BYTES_PER_PIXEL * 30 * 20
        assert priced == pytest.approx(
            bytes_per_pixel * 30 * 20 * upscale + scan, abs=1
        )

    def test_a_page_is_priced_with_the_margins_of_its_sheet(self, tmp_path):
        source = tmp_path / "page.tif"
        write_image(source, np.zeros((300, 200), np.uint8), Dpi.uniform(254))
        page = _page_id(str(source))
        stages = _stages(page, ColorMode.BLACK_AND_WHITE)
        layout = stages.page_layout_filter
        margins = Margins(left=1.0, right=2.0, top=3.0, bottom=4.0)
        layout.set_params(page, layout.get_params(page).with_margins(margins))
        stages.output_filter.set_params(
            page,
            stages.output_filter.get_params(page).model_copy(
                update={"output_dpi": Dpi.uniform(254)}
            ),
        )

        priced = largest_page_bytes(stages, [page])

        # 254 dpi is 10 dots a millimetre.
        bytes_per_pixel = PAGE_BYTES_PER_PIXEL[ColorMode.BLACK_AND_WHITE]
        scan = SCAN_BYTES_PER_PIXEL * 200 * 300
        sheet = bytes_per_pixel * (200 + 30) * (300 + 70)
        assert priced == pytest.approx(sheet + scan, abs=1)

    def test_a_turned_page_widens_the_shared_sheet_by_its_turned_side(self, tmp_path):
        upright, turned = tmp_path / "upright.tif", tmp_path / "turned.tif"
        for source in (upright, turned):
            write_image(source, np.zeros((300, 200), np.uint8), Dpi.uniform(300))
        pages = [_page_id(str(upright)), _page_id(str(turned))]
        stages = StageSequence()
        for page in pages:
            stages.output_filter.set_params(
                page,
                stages.output_filter.get_params(page).model_copy(
                    update={"output_dpi": Dpi.uniform(300)}
                ),
            )
            _without_margins(stages, page)
        stages.fix_orientation_filter.rotate_clockwise(pages[1].image_id)

        priced = largest_page_bytes(stages, pages)

        bytes_per_pixel = PAGE_BYTES_PER_PIXEL[ColorMode.BLACK_AND_WHITE]
        scan = SCAN_BYTES_PER_PIXEL * 200 * 300
        assert priced == pytest.approx(bytes_per_pixel * 300 * 300 + scan, abs=1)

    def test_aligned_pages_share_one_sheet_each_at_its_own_resolution(self, tmp_path):
        """A narrow page rendered finer than the widest costs the most."""
        wide, tall = tmp_path / "wide.tif", tmp_path / "tall.tif"
        write_image(wide, np.zeros((100, 400), np.uint8), Dpi.uniform(300))
        write_image(tall, np.zeros((500, 100), np.uint8), Dpi.uniform(300))
        pages = [_page_id(str(wide)), _page_id(str(tall))]
        stages = StageSequence()
        for page, output_dpi in zip(pages, (300, 600), strict=True):
            stages.output_filter.set_params(
                page,
                stages.output_filter.get_params(page).model_copy(
                    update={"output_dpi": Dpi.uniform(output_dpi)}
                ),
            )
            _without_margins(stages, page)

        priced = largest_page_bytes(stages, pages)

        bytes_per_pixel = PAGE_BYTES_PER_PIXEL[ColorMode.BLACK_AND_WHITE]
        sheet_pixels_at_600_dpi = 400 * 500 * 4
        scan = SCAN_BYTES_PER_PIXEL * 500 * 100
        assert priced == pytest.approx(
            bytes_per_pixel * sheet_pixels_at_600_dpi + scan, abs=1
        )

    def test_a_page_grows_to_a_stored_larger_sheet_only_while_it_is_aligned(
        self, tmp_path
    ):
        source = tmp_path / "page.tif"
        write_image(source, np.zeros((300, 200), np.uint8), Dpi.uniform(254))
        page, other = _page_id(str(source)), _page_id("not-in-the-batch.tif")
        stages = _stages(page, ColorMode.BLACK_AND_WHITE)
        stages.output_filter.set_params(
            page,
            stages.output_filter.get_params(page).model_copy(
                update={"output_dpi": Dpi.uniform(254)}
            ),
        )
        _without_margins(stages, page)
        layout = stages.page_layout_filter
        layout.set_params(
            other,
            layout.get_params(other)
            .with_margins(Margins())
            .model_copy(
                update={"content_size_mm": ContentSize(width_mm=50, height_mm=60)}
            ),
        )
        bytes_per_pixel = PAGE_BYTES_PER_PIXEL[ColorMode.BLACK_AND_WHITE]
        scan = SCAN_BYTES_PER_PIXEL * 200 * 300

        aligned = largest_page_bytes(stages, [page])
        layout.set_params(
            page,
            layout.get_params(page).with_alignment(Alignment.independent()),
        )
        alone = largest_page_bytes(stages, [page])

        # 254 dpi is 10 dots a millimetre.
        assert aligned == pytest.approx(bytes_per_pixel * 500 * 600 + scan, abs=1)
        assert alone == pytest.approx(bytes_per_pixel * 200 * 300 + scan, abs=1)

    @pytest.mark.parametrize(
        ("mode", "settings", "bytes_per_pixel"),
        [
            (
                ColorMode.BLACK_AND_WHITE,
                {"color_segmentation": True},
                PAGE_BYTES_PER_PIXEL[ColorMode.BLACK_AND_WHITE]
                + COLOR_SEGMENTATION_BYTES_PER_PIXEL,
            ),
            (
                ColorMode.COLOR_GRAYSCALE,
                {"color_segmentation": True},
                PAGE_BYTES_PER_PIXEL[ColorMode.COLOR_GRAYSCALE],
            ),
            (
                ColorMode.COLOR_GRAYSCALE,
                {"dewarping": DewarpingMode.AUTO},
                DEWARPED_PAGE_BYTES_PER_PIXEL,
            ),
        ],
        ids=["segmentation adds", "not without ink", "dewarping raises colour"],
    )
    def test_a_page_is_priced_by_its_colour_segmentation_and_dewarping(
        self, tmp_path, mode, settings, bytes_per_pixel
    ):
        source = tmp_path / "page.tif"
        write_image(source, np.zeros((300, 200), np.uint8), Dpi.uniform(300))
        page = _page_id(str(source))
        stages = _stages(page, mode, **settings)
        _without_margins(stages, page)

        priced = largest_page_bytes(stages, [page])

        assert priced == int((bytes_per_pixel + SCAN_BYTES_PER_PIXEL) * 300 * 200)

    def test_a_missing_file_is_priced_at_nothing(self, tmp_path: Path) -> None:
        assert largest_page_bytes(StageSequence(), [_page_id(str(tmp_path / "x"))]) == 0


def test_a_batch_runs_no_more_pages_at_once_than_fit_in_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[int] = []

    def fake_render(*args: object) -> None:
        running_limit = args[7]
        asked.append(running_limit())

    monkeypatch.setattr(batch, "memory_worker_limit", lambda workers, page: 2)
    monkeypatch.setattr(batch, "_detect_geometry", lambda *args: list(args[1]))
    monkeypatch.setattr(batch, "_render_ready_pages", fake_render)
    monkeypatch.setattr(batch, "spawn_pool", _NoPool)

    batch.run_batch(
        StageSequence(),
        [_page_id()],
        Path("unused"),
        max_workers=8,
        worker_limit=lambda: 6,
    )

    assert asked == [2]


def test_a_batch_reprices_its_pages_after_page_split_lists_new_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    single = _page_id()
    halves = [
        PageId(image_id=single.image_id, sub_page=SubPage.LEFT_PAGE),
        PageId(image_id=single.image_id, sub_page=SubPage.RIGHT_PAGE),
    ]
    asked: list[int] = []

    def fake_render(*args: object) -> None:
        running_limit = args[7]
        asked.append(running_limit())

    monkeypatch.setattr(
        batch, "largest_page_bytes", lambda stages, pages, *args: len(pages)
    )
    monkeypatch.setattr(batch, "memory_worker_limit", lambda workers, page: page)
    monkeypatch.setattr(batch, "_split_images", lambda *args: halves)
    monkeypatch.setattr(batch, "_detect_geometry", lambda *args: list(args[1]))
    monkeypatch.setattr(batch, "_render_ready_pages", fake_render)
    monkeypatch.setattr(batch, "spawn_pool", _NoPool)

    batch.run_batch(
        StageSequence(),
        [single],
        Path("unused"),
        max_workers=8,
        page_lister=cast(PageLister, object()),
    )

    assert asked == [2]


class _NoPool:
    def __init__(self, *args: object) -> None:
        pass

    def __enter__(self) -> _NoPool:
        return self

    def __exit__(self, *args: object) -> None:
        return None
