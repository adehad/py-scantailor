"""Memory a page takes through the pipeline, and how many pages a batch runs at once."""

import math
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from scantailor.core import batch, pipeline, worker_pool
from scantailor.core.batch import (
    COLOR_SEGMENTATION_BYTES_PER_SHEET_PIXEL,
    DETECTION_BYTES_PER_SCAN_PIXEL,
    DETECTION_BYTES_PER_WORKING_PIXEL,
    DEWARPED_OUTPUT_BYTES_PER_SHEET_PIXEL,
    KEPT_GRAY_BYTES_PER_SCAN_PIXEL,
    OUTPUT_BYTES_PER_SHEET_PIXEL,
    RESAMPLING_BYTES_PER_SCAN_PIXEL,
    RESAMPLING_BYTES_PER_SHEET_PIXEL,
    TRACED_SHEET_BYTES_PER_SHEET_PIXEL,
    TRACING_BYTES_PER_TRACED_PIXEL,
    PageLister,
    largest_page_bytes,
)
from scantailor.core.image_io import list_page_sources, write_image
from scantailor.core.models import Dpi, ImageId, Margins, PageId, SubPage
from scantailor.core.page_source import load_page
from scantailor.core.pipeline import (
    DETECTION_DPI,
    PipelineOptions,
    detect_geometry,
    hand_over,
    process_page,
)
from scantailor.core.settings import BlackOnWhiteDetection
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.core.worker_pool import WORKER_BASE_BYTES, memory_worker_limit
from scantailor.filters.fix_orientation.image_trim import ImageTrim
from scantailor.filters.output.binarization import BinarizationMethod
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.output.despeckle import DespeckleLevel
from scantailor.filters.output.dewarping_options import DewarpingMode
from scantailor.filters.page_layout.alignment import Alignment
from scantailor.filters.page_layout.params import ContentSize
from scantailor.filters.page_split.layout_type import LayoutType
from scantailor.filters.page_split.page_layout import PageLayout, PageLayoutType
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
        scan = hand_over(loaded.pixels)
        del loaded
        process_page(scan, page, stages, options)
        return tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()


def _load_and_detect_peak(page: PageId, stages: StageSequence) -> int:
    """Bytes a worker allocates at most in the geometry pass of a page."""
    content_finder._CONTENT_MEMO.clear()
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        loaded = load_page(page.image_id, min_dpi=DETECTION_DPI)
        options = PipelineOptions(dpi=float(loaded.resolution().horizontal))
        full_size = loaded.size
        scan = hand_over(loaded.pixels)
        del loaded
        detect_geometry(scan, page, stages, options, full_size=full_size)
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


def _halftone_page(height: int, width: int) -> NDArray[np.uint8]:
    """The book page under a field of dots, which Select Content has to sort out."""
    page = _book_page(height, width, to_the_edges=True)
    rows, columns = np.mgrid[0:height, 0:width]
    dots = (rows % 6 < 4) & (columns % 6 < 4)
    dots[: height // 8] = dots[-height // 8 :] = False
    page[dots] = (25, 25, 25)
    return page


@pytest.mark.slow
@pytest.mark.parametrize("scan_dpi", [150, 300, 600])
def test_what_python_allocates_in_both_passes_stays_within_the_price_of_a_fine_scan(
    warm_pipeline, tmp_path, scan_dpi
):
    """The sheet is small, so the scan's steps before Output set the price.

    The price is set from process memory, more than Python allocates, so this
    only catches a pass whose own arrays outgrow it.
    """
    source = tmp_path / "budget.tif"
    scale = scan_dpi / 300
    scan = _halftone_page(round(1800 * scale), round(1300 * scale))
    write_image(source, scan, Dpi.uniform(scan_dpi))
    del scan
    page = _page_id(str(source))
    stages = _stages(page, ColorMode.COLOR_GRAYSCALE)
    output = stages.output_filter
    output.set_params(
        page,
        output.get_params(page).model_copy(update={"output_dpi": Dpi.uniform(75)}),
    )
    price = largest_page_bytes(stages, [page])

    detecting = _load_and_detect_peak(page, stages)
    rendering = _load_and_render_peak(page, stages)

    assert detecting <= price + _SLACK
    assert rendering <= price + _SLACK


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
    height, width = 4800, 2800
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
    bytes_per_pixel = 21.6 if black_on_white else 25.1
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
        """Stand in for the machine's RAM and what this process and a worker hold."""
        memory: dict[str, int | None] = {
            "ram": 16 * _GIB,
            "free": 16 * _GIB,
            "rss": _GIB // 2,
            "worker": 0,
        }
        worker = SimpleNamespace(pid=77)
        monkeypatch.setattr(
            worker_pool.multiprocessing, "active_children", lambda: [worker]
        )
        monkeypatch.setattr(worker_pool, "total_ram_bytes", lambda: memory["ram"])
        monkeypatch.setattr(worker_pool, "available_ram_bytes", lambda: memory["free"])
        monkeypatch.setattr(
            worker_pool,
            "process_rss_bytes",
            lambda pid=None: memory["rss" if pid is None else "worker"],
        )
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
        machine["ram"] = machine["free"] = 1024 * _GIB

        assert memory_worker_limit(8, _GIB) == 8

    def test_memory_other_programs_hold_is_not_filled(self, machine):
        machine["free"] = 6 * _GIB

        limit = memory_worker_limit(32, _GIB)

        assert limit == int((6 - 1.6) * _GIB // (WORKER_BASE_BYTES + _GIB)) == 3

    def test_a_worker_counts_as_free_up_to_the_price_of_its_page(self, machine):
        machine["free"], machine["worker"] = 4 * _GIB, 4 * _GIB
        beside_it = int((4 - 1.6) * _GIB // (WORKER_BASE_BYTES + _GIB))

        assert memory_worker_limit(32, _GIB) == 1 + beside_it == 3

    def test_only_the_busiest_workers_count_as_free_for_the_pages(
        self, machine, monkeypatch
    ):
        idle, busy = [WORKER_BASE_BYTES] * 6, [WORKER_BASE_BYTES + _GIB] * 2
        held = dict(enumerate([*idle, *busy], start=1))
        children = [SimpleNamespace(pid=pid) for pid in held]
        monkeypatch.setattr(
            worker_pool.multiprocessing, "active_children", lambda: children
        )
        monkeypatch.setattr(
            worker_pool, "process_rss_bytes", lambda pid=None: held.get(pid)
        )
        room_for_one_more = int(1.5 * _GIB)
        machine["free"] = int(1.6 * _GIB) + room_for_one_more

        assert memory_worker_limit(8, _GIB) == len(busy) + 1

    @pytest.mark.parametrize("free", [0, None], ids=["none free", "unknown"])
    def test_one_page_runs_without_free_memory_and_an_unknown_amount_is_ignored(
        self, machine, free
    ):
        machine["free"] = free

        assert memory_worker_limit(32, _GIB) == (1 if free == 0 else 10)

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

        assert priced == int(OUTPUT_BYTES_PER_SHEET_PIXEL[ColorMode.MIXED] * 300 * 200)

    @pytest.mark.parametrize(
        ("file_dpi", "override", "default_dpi", "sheet_scale"),
        [
            (150, None, 300.0, 16),
            (600, None, 300.0, 1),
            (600, Dpi.uniform(200), 300.0, 9),
            (0, None, 100.0, 36),
            (Dpi(horizontal=300, vertical=150), None, 300.0, 8),
        ],
    )
    def test_a_page_is_priced_by_its_sheet_at_the_output_resolution(
        self,
        tmp_path: Path,
        file_dpi: int | Dpi,
        override: Dpi | None,
        default_dpi: float,
        sheet_scale: int,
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

        bytes_per_pixel = OUTPUT_BYTES_PER_SHEET_PIXEL[ColorMode.BLACK_AND_WHITE]
        assert priced == pytest.approx(bytes_per_pixel * 30 * 20 * sheet_scale, abs=1)

    @pytest.mark.parametrize(
        ("scan_dpi", "output_dpi", "bytes_per_scan_pixel"),
        [
            (
                300,
                100,
                DETECTION_BYTES_PER_SCAN_PIXEL + DETECTION_BYTES_PER_WORKING_PIXEL / 4,
            ),
            (
                100,
                50,
                DETECTION_BYTES_PER_SCAN_PIXEL
                + DETECTION_BYTES_PER_WORKING_PIXEL * 9 / 4,
            ),
            (
                Dpi(horizontal=300, vertical=600),
                100,
                DETECTION_BYTES_PER_SCAN_PIXEL + DETECTION_BYTES_PER_WORKING_PIXEL / 8,
            ),
            (
                600,
                400,
                RESAMPLING_BYTES_PER_SCAN_PIXEL
                + RESAMPLING_BYTES_PER_SHEET_PIXEL * 4 / 9,
            ),
        ],
        ids=[
            "detection works on a quarter of a 300 dpi scan's pixels",
            "detection resamples a 100 dpi scan up",
            "detection resamples each axis by its own resolution",
            "resampling into a sheet of four ninths the pixels",
        ],
    )
    def test_a_scan_far_finer_than_its_sheet_is_priced_by_what_takes_most_before_it(
        self, tmp_path, scan_dpi, output_dpi, bytes_per_scan_pixel
    ):
        source = tmp_path / "page.tif"
        dpi = scan_dpi if isinstance(scan_dpi, Dpi) else Dpi.uniform(scan_dpi)
        # The file says 1200 dpi, which the project's resolution overrides.
        Image.fromarray(np.zeros((300, 200, 3), np.uint8)).save(
            source, dpi=(1200, 1200), compression="tiff_lzw"
        )
        page = _page_id(str(source))
        stages = _stages(page, ColorMode.COLOR_GRAYSCALE)
        _without_margins(stages, page)
        output = stages.output_filter
        output.set_params(
            page,
            output.get_params(page).model_copy(
                update={"output_dpi": Dpi.uniform(output_dpi)}
            ),
        )

        priced = largest_page_bytes(stages, [page], dpi_overrides={page.image_id: dpi})

        assert priced == pytest.approx(bytes_per_scan_pixel * 300 * 200, abs=1)

    @pytest.mark.parametrize("suffix", [".tif", ".jp2"])
    def test_a_scan_shrunk_four_times_for_detection_is_priced_by_its_decoding(
        self, tmp_path, suffix
    ):
        source = tmp_path / f"page{suffix}"
        Image.fromarray(np.zeros((300, 200, 3), np.uint8)).save(source)
        page = _page_id(str(source))
        stages = _stages(page, ColorMode.COLOR_GRAYSCALE)
        _without_margins(stages, page)
        output = stages.output_filter
        output.set_params(
            page,
            output.get_params(page).model_copy(update={"output_dpi": Dpi.uniform(100)}),
        )

        priced = largest_page_bytes(
            stages, [page], dpi_overrides={page.image_id: Dpi.uniform(1200)}
        )

        (listed,) = list_page_sources(source)
        assert priced == math.ceil(listed.decoding_bytes)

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
        bytes_per_pixel = OUTPUT_BYTES_PER_SHEET_PIXEL[ColorMode.BLACK_AND_WHITE]
        sheet = bytes_per_pixel * (200 + 30) * (300 + 70)
        assert priced == pytest.approx(sheet, abs=1)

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

        bytes_per_pixel = OUTPUT_BYTES_PER_SHEET_PIXEL[ColorMode.BLACK_AND_WHITE]
        assert priced == pytest.approx(bytes_per_pixel * 300 * 300, abs=1)

    def test_a_half_is_priced_by_its_side_of_the_cut_until_the_cut_goes_stale(
        self, tmp_path
    ):
        source = tmp_path / "spread.tif"
        write_image(source, np.zeros((500, 300), np.uint8), Dpi.uniform(300))
        image_id = ImageId(file_path=source)
        halves = [
            PageId(image_id=image_id, sub_page=SubPage.LEFT_PAGE),
            PageId(image_id=image_id, sub_page=SubPage.RIGHT_PAGE),
        ]
        stages = StageSequence()
        for page in halves:
            _without_margins(stages, page)
        orientation = stages.fix_orientation_filter
        orientation.rotate_clockwise(image_id)
        # Turned, the scan is 500 x 300 and the trim cuts 30 pixels off its top.
        orientation.set_trim(image_id, ImageTrim(enabled=True, left=30))
        leaning_cut = PageLayout(
            outline=(0, 0, 500, 300),
            layout_type=PageLayoutType.TWO_PAGES,
            cutter1=((180, 0), (220, 300)),
        )
        stages.page_split_filter.set_manual_layout(halves[0], leaning_cut, 90)

        priced = [largest_page_bytes(stages, [page]) for page in halves]
        orientation.rotate_clockwise(image_id)
        stale = largest_page_bytes(stages, halves[:1])

        output_dpi = stages.output_filter.get_params(halves[0]).output_dpi
        bytes_per_scan_pixel = (
            OUTPUT_BYTES_PER_SHEET_PIXEL[ColorMode.BLACK_AND_WHITE]
            * (output_dpi.horizontal / 300) ** 2
        )
        assert [*priced, stale] == pytest.approx(
            [
                bytes_per_scan_pixel * 220 * 270,
                bytes_per_scan_pixel * (500 - 184) * 270,
                bytes_per_scan_pixel * 300 * 500,
            ],
            abs=1,
        )

    def test_a_page_deskewed_by_hand_is_priced_by_the_box_around_it(self, tmp_path):
        source = tmp_path / "page.tif"
        scan_dpi = Dpi(horizontal=300, vertical=600)
        write_image(source, np.zeros((300, 200), np.uint8), scan_dpi)
        page = PageId(image_id=ImageId(file_path=source), sub_page=SubPage.LEFT_PAGE)
        stages = _stages(page, ColorMode.BLACK_AND_WHITE)
        stages.output_filter.set_params(
            page,
            stages.output_filter.get_params(page).model_copy(
                update={"output_dpi": Dpi.uniform(600)}
            ),
        )
        _without_margins(stages, page)
        stages.fix_orientation_filter.rotate_clockwise(page.image_id)
        stages.deskew_filter.set_manual_angle(page, 45)

        unsplit = largest_page_bytes(stages, [page])
        stages.page_split_filter.set_manual_split(page, 150, 300, 200, 90)
        half = largest_page_bytes(stages, [page])

        # At 45 degrees the box is a square with a side of (width + height) / sqrt(2).
        bytes_per_pixel = OUTPUT_BYTES_PER_SHEET_PIXEL[ColorMode.BLACK_AND_WHITE]
        assert [unsplit, half] == pytest.approx(
            [
                bytes_per_pixel * (300 + 400) ** 2 / 2,
                bytes_per_pixel * (150 + 400) ** 2 / 2,
            ],
            abs=1,
        )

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

        bytes_per_pixel = OUTPUT_BYTES_PER_SHEET_PIXEL[ColorMode.BLACK_AND_WHITE]
        sheet_pixels_at_600_dpi = 400 * 500 * 4
        assert priced == pytest.approx(bytes_per_pixel * sheet_pixels_at_600_dpi, abs=1)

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
        bytes_per_pixel = OUTPUT_BYTES_PER_SHEET_PIXEL[ColorMode.BLACK_AND_WHITE]

        aligned = largest_page_bytes(stages, [page])
        layout.set_params(
            page,
            layout.get_params(page).with_alignment(Alignment.independent()),
        )
        alone = largest_page_bytes(stages, [page])

        # 254 dpi is 10 dots a millimetre.
        assert aligned == pytest.approx(bytes_per_pixel * 500 * 600, abs=1)
        assert alone == pytest.approx(bytes_per_pixel * 200 * 300, abs=1)

    @pytest.mark.parametrize(
        ("mode", "settings", "bytes_per_pixel"),
        [
            (
                ColorMode.BLACK_AND_WHITE,
                {"color_segmentation": True},
                OUTPUT_BYTES_PER_SHEET_PIXEL[ColorMode.BLACK_AND_WHITE]
                + COLOR_SEGMENTATION_BYTES_PER_SHEET_PIXEL,
            ),
            (
                ColorMode.COLOR_GRAYSCALE,
                {"color_segmentation": True},
                OUTPUT_BYTES_PER_SHEET_PIXEL[ColorMode.COLOR_GRAYSCALE],
            ),
            (
                ColorMode.COLOR_GRAYSCALE,
                {"dewarping": DewarpingMode.MANUAL},
                DEWARPED_OUTPUT_BYTES_PER_SHEET_PIXEL,
            ),
            (
                ColorMode.COLOR_GRAYSCALE,
                {"dewarping": DewarpingMode.AUTO},
                DEWARPED_OUTPUT_BYTES_PER_SHEET_PIXEL + KEPT_GRAY_BYTES_PER_SCAN_PIXEL,
            ),
        ],
        ids=[
            "segmentation adds",
            "not without ink",
            "dewarping raises colour",
            "finding the page's edges keeps the scan's gray",
        ],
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

        assert priced == int(bytes_per_pixel * 300 * 200)

    def test_a_coarse_shared_sheet_dewarped_automatically_is_priced_by_its_tracing(
        self, tmp_path
    ):
        """The tracer works at 200 dpi on a sheet rendered at 127 dpi."""
        source = tmp_path / "page.tif"
        write_image(source, np.zeros((300, 200), np.uint8), Dpi.uniform(254))
        page, other = _page_id(str(source)), _page_id("not-in-the-batch.tif")
        stages = _stages(page, ColorMode.COLOR_GRAYSCALE, dewarping=DewarpingMode.AUTO)
        output = stages.output_filter
        output.set_params(
            page,
            output.get_params(page).model_copy(update={"output_dpi": Dpi.uniform(127)}),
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

        priced = largest_page_bytes(stages, [page])

        # 127 dpi is 5 dots a millimetre, so the shared sheet is 250 x 300.
        traced = TRACING_BYTES_PER_TRACED_PIXEL * (200 / 127) ** 2
        sheet = (TRACED_SHEET_BYTES_PER_SHEET_PIXEL + traced) * 250 * 300
        gray = KEPT_GRAY_BYTES_PER_SCAN_PIXEL * 300 * 200
        assert priced == pytest.approx(sheet + gray, abs=1)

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


def test_a_batch_runs_more_pages_once_other_programs_free_their_memory(monkeypatch):
    fits = iter([1, 1, 3])
    asked = []

    def fake_render(*args):
        running_limit = args[7]
        asked.extend([running_limit(), running_limit()])

    monkeypatch.setattr(batch, "memory_worker_limit", lambda workers, page: next(fits))
    monkeypatch.setattr(batch, "_detect_geometry", lambda *args: list(args[1]))
    monkeypatch.setattr(batch, "_render_ready_pages", fake_render)
    monkeypatch.setattr(batch, "spawn_pool", _NoPool)

    batch.run_batch(StageSequence(), [_page_id()], Path("unused"), max_workers=8)

    assert asked == [1, 3]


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
    monkeypatch.setattr(batch, "_split_images", lambda *args: (halves, set()))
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
