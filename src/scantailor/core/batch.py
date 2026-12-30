"""Batch processing of pages through the pipeline on a process pool.

A batch first detects every page's geometry on the worker pool and stores the
results in the calling process's settings, so every page's parameters and
content size are known; it then renders and writes the pages on the same pool.
Workers receive the stage defaults and parameters as packed plain data and rebuild
their own settings, so no lock-holding object is pickled.
"""

import functools
import math
import os
import pickle
import statistics
import time
import uuid
import zlib
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from itertools import chain
from pathlib import Path
from threading import Event
from typing import Any, Protocol

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from scantailor.core.dewarp_spec import DewarpSpec
from scantailor.core.image_io import (
    ImageLoadError,
    PageSource,
    decodes_shrunk,
    list_page_sources,
    read_image_metadata,
    tiff_compressions_in_use,
    write_image,
)
from scantailor.core.kept_scans import (
    delete_abandoned_scans,
    read_scan,
    scan_folder,
    scan_path,
    write_scan,
)
from scantailor.core.models import (
    Dpi,
    ImageId,
    Margins,
    OrthogonalDegrees,
    PageId,
    SubPage,
    page_name,
)
from scantailor.core.output_reuse import (
    OUTPUT_FILES_LOCK,
    build_record,
    is_reusable,
    output_params_hash,
)
from scantailor.core.page_geometry import (
    PageGeometry,
    build_transformation,
    transformation_dpi,
)
from scantailor.core.page_source import (
    DpiOverrides,
    LoadedPage,
    effective_dpi,
    load_page,
    shrink_page,
)
from scantailor.core.pipeline import (
    DEFAULT_STAGES,
    DETECTION_DPI,
    SELECT_CONTENT_DPI,
    MeasuredPolarity,
    PipelineOptions,
    PipelineResult,
    checked_stages,
    detect_geometry,
    hand_over,
    process_page,
    run_order,
)
from scantailor.core.project import (
    FileStamp,
    LayoutDirection,
    PageOutputRecord,
    StageParamsEntry,
    assign_output_file_labels,
)
from scantailor.core.replaced_files import in_the_place_of
from scantailor.core.settings import (
    ApplicationSettings,
    BlackOnWhiteDetection,
    TiffCompressions,
)
from scantailor.core.stage_params import (
    apply_stage_params,
    collect_effective_stage_params,
    collect_stage_defaults,
    collect_stage_params,
    restore_stages,
)
from scantailor.core.stage_sequence import (
    FilterStage,
    StageSequence,
)
from scantailor.core.stages import Stage
from scantailor.core.text_geometry import SourceArea
from scantailor.core.transformation import ImageTransformation
from scantailor.core.worker_log import worker_logging
from scantailor.core.worker_pool import memory_worker_limit, pool_size, spawn_pool
from scantailor.dewarping.metrics import DewarpMetrics
from scantailor.dewarping.text_line_tracer import traced_pixels_per_pixel
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.output.dewarping_options import DewarpingMode
from scantailor.filters.output.generator import applied_post_deskew_angle
from scantailor.filters.output.params import AutoPictureZones, DistortionModelSpec
from scantailor.filters.output.params import Params as OutputParams
from scantailor.filters.output.render_params import RenderParams
from scantailor.filters.output.split_output import (
    BACKGROUND_DIR,
    FOREGROUND_DIR,
    ORIGINAL_BACKGROUND_DIR,
    write_split_images,
)
from scantailor.filters.page_layout.page_rect import rect_size_mm
from scantailor.filters.page_layout.params import ContentSize
from scantailor.filters.page_split.page_layout import PageLayout
from scantailor.filters.page_split.page_layout_adapter import correct_page_layout_type
from scantailor.imageproc.filters import bgr_to_gray

DEFAULT_DPI = 300.0

StageParamsData = dict[str, list[dict[str, Any]]]
StageDefaultsData = dict[str, Any]


@dataclass(frozen=True)
class PageDetected:
    """A page's geometry was detected and stored; it is not rendered yet."""

    page: PageId
    """The measured page."""
    source_size: tuple[int, int] | None = None
    """Width and height of the source image the worker read.

    They are taken before Fix Orientation. None when not reported.
    """


@dataclass(frozen=True)
class RenderInfo:
    """How a written page relates to its source, for carrying text over."""

    transformation: ImageTransformation
    """Source pixels to output pixels."""
    output_dpi: Dpi
    """Resolution of the written image."""
    was_dewarped: bool
    """True when the output was dewarped, which no affine transformation describes."""
    distortion_model: DistortionModelSpec | None = None
    """Page edges that automatic or marginal dewarping found.

    They are to be stored in the page's parameters. None if none was built.
    """
    dewarp: DewarpSpec | None = None
    """How the page was dewarped, for placing its text.

    None when it was not dewarped or no model is known.
    """
    post_deskew_angle: float | None = None
    """The rotation the worker measured after dewarping.

    It is to be stored in the page's parameters. None when the page was not dewarped.
    """
    auto_picture_zones: AutoPictureZones | None = None
    """The auto picture zones the worker settled.

    They are to be stored in the page's parameters. None when they stayed.
    """
    black_on_white: bool | None = None
    """The polarity Output worked in, which the worker may have measured.

    None when the pipeline did not report it.
    """
    seconds: float = 0.0
    """Wall time the worker spent loading, rendering and writing the page."""
    source_size: tuple[int, int] | None = None
    """Width and height of the source image the worker decoded.

    They are taken before Fix Orientation. None when not reported.
    """
    dewarp_metrics: DewarpMetrics | None = None
    """What automatic dewarping found, to be noted in the page's record.

    None when it did not run or had nothing to work on.
    """
    kept_areas: tuple[SourceArea, ...] = ()
    """Areas that bound what the output shows of the source, for placing the text.

    See :attr:`~scantailor.core.pipeline.PipelineResult.kept_areas`.
    """
    rotation_degrees: OrthogonalDegrees = 0
    """Clockwise turn Fix Orientation gave the source image.

    :attr:`transformation`, :attr:`dewarp` and :attr:`kept_areas` take its pixels as
    turned.
    """


@dataclass(frozen=True)
class PageDone:
    """A page was rendered and written, or its unchanged output was kept."""

    page: PageId
    """The finished page."""
    path: Path
    """Where its output is."""
    info: RenderInfo | None = None
    """Geometry of the written page.

    None when not recorded, and for a page whose output was kept.
    """
    files: tuple[Path, ...] = ()
    """Every file written for the page, the output file first."""
    reused: bool = False
    """True when the page's existing output files matched its settings.

    Nothing was rendered then.
    """
    record: PageOutputRecord | None = None
    """What the files were rendered from; None when they could not be stamped."""


@dataclass(frozen=True)
class PageFailed:
    """A page could not be processed; the rest of the batch continues."""

    page: PageId
    """The page that failed."""
    error: str
    """Description of the failure."""


@dataclass(frozen=True)
class PagesListed:
    """Page Split changed which pages the batch carries through later stages."""

    pages: tuple[PageId, ...]
    """The pages past Page Split as far as they are known, in order.

    An image that is not split yet counts as the pages it was given as, so the last
    event can name pages of an image that then fails or is cancelled, which the batch
    does not process.
    """


class PageLister(Protocol):
    """What a batch asks about Page Split, answered from the project."""

    def is_settled(self, image_id: ImageId) -> bool:
        """Whether Page Split would keep the image's stored layout as it is."""
        ...

    def pages_after_split(self, pages: Sequence[PageId]) -> list[PageId]:
        """List the pages the stored layouts give, in the order of ``pages``."""
        ...


def substitute_pages(
    pages: Iterable[PageId], pages_of: Mapping[ImageId, Sequence[PageId]]
) -> list[PageId]:
    """Put an image's new pages where its first page is in a list.

    Args:
        pages (Iterable[PageId]): The list, in order.
        pages_of (Mapping[ImageId, Sequence[PageId]]): New pages of the images
            whose pages change.

    Returns:
        list[PageId]: ``pages`` with every other page as and where it was.
    """
    listed: list[PageId] = []
    placed: set[ImageId] = set()
    for page in pages:
        if page.image_id not in pages_of:
            listed.append(page)
        elif page.image_id not in placed:
            placed.add(page.image_id)
            listed.extend(pages_of[page.image_id])
    return listed


ProgressEvent = PageDone | PageFailed
BatchEvent = PageDetected | PagesListed | PageDone | PageFailed


@dataclass
class BatchResult:
    """Outcome of a batch run."""

    detected: list[PageId] = field(default_factory=list)
    """Pages whose geometry was measured, in the order they finished."""
    written: dict[PageId, Path] = field(default_factory=dict)
    """Output path of every page that finished, including kept ones."""
    reused: list[PageId] = field(default_factory=list)
    """Pages whose existing output was kept instead of rendered."""
    render_info: dict[PageId, RenderInfo] = field(default_factory=dict)
    """Geometry of every page rendered in this batch."""
    output_records: dict[PageId, PageOutputRecord] = field(default_factory=dict)
    """What the output of every finished page was rendered from.

    It is to be stored in the project for the next batch.
    """
    failed: dict[PageId, str] = field(default_factory=dict)
    """Error text of every page that failed."""
    cancelled: list[PageId] = field(default_factory=list)
    """Pages that were never started because of cancellation."""
    replaced: list[PageId] = field(default_factory=list)
    """Pages that Page Split replaced with a different number of pages of their image.

    Their output files were deleted, and their records are for
    :meth:`Project.forget_output_records()
    <scantailor.core.project.Project.forget_output_records>`.
    """
    source_sizes: dict[ImageId, tuple[int, int]] = field(default_factory=dict)
    """Width and height each worker read from an image's source, before Fix Orientation.

    They are for images whose file may have been replaced since the project recorded its
    size.
    """

    def reached_images(self) -> list[ImageId]:
        """List each image with a page the batch measured, wrote or failed.

        These are the images whose stored Page Split layout the batch may have
        changed, for :func:`~scantailor.core.propagation.adopt_stored_page_counts`.

        Returns:
            list[ImageId]: Each image once, measured ones first.
        """
        pages = (*self.detected, *self.written, *self.failed)
        return list(dict.fromkeys(page.image_id for page in pages))


def output_file_names(
    pages: Iterable[PageId],
    layout_direction: LayoutDirection = "LTR",
    file_labels: Mapping[Path, int] | None = None,
) -> dict[PageId, str]:
    """Name the output file of each page the way the C++ generator does.

    Source files that share a file name but live in different directories get
    ``(1)``, ``(2)``, ... in the order they first appear in ``pages``. Pages of
    a multi-page file get ``_pageNNNN`` and the halves of a split image get
    ``_1L``/``_2R``, numbered in reading order of the layout direction.

    Args:
        pages (Iterable[PageId]): Pages in project order; the order decides
            which colliding source file gets which label.
        layout_direction (str): Reading direction of the project.
        file_labels (Mapping[pathlib.Path, int] | None): Labels already given to source
            files, as stored in
            :attr:`~scantailor.core.project.Project.output_file_labels`. They win
            over the order of ``pages``; a file without one is labelled after the
            others of its name, as the C++ FileNameDisambiguator does when it
            registers a file.

    Returns:
        dict[PageId, str]: File name (with ``.tif`` suffix) per page.
    """
    pages = list(pages)
    labels = assign_output_file_labels(
        (page.image_id.file_path for page in pages), file_labels
    )

    left_to_right = layout_direction == "LTR"
    names: dict[PageId, str] = {}
    for page in pages:
        image_id = page.image_id
        name = image_id.file_path.stem
        if label := labels[image_id.file_path]:
            name += f"({label})"
        if image_id.is_multi_page_file():
            name += f"_page{image_id.page:04d}"
        if page.sub_page != SubPage.SINGLE_PAGE:
            is_left = page.sub_page == SubPage.LEFT_PAGE
            name += f"_{1 if left_to_right == is_left else 2}{'L' if is_left else 'R'}"
        names[page] = name + ".tif"
    return names


_ERASE_VARIANTS = {
    SubPage.SINGLE_PAGE: (SubPage.SINGLE_PAGE, SubPage.LEFT_PAGE, SubPage.RIGHT_PAGE),
    SubPage.LEFT_PAGE: (SubPage.SINGLE_PAGE, SubPage.LEFT_PAGE),
    SubPage.RIGHT_PAGE: (SubPage.SINGLE_PAGE, SubPage.RIGHT_PAGE),
}
_SPLIT_LAYER_DIRS = (FOREGROUND_DIR, BACKGROUND_DIR, ORIGINAL_BACKGROUND_DIR)


def erase_output_files(
    removed: Iterable[PageId],
    output_dir: Path,
    project_pages: Sequence[PageId],
    layout_direction: LayoutDirection = "LTR",
    keep: Iterable[Path] = (),
    file_labels: Mapping[Path, int] | None = None,
) -> list[Path]:
    """Delete the files the batch wrote for pages that leave the project.

    A removed page may have been written as a single page or as either half of
    a split, so each name it could have had is tried, as in C++. Split layer
    copies in the sub-folders are deleted with them. Only files named by
    :func:`output_file_names` directly in ``output_dir`` (or in the layer
    sub-folders) are touched, never folders, and never a source image.

    Args:
        removed (Iterable[PageId]): Pages being removed.
        output_dir (pathlib.Path): The project's output folder.
        project_pages (Sequence[PageId]): The project's pages as they were
            before the removal; labels that tell same-named source files apart
            depend on them.
        layout_direction (str): Reading direction, for file names.
        keep (Iterable[pathlib.Path]): Files that must survive, such as the source
            images when the output folder is also the input folder.
        file_labels (Mapping[pathlib.Path, int] | None): Stored labels of source files,
            as passed to :func:`output_file_names`.

    Returns:
        list[pathlib.Path]: The files that were deleted.
    """
    removed = list(removed)
    variants = [
        PageId(image_id=page.image_id, sub_page=sub_page)
        for page in removed
        for sub_page in _ERASE_VARIANTS[page.sub_page]
    ]
    names = output_file_names(
        [*project_pages, *variants], layout_direction, file_labels
    )
    root = Path(os.path.abspath(output_dir))
    folders = (root, *(root / layer for layer in _SPLIT_LAYER_DIRS))
    candidates = [
        folder / name
        for name in sorted({names[variant] for variant in variants})
        for folder in folders
    ]
    spared = in_the_place_of(candidates, keep)

    deleted: list[Path] = []
    with OUTPUT_FILES_LOCK:
        for path in candidates:
            if path in spared or path.is_symlink() or not path.is_file():
                continue
            try:
                path.unlink()
            except OSError as error:
                logger.warning("Could not delete output file {}: {}", path, error)
                continue
            deleted.append(path)
    return deleted


def rename_split_outputs(
    output_dir: Path,
    pages: Sequence[PageId],
    old_direction: LayoutDirection,
    new_direction: LayoutDirection,
    file_labels: Mapping[Path, int] | None = None,
) -> list[tuple[Path, Path]]:
    """Rename the outputs of split pages to the names a new reading order gives.

    Each half keeps its content and only changes its ``_1L``/``_2L`` or
    ``_1R``/``_2R`` number, in the output folder and in the layer sub-folders.
    A half's old and new name never coincide with another half's, so no file
    overwrites a file that is itself being renamed.

    Args:
        output_dir (pathlib.Path): The project's output folder.
        pages (Sequence[PageId]): All pages of the project.
        old_direction (str): Reading direction the files were named
            under.
        new_direction (str): Reading direction to name them for.
        file_labels (Mapping[pathlib.Path, int] | None): Stored labels of source files,
            as passed to :func:`output_file_names`.

    Returns:
        list[tuple[pathlib.Path, pathlib.Path]]:
            Old and new path of every file that was renamed.
            A file that cannot be renamed is logged and left where it is.
            A scan is never renamed or replaced.
    """
    old_names = output_file_names(pages, old_direction, file_labels)
    new_names = output_file_names(pages, new_direction, file_labels)
    root = Path(os.path.abspath(output_dir))
    moves = [
        (folder / old_names[page], folder / new_names[page])
        for page in pages
        if page.sub_page != SubPage.SINGLE_PAGE and old_names[page] != new_names[page]
        for folder in (root, *(root / layer for layer in _SPLIT_LAYER_DIRS))
    ]
    scans = in_the_place_of(
        (path for move in moves for path in move),
        (page.image_id.file_path for page in pages),
    )
    renamed: list[tuple[Path, Path]] = []
    with OUTPUT_FILES_LOCK:
        for source, target in moves:
            if source in scans or target in scans:
                continue
            if source.is_symlink() or not source.is_file():
                continue
            try:
                os.replace(source, target)
            except OSError as error:
                logger.warning("Could not rename {} to {}: {}", source, target, error)
                continue
            renamed.append((source, target))
    return renamed


OUTPUT_BYTES_PER_SHEET_PIXEL: dict[ColorMode, float] = {
    ColorMode.BLACK_AND_WHITE: 24.0,
    ColorMode.COLOR_GRAYSCALE: 16.0,
    ColorMode.MIXED: 40.0,
}
"""What a worker may take while Output works on one page at one OpenCV thread.

It holds once the scan is resampled and freed, per pixel of the output sheet, with any
threshold method and over every despeckle level of each mode. Smaller pages cost more
per pixel, since the row bands of despeckle and the filters have a fixed height; these
hold for sheets from 2400 x 1800 up.

The figures bound what Python allocates, which the budget tests check. They do not count
OpenCV's own buffers; a worker's resident memory stayed under them on the pages it was
read for.

What needs more than its price: posterising a page where most pixels have a colour of
their own, and mixed output that is split and dewarped over the original background.
"""

DEWARPED_OUTPUT_BYTES_PER_SHEET_PIXEL = 22.0
"""What dewarping needs in any mode.

It pays for the maps of the warp and the page before and after it. A dewarped page is
priced at this when its mode alone costs less.
"""

COLOR_SEGMENTATION_BYTES_PER_SHEET_PIXEL = 6.0
"""Added for a page whose ink is colour segmented."""

KEPT_GRAY_BYTES_PER_SCAN_PIXEL = 1.0
"""What Output holds of the scan while it dewarps automatically.

Automatic dewarping reads the page's edges off the scan's gray, so Output holds that
until the model is found.
"""

TRACED_SHEET_BYTES_PER_SHEET_PIXEL = 4.0
"""What automatic dewarping holds of the sheet while it traces the text lines.

It resamples the sheet to the tracer's own resolution whatever the output's, and holds
the sheet meanwhile. :data:`TRACING_BYTES_PER_TRACED_PIXEL` comes on top. For a sheet
coarser than the tracer works at, and larger than its scan, the sum is the most the page
costs.
"""

TRACING_BYTES_PER_TRACED_PIXEL = 20.5
"""What the tracer takes per pixel it works on, for its gradients, labels and masks."""

# What a page takes before Output has its sheet, for a colour scan. These are
# set from a worker's resident memory on Windows and Linux: the decoders and
# OpenCV allocate outside Python, where tracemalloc sees nothing.
#
# Steps before Output despeckle the page at ``SELECT_CONTENT_DPI``, which a coarser
# scan is resampled up to: Select Content in the geometry pass, and the check
# that tells dark content on light from the reverse before Output resamples.
# Which of them takes more depends on the page, so one price covers both.
#
# What needs more than its price, by up to as much again: a page of single dots
# two pixels apart, and a scan at 200 dpi or less that is turned far by hand,
# such as 45 degrees, or is a photograph smaller than A4 deskewed by hand.

DETECTION_BYTES_PER_SCAN_PIXEL = 6.5
"""What despeckling before Output takes per pixel of the scan.

That is the scan as the check holds it, with its gray and what OpenCV takes to resample
the gray.
"""

DETECTION_BYTES_PER_WORKING_PIXEL = 37.0
"""What despeckling before Output takes per pixel of the page at the working resolution.

That resolution is
:data:`~scantailor.filters.select_content.content_box_finder.PROCESSING_DPI`. The price
is for the distances and masks of despeckle's bands and, on a page dense with dots, its
labels.
"""

RESAMPLING_BYTES_PER_SCAN_PIXEL = 6.5
"""What resampling the scan into the sheet holds of the scan.

That is the scan and its gray with what OpenCV reads them through.
"""

RESAMPLING_BYTES_PER_SHEET_PIXEL = 8.5
"""The sheet that resampling fills, with what OpenCV filters on the way."""

_MM_PER_INCH = 25.4


@dataclass(frozen=True)
class _PagePrice:
    """What prices one page of a batch."""

    output_bytes_per_sheet_pixel: float
    """Price of the page's Output settings."""
    own_sheet_mm: tuple[float, float]
    """Width and height of the page's view after Deskew, with its margins."""
    aligned: bool
    """Whether Page Layout grows the page to the sheet the aligned pages share."""
    dots_per_square_mm: float
    """Pixels the page renders per square millimetre of its sheet."""
    scan_pixels: float
    """Pixels of the page's scan."""
    gray_bytes_in_output: float
    """What Output holds of the scan's gray while it works on the sheet."""
    bytes_before_sheet: float
    """Most the page takes before its scan is resampled.

    It takes that in decoding the scan or in detecting on it.
    """

    def bytes_on(self, shared_sheet_mm: tuple[float, float]) -> float:
        """Price of the page when the aligned pages share ``shared_sheet_mm``.

        The scan is freed before Output works on the sheet, so the page costs
        the largest of its steps and not their sum.
        """
        width, height = self.own_sheet_mm
        if self.aligned:
            width = max(width, shared_sheet_mm[0])
            height = max(height, shared_sheet_mm[1])
        sheet_pixels = width * height * self.dots_per_square_mm
        resampling = (
            RESAMPLING_BYTES_PER_SCAN_PIXEL * self.scan_pixels
            + RESAMPLING_BYTES_PER_SHEET_PIXEL * sheet_pixels
        )
        output = (
            self.output_bytes_per_sheet_pixel * sheet_pixels + self.gray_bytes_in_output
        )
        return max(self.bytes_before_sheet, resampling, output)


def largest_page_bytes(
    stages: StageSequence,
    pages: Sequence[PageId],
    default_dpi: float = DEFAULT_DPI,
    dpi_overrides: DpiOverrides | None = None,
    stage_list: Sequence[Stage] = DEFAULT_STAGES,
) -> int:
    """Peak memory of the costliest page to render, from its file's header.

    Output lays a page on a sheet, its content and margins, and renders the
    sheet at the page's output resolution. Page Layout grows every aligned
    page to one sheet in millimetres: the largest among the pages whose layout
    it has stored, or the size it is frozen at. The content box is not known
    before detection, so a page counts as its whole view after Deskew, with its
    margins, and while the size is not frozen the shared sheet grows to the
    widest and the tallest of the batch's aligned pages. Before Output has the
    sheet a page costs by its whole scan, which each half of a spread loads:
    what decoding it takes, what detecting on it takes, and what resampling it
    into the sheet takes.

    Args:
        stages (StageSequence): Stages whose Output settings and Page Layout
            sizes, margins and alignment price each page, turned as Fix
            Orientation and Deskew have it and cut as Page Split has it.
        pages (Sequence[PageId]): Pages of the batch.
        default_dpi (float): Source resolution assumed when neither
            ``dpi_overrides`` nor the file defines one.
        dpi_overrides (Mapping[ImageId, Dpi] | None): Project resolutions that
            win over the file's.
        stage_list (Sequence[Stage]): The stages the batch runs. A page is not
            cut, turned or given margins by a stage that is not among them.

    Returns:
        int: The most the page takes in any of its steps, the largest over
            ``pages``; 0 when no source can be read.
    """
    overrides = dpi_overrides or {}
    order = run_order(stage_list)
    sources: dict[ImageId, PageSource] = {}
    for path in {page.image_id.file_path for page in pages}:
        try:
            listed = list_page_sources(path)
        except OSError, ImageLoadError:
            continue
        sources.update((source.image_id, source) for source in listed)
    layout = stages.page_layout_filter
    has_margins = FilterStage.PAGE_LAYOUT in order
    prices: list[_PagePrice] = []
    for page in pages:
        listed_page = sources.get(page.image_id)
        if listed_page is None:
            continue
        source = listed_page.metadata
        params = stages.output_filter.get_params(page)
        dpi = effective_dpi(overrides.get(page.image_id) or source.dpi, default_dpi)
        output_dpi = params.output_dpi
        scan_pixels = float(source.width * source.height)
        gray_in_output = 0.0
        if params.dewarping.mode == DewarpingMode.AUTO:
            gray_in_output = KEPT_GRAY_BYTES_PER_SCAN_PIXEL * scan_pixels
        page_layout = layout.get_params(page)
        margins = page_layout.hard_margins_mm if has_margins else Margins()
        width_mm, height_mm = _deskewed_page_size_mm(
            stages, page, (source.width, source.height), dpi, order
        )
        prices.append(
            _PagePrice(
                output_bytes_per_sheet_pixel=_output_bytes_per_sheet_pixel(params),
                own_sheet_mm=(
                    width_mm + margins.left + margins.right,
                    height_mm + margins.top + margins.bottom,
                ),
                aligned=has_margins and page_layout.alignment.aligned_with_others(),
                dots_per_square_mm=output_dpi.horizontal
                * output_dpi.vertical
                / _MM_PER_INCH**2,
                scan_pixels=scan_pixels,
                gray_bytes_in_output=gray_in_output,
                bytes_before_sheet=max(
                    listed_page.decoding_bytes,
                    _detection_bytes(scan_pixels, dpi),
                ),
            )
        )
    stored = layout.get_aggregate_hard_size()
    shared = (stored.width_mm, stored.height_mm)
    if not layout.settings.is_aggregate_hard_size_frozen():
        aligned = [price.own_sheet_mm for price in prices if price.aligned]
        shared = (
            max([shared[0], *(width for width, _ in aligned)]),
            max([shared[1], *(height for _, height in aligned)]),
        )
    return math.ceil(max((price.bytes_on(shared) for price in prices), default=0))


def _deskewed_page_size_mm(
    stages: StageSequence,
    page: PageId,
    source_size: tuple[int, int],
    dpi: Dpi,
    order: Sequence[FilterStage],
) -> tuple[float, float]:
    """Width and height of the view Deskew leaves of a page.

    The content box lies in that view, and fills it when content detection is
    off. A layout that Page Split would detect again can come out wider than
    the stored one, so such a page counts as its whole scan.
    """
    orientation = stages.fix_orientation_filter
    rotation = orientation.get_rotation(page.image_id)
    width, height = rotation.rotate_dimensions(*source_size)
    oriented_size = (round(width), round(height))
    if stages.page_split_filter.keeps_stored_layout(
        page,
        oriented_size,
        rotation.degrees,
        orientation.trim_crop_area(page.image_id, oriented_size),
    ):
        xform = build_transformation(
            stages, page, oriented_size, dpi, FilterStage.DESKEW, order
        )
    else:
        deskew = stages.deskew_filter.get_params(page)
        turns = FilterStage.DESKEW in order
        xform = PageGeometry(
            oriented_size,
            transformation_dpi(dpi, rotation.degrees),
            rotation_deg=deskew.deskew_angle_deg if turns else 0.0,
            oblique_deg=deskew.oblique_angle_deg if turns else 0.0,
        ).compose()
    return rect_size_mm(xform, xform.resulting_rect)


def _detection_bytes(scan_pixels: float, dpi: Dpi) -> float:
    """Most a step that despeckles a scan of ``scan_pixels`` at ``dpi`` takes."""
    working_pixels = (
        scan_pixels
        * (SELECT_CONTENT_DPI / dpi.horizontal)
        * (SELECT_CONTENT_DPI / dpi.vertical)
    )
    return (
        DETECTION_BYTES_PER_SCAN_PIXEL * scan_pixels
        + DETECTION_BYTES_PER_WORKING_PIXEL * working_pixels
    )


def _output_bytes_per_sheet_pixel(params: OutputParams) -> float:
    """Most bytes per sheet pixel a page with these Output settings needs."""
    price = OUTPUT_BYTES_PER_SHEET_PIXEL[params.color_mode]
    if params.dewarping.mode != DewarpingMode.OFF:
        price = max(price, DEWARPED_OUTPUT_BYTES_PER_SHEET_PIXEL)
    if params.dewarping.mode == DewarpingMode.AUTO:
        tracing = TRACING_BYTES_PER_TRACED_PIXEL * traced_pixels_per_pixel(
            params.output_dpi
        )
        price = max(price, TRACED_SHEET_BYTES_PER_SHEET_PIXEL + tracing)
    has_ink = params.color_mode != ColorMode.COLOR_GRAYSCALE
    if has_ink and params.binarization.color_segmenter.enabled:
        price += COLOR_SEGMENTATION_BYTES_PER_SHEET_PIXEL
    return price


def run_pool[Job, Result](
    function: Callable[[Job], Result],
    jobs: Sequence[Job],
    on_outcome: Callable[[Job, Result | None, BaseException | None], None],
    *,
    max_workers: int | None = None,
    cancel: Event | None = None,
    executor: ProcessPoolExecutor | None = None,
    name_job: Callable[[Job], str] | None = None,
    worker_limit: Callable[[], int | None] | None = None,
) -> list[Job]:
    """Run ``function`` over ``jobs`` in spawned worker processes.

    At most one job per worker is in flight, so setting ``cancel`` stops new
    jobs from being scheduled within one job's duration while running jobs
    finish and are reported. Outcomes are reported from the calling thread.

    Args:
        function (Callable[[Any], Any]): Picklable module-level callable.
        jobs (Sequence[Any]): Picklable job arguments, run in order.
        on_outcome (Callable[[Any, Any | None, BaseException | None], None]):
            Called with ``(job, result, None)`` on success and
            ``(job, None, error)`` on failure.
        max_workers (int | None): Pool size; defaults to the CPU count.
        cancel (threading.Event | None): When set, no further jobs are scheduled.
        executor (concurrent.futures.ProcessPoolExecutor | None):
            A pool from :func:`~scantailor.core.worker_pool.spawn_pool` to
            reuse, so consecutive phases pay the worker start-up cost once;
            ``max_workers`` must then be its size. It is left running.
        name_job (Callable[[Any], str] | None): Names a job in the log line
            written when a worker process dies, which lists the jobs that were
            running; no such line is written when None.
        worker_limit (Callable[[], int | None] | None): Asked before each job is
            scheduled for how many jobs may run at once, so the limit can change
            while the pool runs. Its answer is clamped to between one and the
            pool size, and None means the pool size; so does passing None.

    Returns:
        list[Any]: Jobs that were never scheduled because of cancellation.
    """
    workers = pool_size(max_workers)

    def running_limit() -> int:
        limit = None if worker_limit is None else worker_limit()
        return workers if limit is None else min(workers, max(1, limit))

    if executor is None:
        with spawn_pool(workers) as own_pool:
            return _drain(
                own_pool, running_limit, function, jobs, on_outcome, cancel, name_job
            )
    return _drain(executor, running_limit, function, jobs, on_outcome, cancel, name_job)


def _drain[Job, Result](
    executor: ProcessPoolExecutor,
    running_limit: Callable[[], int],
    function: Callable[[Job], Result],
    jobs: Sequence[Job],
    on_outcome: Callable[[Job, Result | None, BaseException | None], None],
    cancel: Event | None,
    name_job: Callable[[Job], str] | None = None,
) -> list[Job]:
    queue = deque(jobs)
    in_flight: dict[Future[Result], Job] = {}
    broken_pool_logged = False
    while True:
        while queue and len(in_flight) < running_limit() and not _is_set(cancel):
            job = queue.popleft()
            try:
                in_flight[executor.submit(function, job)] = job
            except BrokenProcessPool as error:
                if name_job is not None and not in_flight and not broken_pool_logged:
                    _log_broken_pool([], len(queue) + 1)
                    broken_pool_logged = True
                on_outcome(job, None, error)
        if not in_flight:
            break
        finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
        if (
            name_job is not None
            and not broken_pool_logged
            and any(_broke_the_pool(future) for future in finished)
        ):
            running = [
                name_job(job)
                for future, job in in_flight.items()
                if not future.done() or _broke_the_pool(future)
            ]
            _log_broken_pool(running, len(queue))
            broken_pool_logged = True
        for future in finished:
            job = in_flight.pop(future)
            error = future.exception()
            if error is None:
                on_outcome(job, future.result(), None)
            else:
                on_outcome(job, None, error)
    return list(queue)


def _broke_the_pool(future: Future[Any]) -> bool:
    return future.done() and isinstance(future.exception(), BrokenProcessPool)


def _log_broken_pool(running: Sequence[str], not_started: int) -> None:
    """Name the jobs a dead worker process took down with the pool.

    Every running job fails with the same error, so only the crash file and the
    last line a worker forwarded tell which job caused it.
    """
    if running:
        text = (
            f"worker process died; running: {', '.join(running)}; "
            f"{not_started} more not started"
        )
    else:
        text = f"worker process died before any of {not_started} jobs started"
    forwarded = worker_logging()
    if forwarded is not None and forwarded.folder is not None:
        text += "; see crash-worker-*.log"
    with logger.contextualize(stage="batch"):
        logger.error(text)


def _is_set(event: Event | None) -> bool:
    return event is not None and event.is_set()


def _log_page_failure(page: PageId, phase: str, error: BaseException) -> None:
    """Log a page's failure as an error, with a traceback unless the pool broke.

    A broken pool fails every running and queued page with the same
    ``BrokenProcessPool``, and the pool's own line already names the pages that
    were running, so a traceback per page would repeat one stack many times.
    """
    with logger.contextualize(page=page_name(page), stage="batch"):
        if isinstance(error, BrokenProcessPool):
            logger.error("{} failed: worker process died ({})", phase, _describe(error))
        else:
            logger.opt(exception=error).error("{} failed: {}", phase, _describe(error))


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _dump_entries(entries: dict[str, list[StageParamsEntry]]) -> StageParamsData:
    return {
        key: [entry.model_dump(mode="json") for entry in stage_entries]
        for key, stage_entries in entries.items()
    }


def _load_entries(data: StageParamsData) -> dict[str, list[StageParamsEntry]]:
    return {
        key: [StageParamsEntry.model_validate(entry) for entry in entries]
        for key, entries in data.items()
    }


def _pack_settings(defaults: StageDefaultsData, stage_params: StageParamsData) -> bytes:
    """Serialise a phase's settings, compressed since pages repeat most values."""
    data = pickle.dumps((defaults, stage_params), pickle.HIGHEST_PROTOCOL)
    return zlib.compress(data, zlib.Z_BEST_SPEED)


def _unpack_settings(settings: bytes) -> tuple[StageDefaultsData, StageParamsData]:
    return pickle.loads(zlib.decompress(settings))


@dataclass(frozen=True)
class _PhaseConfig:
    """Settings of one batch phase, shared by all of its jobs.

    Workers rebuild their stages when :attr:`token` differs from the one they hold,
    so a pool can serve consecutive phases with different settings. Every job
    carries the settings of all pages, so they travel as the bytes of
    :func:`_pack_settings`, which only a worker that rebuilds its stages unpacks.
    """

    token: str
    settings: bytes
    default_dpi: float
    tiff_compressions: TiffCompressions = field(default_factory=TiffCompressions)
    end_stage: FilterStage = FilterStage.OUTPUT
    black_on_white_detection: BlackOnWhiteDetection = field(
        default_factory=BlackOnWhiteDetection
    )
    stage_list: tuple[Stage, ...] = DEFAULT_STAGES


@dataclass(frozen=True)
class _PageJob:
    """One page's work in a phase."""

    page: PageId
    """The page."""
    config: _PhaseConfig
    """Settings of the phase."""
    output_path: Path | None = None
    """Where a render writes; None when detecting."""
    dpi_override: Dpi | None = None
    """Project resolution of the page's image."""
    rendered_source: FileStamp | None = None
    """Stamp of the source file the page's output was rendered from.

    That file is known to decode. Detection decodes any other file even when it needs no
    pixels, so that a damaged one fails the page.
    """
    scan_folder: Path | None = None
    """Where detection keeps the scan's gray, if it is to keep it.

    The render finds it there if the page needs no colour.
    """
    polarity: MeasuredPolarity | None = None
    """What detection measured on the page, for the render."""


@dataclass(frozen=True)
class _SplitOutcome:
    """What a worker found on an image it split."""

    split: StageParamsData
    """Parameters of the job's page after Page Split."""
    source_size: tuple[int, int]
    """Width and height of the source image."""
    detected: dict[PageId, tuple[StageParamsData, MeasuredPolarity | None]]
    """Parameters and polarity of each page of the layout that could be measured."""


def _job_page_name(job: _PageJob) -> str:
    return page_name(job.page)


_worker_token: str | None = None
_worker_stages = StageSequence()


def _worker_stages_for(config: _PhaseConfig) -> StageSequence:
    global _worker_token, _worker_stages
    if config.token != _worker_token:
        defaults, stage_params = _unpack_settings(config.settings)
        _worker_stages = restore_stages(defaults, _load_entries(stage_params))
        _worker_token = config.token
    return _worker_stages


def _scan_folder_for(
    folder: Path | None, stages: StageSequence, pages: Iterable[PageId]
) -> Path | None:
    """Return ``folder`` if Output takes no colour for at least one of ``pages``."""
    params = map(stages.output_filter.get_params, pages)
    in_gray = any(not RenderParams.from_params(one).takes_color for one in params)
    return folder if in_gray else None


def _load_for_detection(job: _PageJob) -> LoadedPage:
    """Decode a job's scan, shrunk for detection, and keep its gray if asked to.

    A JPEG that the decoder shrinks is not kept, since its full size is never
    decoded here.
    """
    image_id = job.page.image_id
    overrides = {image_id: job.dpi_override} if job.dpi_override else None
    default_dpi = job.config.default_dpi
    if job.scan_folder is None:
        return load_page(image_id, overrides, DETECTION_DPI, default_dpi)
    path = scan_path(job.scan_folder, image_id)
    if decodes_shrunk(image_id):
        page = load_page(image_id, overrides, DETECTION_DPI, default_dpi)
        if page.full_size is not None:
            return page
    else:
        page = load_page(image_id, overrides)
    gray = bgr_to_gray(page.pixels)
    write_scan(path, gray)
    shrunk = shrink_page(page, image_id, overrides, DETECTION_DPI, default_dpi)
    return LoadedPage(gray, page.dpi) if shrunk is page else shrunk


def _open_for_detection(
    job: _PageJob,
) -> tuple[Callable[[], NDArray[np.uint8]], tuple[int, int], PipelineOptions]:
    """Read a job's scan, shrunk for detection.

    A scan that is known to decode is only decoded when the function is called.

    Returns:
        tuple[Callable[[], NDArray[np.uint8]], tuple[int, int], PipelineOptions]:
            A function to call once for the pixels, the width and height of
            the source, and the options to detect with.
    """
    # Taken before the decode, so a file replaced meanwhile has another stamp.
    stamp = FileStamp.of(job.page.image_id.file_path)
    if job.rendered_source and stamp == job.rendered_source:
        header = read_image_metadata(job.page.image_id, job.dpi_override)
        source_size, dpi = (header.width, header.height), header.dpi

        def scan() -> NDArray[np.uint8]:
            return _load_for_detection(job).pixels

    else:
        loaded = _load_for_detection(job)
        source_size, dpi = loaded.size, loaded.dpi
        scan = hand_over(loaded.pixels)
        # The scan is the pipeline's to free only once nothing here names it.
        del loaded
    options = PipelineOptions(
        dpi=effective_dpi(dpi, job.config.default_dpi),
        stages=job.config.stage_list,
        end_stage=job.config.end_stage,
        black_on_white_detection=job.config.black_on_white_detection,
        source_key=stamp,
    )
    return scan, source_size, options


def _detect_page(
    job: _PageJob,
) -> tuple[StageParamsData, tuple[int, int], MeasuredPolarity | None]:
    """Detect one page's geometry in a worker, from a decode shrunk for detection.

    A page whose geometry is settled is not decoded when its source is known
    to decode.

    Returns:
        tuple[StageParamsData, tuple[int, int], MeasuredPolarity | None]: The
            page's parameters as data, the width and height of its source, and
            the polarity if it was measured.
    """
    with logger.contextualize(page=page_name(job.page)):
        stages = _worker_stages_for(job.config)
        scan, source_size, options = _open_for_detection(job)
        polarity = detect_geometry(
            scan, job.page, stages, options, full_size=source_size
        )
        return _stored_params(stages, job.page), source_size, polarity


def _stored_params(stages: StageSequence, page: PageId) -> StageParamsData:
    return _dump_entries(collect_stage_params(stages, [page]))


def _turned_gray(
    scan: Callable[[], NDArray[np.uint8]], degrees: OrthogonalDegrees
) -> NDArray[np.uint8]:
    """Convert a scan to gray as Fix Orientation turns it, with no unturned gray."""
    turned = np.rot90(scan(), -degrees // 90)
    return np.ascontiguousarray(bgr_to_gray(turned))


def _split_and_detect_image(job: _PageJob) -> _SplitOutcome:
    """Split one image in a worker and detect its pages, from a single decode.

    The pages are those of the layout, so they can include a half that the
    project removed. One that cannot be measured is left out.
    """
    with logger.contextualize(page=page_name(job.page)):
        stages = _worker_stages_for(job.config)
        scan, source_size, options = _open_for_detection(job)
        rotation = stages.fix_orientation_filter.get_rotation(job.page.image_id)
        gray = functools.cache(functools.partial(_turned_gray, scan, rotation.degrees))
        # The gray comes turned already.
        options = replace(options, orient=lambda turned, _degrees: turned)
        detect_geometry(
            gray,
            job.page,
            stages,
            replace(options, end_stage=FilterStage.PAGE_SPLIT),
            full_size=source_size,
        )
        split = _stored_params(stages, job.page)
        layout = stages.page_split_filter.get_page_layout(job.page)
        detected: dict[PageId, tuple[StageParamsData, MeasuredPolarity | None]] = {}
        for sub_page in () if layout is None else _sub_pages(layout):
            page = PageId(image_id=job.page.image_id, sub_page=sub_page)
            try:
                polarity = detect_geometry(
                    gray, page, stages, options, full_size=source_size
                )
            except Exception as error:
                logger.warning(
                    "{} could not be measured along with its scan: {}",
                    page_name(page),
                    _describe(error),
                )
                continue
            detected[page] = _stored_params(stages, page), polarity
        return _SplitOutcome(split, source_size, detected)


def _sub_pages(layout: PageLayout) -> tuple[SubPage, ...]:
    if correct_page_layout_type(layout).num_sub_pages == 1:
        return (SubPage.SINGLE_PAGE,)
    return SubPage.LEFT_PAGE, SubPage.RIGHT_PAGE


@dataclass(frozen=True, kw_only=True)
class _Detection:
    """What the passes that detect a batch's geometry share.

    They leave in :attr:`polarities` what they measured, for the render.
    """

    stages: StageSequence
    default_dpi: float
    dpi_overrides: DpiOverrides
    end_stage: FilterStage
    stage_list: tuple[Stage, ...]
    black_on_white_detection: BlackOnWhiteDetection
    output_records: Mapping[PageId, PageOutputRecord]
    pool: ProcessPoolExecutor
    workers: int
    worker_limit: Callable[[], int | None]
    cancel: Event | None
    report: Callable[[BatchEvent], None]
    result: BatchResult
    scan_folder: Path | None
    polarities: dict[PageId, MeasuredPolarity | None] = field(default_factory=dict)

    def run[Found](
        self,
        measure: Callable[[_PageJob], Found],
        jobs: Mapping[PageId, Sequence[PageId]],
        known: Iterable[PageId],
        on_found: Callable[[PageId, Found], None],
    ) -> None:
        """Run ``measure`` in the workers, one job for each key of ``jobs``.

        Args:
            measure (Callable[[_PageJob], Found]): Picklable module-level callable.
            jobs (Mapping[PageId, Sequence[PageId]]): The batch's pages that each
                job covers. They fail with it, or go to
                :attr:`BatchResult.cancelled` when it never starts.
            known (Iterable[PageId]): Pages whose stored parameters the workers get.
            on_found (Callable[[PageId, Found], None]): Called with a job's page
                and what ``measure`` returned.
        """
        config = _PhaseConfig(
            token=uuid.uuid4().hex,
            settings=_pack_settings(
                collect_stage_defaults(self.stages),
                _dump_entries(collect_stage_params(self.stages, list(known))),
            ),
            default_dpi=self.default_dpi,
            end_stage=self.end_stage,
            black_on_white_detection=self.black_on_white_detection,
            stage_list=self.stage_list,
        )

        def on_outcome(
            job: _PageJob, found: Found | None, error: BaseException | None
        ) -> None:
            if found is not None:
                on_found(job.page, found)
                return
            error = error or RuntimeError("no result")
            _log_page_failure(job.page, "geometry pass", error)
            for page in jobs[job.page]:
                self.report(PageFailed(page, _describe(error)))

        unscheduled = run_pool(
            measure,
            [
                _PageJob(
                    page,
                    config,
                    dpi_override=self.dpi_overrides.get(page.image_id),
                    rendered_source=self.output_records[page].source
                    if page in self.output_records
                    else None,
                    scan_folder=_scan_folder_for(
                        self.scan_folder, self.stages, jobs[page]
                    ),
                )
                for page in jobs
            ],
            on_outcome,
            max_workers=self.workers,
            cancel=self.cancel,
            executor=self.pool,
            name_job=_job_page_name,
            worker_limit=self.worker_limit,
        )
        for job in unscheduled:
            self.result.cancelled.extend(jobs[job.page])


def _detect_geometry(detection: _Detection, pages: Sequence[PageId]) -> set[PageId]:
    """Detect every page's geometry and store it in the batch's stages.

    The aggregate page size follows from the stored layout parameters of all
    pages, so it needs no separate step.

    Returns:
        set[PageId]: The pages that could be measured.
    """
    detected: set[PageId] = set()

    def on_found(
        page: PageId,
        found: tuple[StageParamsData, tuple[int, int], MeasuredPolarity | None],
    ) -> None:
        params, source_size, detection.polarities[page] = found
        apply_stage_params(detection.stages, _load_entries(params))
        detected.add(page)
        detection.report(PageDetected(page, source_size))

    detection.run(_detect_page, {page: [page] for page in pages}, pages, on_found)
    return detected


def _as_writable(image: NDArray[np.uint8], is_binary: bool) -> NDArray:
    """Convert pipeline output for :func:`~scantailor.core.image_io.write_image`.

    Binary output is uint8 0 (ink) or 255 and becomes a ``True``-is-black mask.
    """
    if is_binary:
        return image == 0
    if image.ndim == 3 and image.shape[2] == 4:
        return image[..., :3]
    return image


def _load_to_render(job: _PageJob, stages: StageSequence) -> LoadedPage:
    image_id = job.page.image_id
    folder = _scan_folder_for(job.scan_folder, stages, [job.page])
    if folder is not None:
        header = read_image_metadata(image_id, job.dpi_override)
        # Named after the header is read, so an image replaced meanwhile has no scan.
        path = scan_path(folder, image_id)
        gray = read_scan(path, (header.width, header.height))
        if gray is not None:
            return LoadedPage(gray, header.dpi)
    overrides = {image_id: job.dpi_override} if job.dpi_override else None
    return load_page(image_id, overrides)


def _render_page(job: _PageJob) -> tuple[Path, RenderInfo, tuple[Path, ...]]:
    """Render one page in a worker and write it.

    Returns:
        tuple[pathlib.Path, RenderInfo, tuple[pathlib.Path, ...]]: The output
            path, the page's geometry and every file written, output first.
    """
    started = time.perf_counter()
    with logger.contextualize(page=page_name(job.page)):
        if job.output_path is None:
            raise ValueError("A render job needs an output path")
        stages = _worker_stages_for(job.config)
        loaded = _load_to_render(job, stages)
        options = PipelineOptions(
            stages=job.config.stage_list,
            dpi=loaded.resolution(job.config.default_dpi),
            black_on_white_detection=job.config.black_on_white_detection,
            # Taken after the decode, so a file replaced before it has another stamp.
            source_key=FileStamp.of(job.page.image_id.file_path),
            polarity=job.polarity,
        )
        source_dpi, source_size = loaded.dpi, loaded.size
        scan = hand_over(loaded.pixels)
        # The scan is the pipeline's to free only once nothing here names it.
        del loaded
        rendered = process_page(scan, job.page, stages, options)
        is_binary = bool(rendered.metadata.get("OUTPUT", {}).get("is_binary"))
        dpi = rendered.dpi or (None if source_dpi.is_null() else source_dpi)
        job.output_path.parent.mkdir(parents=True, exist_ok=True)
        compressions = job.config.tiff_compressions
        write_image(
            job.output_path, _as_writable(rendered.image, is_binary), dpi, compressions
        )
        written = [job.output_path]
        if rendered.split is not None:
            with tiff_compressions_in_use(compressions):
                written += write_split_images(
                    job.output_path.parent, job.output_path.name, rendered.split, dpi
                )
        if rendered.transformation is None or dpi is None:
            raise RuntimeError("The pipeline returned no output geometry")
        was_dewarped = bool(rendered.metadata.get("OUTPUT", {}).get("was_dewarped"))
        info = RenderInfo(
            rendered.transformation,
            dpi,
            was_dewarped,
            rendered.distortion_model,
            _dewarp_spec(rendered, stages.output_filter.get_params(job.page))
            if was_dewarped
            else None,
            post_deskew_angle=_measured_post_deskew_angle(rendered)
            if was_dewarped
            else None,
            auto_picture_zones=rendered.auto_picture_zones,
            black_on_white=rendered.metadata.get("OUTPUT", {}).get("black_on_white"),
            seconds=time.perf_counter() - started,
            source_size=source_size,
            dewarp_metrics=rendered.dewarp_metrics,
            kept_areas=rendered.kept_areas,
            rotation_degrees=stages.fix_orientation_filter.get_rotation(
                job.page.image_id
            ).degrees,
        )
        return job.output_path, info, tuple(written)


def _measured_post_deskew_angle(rendered: PipelineResult) -> float | None:
    """Return the post-dewarp rotation the pipeline measured, if it reported one."""
    angle = rendered.metadata.get("OUTPUT", {}).get("post_deskew_angle")
    return None if angle is None else float(angle)


def _dewarp_spec(rendered: PipelineResult, params: OutputParams) -> DewarpSpec | None:
    """Describe the dewarp that produced a rendered page, or None if unknown."""
    model = rendered.distortion_model
    if model is None and params.distortion_model.is_defined():
        model = params.distortion_model
    if model is None:
        return None
    return DewarpSpec(
        top=model.top,
        bottom=model.bottom,
        depth_perception=params.depth_perception,
        post_deskew_angle=applied_post_deskew_angle(params),
    )


def run_batch(
    stages: StageSequence,
    pages: Sequence[PageId],
    output_dir: Path,
    *,
    layout_direction: LayoutDirection = "LTR",
    default_dpi: float = DEFAULT_DPI,
    max_workers: int | None = None,
    on_progress: Callable[[BatchEvent], None] | None = None,
    cancel: Event | None = None,
    dpi_overrides: DpiOverrides | None = None,
    executor: ProcessPoolExecutor | None = None,
    tiff_compressions: TiffCompressions | None = None,
    file_labels: Mapping[Path, int] | None = None,
    end_stage: FilterStage = FilterStage.OUTPUT,
    worker_limit: Callable[[], int | None] | None = None,
    output_records: Mapping[PageId, PageOutputRecord] | None = None,
    black_on_white_detection: BlackOnWhiteDetection | None = None,
    page_lister: PageLister | None = None,
    keep_scans: bool | None = None,
    stage_list: Sequence[Stage] = DEFAULT_STAGES,
) -> BatchResult:
    """Process pages through the stages of ``stage_list`` up to ``end_stage``.

    With ``page_lister``, a batch that goes past Page Split first splits each
    image whose split is not settled and detects the geometry of the pages this
    gives, so a detected spread goes on as its halves.
    A :class:`PagesListed` event reports each change of the list, before any
    :class:`PageDetected` of the pages it brings, and the output files of the pages
    that left the list are deleted once every image is split.

    Geometry detection runs per page on the worker pool and fills ``stages``
    with each page's detected parameters. When Output is among the stages
    that run, rendering then reuses the same pool, whose workers receive the effective
    parameters of every page, defaults included, as JSON-compatible data, and
    write each page as a TIFF. A batch that does not run Output writes no files.

    A page whose ``output_records`` entry still matches its settings, its
    source file and its output files is not rendered again; it is reported as
    a :class:`PageDone` with :attr:`~PageDone.reused` set.

    Args:
        stages (StageSequence): Settings of the project; updated by detection.
        pages (Sequence[PageId]): Pages to process, in project order.
        output_dir (pathlib.Path): Directory for the output files; created if missing.
        layout_direction (str): Reading direction, for file names.
        default_dpi (float): Resolution for sources that do not define one.
        max_workers (int | None): Worker processes; defaults to the CPU count.
        on_progress (Callable[[PageDetected | PageDone | PageFailed], None] | None):
            Receives a
            :class:`PageDetected` per measured page, then a :class:`PageDone` or
            :class:`PageFailed` for every page that is attempted, from the calling
            thread.
        cancel (threading.Event | None): Setting it stops further pages from starting;
            pages already running finish and are reported.
        dpi_overrides (Mapping[ImageId, Dpi] | None): Project resolutions that win over
            each image file's; handed to the workers as plain data.
        executor (concurrent.futures.ProcessPoolExecutor | None):
            A pool from :func:`~scantailor.core.worker_pool.spawn_pool` to
            reuse across phases; ``max_workers`` must then be its size. It is
            left running. A private pool is used and closed when None.
        tiff_compressions (TiffCompressions | None): Methods for the written
            files, handed to the workers as plain data; the application settings
            as they are when the batch starts when None.
        file_labels (Mapping[pathlib.Path, int] | None):
            Stored output file labels of the
            sources, as in :func:`output_file_names`. No output may replace one of
            these files, so they include the sources outside this batch.
        end_stage (FilterStage): Last stage to run. Only Output renders.
        worker_limit (Callable[[], int | None] | None): Asked before each page is
            started for how many pages may run at once, at most ``max_workers``
            and at most as many as fit in memory
            (:func:`~scantailor.core.worker_pool.memory_worker_limit`). None, as the
            argument or the answer, means as many as fit.
        output_records (Mapping[PageId, PageOutputRecord] | None): Records of
            an earlier batch, as stored in
            :attr:`~scantailor.core.project.Project.output_records`; every page is
            rendered when None.
        black_on_white_detection (BlackOnWhiteDetection | None): Whether the
            workers measure each page's polarity, handed to them as plain
            data; the application settings as they are when the batch starts
            when None.
        page_lister (PageLister | None): Tells which images need the Page
            Split pass and which pages follow it, as
            :class:`~scantailor.core.propagation.ProjectPageLister` does. Called on the
            calling thread. The pages stay as given when None.
        keep_scans (bool | None): Whether to keep decoded scans in temporary files
            from the first pass to the second, while there is room; the
            application setting when None.
        stage_list (Sequence[Stage]): The stages that run, first to last. A
            stage left out stores nothing and its stored values are not applied.

    Returns:
        BatchResult: Written, failed and never-started pages.

    Raises:
        StageListError: If :func:`~scantailor.core.stages.plan` refuses
            ``stage_list`` for these pages.
    """
    stage_list = tuple(stage_list)
    running = checked_stages(
        pages, stages, PipelineOptions(stages=stage_list, end_stage=end_stage)
    )
    renders = FilterStage.OUTPUT in running
    result = BatchResult()
    compressions = (
        tiff_compressions or ApplicationSettings.get_instance().tiff_compressions
    )
    polarity = (
        black_on_white_detection
        or ApplicationSettings.get_instance().polarity_detection
    )

    # Every hash comes after geometry detection, and nothing later changes the
    # layout, so one snapshot of the shared page size serves the whole batch.
    @functools.cache
    def aggregate_mm() -> ContentSize:
        return stages.page_layout_filter.settings.get_aggregate_hard_size_mm()

    def params_hash(page: PageId) -> str:
        return output_params_hash(
            stages,
            page,
            dpi_override=(dpi_overrides or {}).get(page.image_id),
            default_dpi=default_dpi,
            tiff_compressions=compressions,
            aggregate_mm=aggregate_mm(),
            measures_polarity=polarity.output,
            stage_list=stage_list,
        )

    out_dir = Path(output_dir)

    def report(event: BatchEvent) -> None:
        if isinstance(event, PageDone):
            result.written[event.page] = event.path
            if event.reused:
                result.reused.append(event.page)
            if event.info is not None:
                result.render_info[event.page] = event.info
                if event.info.source_size is not None:
                    result.source_sizes[event.page.image_id] = event.info.source_size
                if event.info.distortion_model is not None:
                    stages.output_filter.store_distortion_model(
                        event.page, event.info.distortion_model
                    )
                if event.info.post_deskew_angle is not None:
                    stages.output_filter.settings.set_post_deskew_angle(
                        event.page, event.info.post_deskew_angle
                    )
                if event.info.auto_picture_zones is not None:
                    stages.output_filter.settings.replace_auto_picture_zones(
                        event.page, event.info.auto_picture_zones
                    )
                if event.info.black_on_white is not None:
                    stages.output_filter.settings.set_detected_black_on_white(
                        event.page, event.info.black_on_white
                    )
            if not event.reused:
                event = _record_output(result, event, params_hash(event.page), out_dir)
        elif isinstance(event, PageDetected):
            result.detected.append(event.page)
            if event.source_size is not None:
                result.source_sizes[event.page.image_id] = event.source_size
        elif isinstance(event, PageFailed):
            result.failed[event.page] = event.error
        if on_progress is not None:
            on_progress(event)

    workers = pool_size(max_workers)

    def price(batch_pages: Sequence[PageId]) -> int:
        return largest_page_bytes(
            stages, batch_pages, default_dpi, dpi_overrides, stage_list
        )

    page_bytes = price(pages)

    def running_limit() -> int:
        # Read anew for every page, so a batch slows down while other programs
        # need the memory and picks up once they are done.
        memory_limit = memory_worker_limit(workers, page_bytes)
        asked = None if worker_limit is None else worker_limit()
        return memory_limit if asked is None else min(asked, memory_limit)

    started = time.perf_counter()
    with logger.contextualize(stage="batch"):
        logger.info(
            "batch start: {} pages to {}, {} workers, {} at once by memory",
            len(pages),
            end_stage.name.lower(),
            workers,
            memory_worker_limit(workers, page_bytes),
        )
    delete_abandoned_scans()
    if keep_scans is None:
        keep_scans = ApplicationSettings.get_instance().keep_decoded_scans
    with ExitStack() as stack:
        # Entered before a private pool, so its workers end before the folder goes.
        folder = stack.enter_context(scan_folder()) if keep_scans and renders else None
        pool = executor or stack.enter_context(spawn_pool(workers))

        # Labels follow the pages as given, so a same-named source that the
        # Page Split pass drops does not move the labels of the others.
        labels = assign_output_file_labels(
            (page.image_id.file_path for page in pages), file_labels
        )
        detection = _Detection(
            stages=stages,
            default_dpi=default_dpi,
            dpi_overrides=dpi_overrides or {},
            end_stage=end_stage,
            stage_list=stage_list,
            black_on_white_detection=polarity,
            output_records=output_records or {},
            pool=pool,
            workers=workers,
            worker_limit=running_limit,
            cancel=cancel,
            report=report,
            result=result,
            scan_folder=folder,
        )
        detected: set[PageId] = set()
        if page_lister is not None and FilterStage.PAGE_SPLIT in running[:-1]:
            given = pages
            pages, detected = _split_images(detection, pages, page_lister)
            # A program with a page list of its own still has these pages, and can
            # measure one at any time until the batch ends.
            stack.enter_context(
                stages.page_layout_filter.settings.leave_out(
                    _pages_that_left(given, pages)
                )
            )
            if pages != given:
                page_bytes = price(pages)
            if result.replaced:
                _erase_replaced_outputs(
                    result.replaced, given, pages, out_dir, layout_direction, labels
                )
        detected.update(
            _detect_geometry(
                detection, [page for page in pages if page not in detected]
            )
        )
        ready = [page for page in pages if page in detected]
        if folder is not None:
            with logger.contextualize(stage="batch"):
                logger.info("decoded scans kept: {}", len(list(folder.glob("*"))))
        if renders:
            names = output_file_names(pages, layout_direction, labels)
            ready = _fail_pages_that_would_replace_a_scan(
                {
                    page: _files_to_write(stages, page, out_dir, names[page])
                    for page in ready
                },
                labels,
                report,
            )
            ready = _keep_unchanged_outputs(
                ready, output_records or {}, names, out_dir, params_hash, report, result
            )
            # The workers hold only the pages they render and would size them
            # against each other alone; held at the batch's page size, a page
            # rendered again matches the pages that were kept.
            defaults = collect_stage_defaults(stages)
            defaults["page_layout_frozen_aggregate_size"] = aggregate_mm().model_dump(
                mode="json"
            )
            # A detected angle makes the sheet larger than the first price allows
            # for when the content fills the page.
            page_bytes = max(page_bytes, price(ready))
            _render_ready_pages(
                ready,
                _PhaseConfig(
                    token=uuid.uuid4().hex,
                    settings=_pack_settings(
                        defaults, collect_effective_stage_params(stages, ready)
                    ),
                    default_dpi=default_dpi,
                    tiff_compressions=compressions,
                    black_on_white_detection=polarity,
                    stage_list=stage_list,
                ),
                names,
                out_dir,
                dpi_overrides or {},
                pool,
                workers,
                running_limit,
                cancel,
                report,
                result,
                folder,
                detection.polarities,
            )
    with logger.contextualize(stage="batch"):
        logger.info(
            "batch end: {}", _batch_summary(result, time.perf_counter() - started)
        )
    return result


def _split_images(
    detection: _Detection, pages: Sequence[PageId], page_lister: PageLister
) -> tuple[list[PageId], set[PageId]]:
    """Split each unsettled image, detect its pages and list what follows.

    The pages of settled images are left to :func:`_detect_geometry`, and so is a
    page that ``page_lister`` lists and the worker did not measure.

    Returns:
        tuple[list[PageId], set[PageId]]: The pages the later stages process, in
            order, and those of them that are detected already.
    """
    stages, result = detection.stages, detection.result
    pages_of = _by_image(pages)
    unsettled = [
        image_id for image_id in pages_of if not page_lister.is_settled(image_id)
    ]
    waiting = set(unsettled)
    settled = [page for page in pages if page.image_id not in waiting]
    settled_pages = _by_image(page_lister.pages_after_split(settled))
    regrown = {
        image_id: listed
        for image_id, listed in settled_pages.items()
        if listed != pages_of[image_id]
    }
    detected: set[PageId] = set()

    def kept_pages() -> list[PageId]:
        gone = {*result.failed, *result.cancelled}
        return [page for page in pages if page not in gone]

    def report_list() -> None:
        listed = substitute_pages(kept_pages(), regrown)
        detection.report(PagesListed(tuple(listed)))

    if regrown:
        report_list()

    def on_found(page: PageId, found: _SplitOutcome) -> None:
        given = pages_of[page.image_id]
        apply_stage_params(stages, _load_entries(found.split))
        listed = page_lister.pages_after_split(given)
        if listed != given:
            regrown[page.image_id] = listed
            report_list()
        for listed_page in listed:
            if listed_page in found.detected:
                params, polarity = found.detected[listed_page]
                apply_stage_params(stages, _load_entries(params))
                detected.add(listed_page)
                detection.polarities[listed_page] = polarity
                detection.report(PageDetected(listed_page, found.source_size))

    detection.run(
        _split_and_detect_image,
        {pages_of[image_id][0]: pages_of[image_id] for image_id in unsettled},
        [
            PageId(image_id=image_id, sub_page=sub_page)
            for image_id in unsettled
            for sub_page in SubPage
        ],
        on_found,
    )
    kept = kept_pages()
    listed = substitute_pages(kept, regrown)
    still_listed = set(listed)
    result.replaced = [page for page in kept if page not in still_listed]
    return listed, detected


def _pages_that_left(given: Sequence[PageId], listed: Iterable[PageId]) -> set[PageId]:
    """List what Page Split's new pages took the place of.

    That includes a half that is not in the batch, when its image becomes one page.
    An image that failed has no new pages, so none of its pages left.
    """
    pages_of = _by_image(given)
    return {
        page
        for image_id, pages in _by_image(listed).items()
        if pages != pages_of[image_id]
        for page in (PageId(image_id=image_id, sub_page=half) for half in SubPage)
        if page not in pages
    }


def _by_image(pages: Iterable[PageId]) -> dict[ImageId, list[PageId]]:
    """Group pages by image, each in the order it is first met."""
    pages_of: dict[ImageId, list[PageId]] = {}
    for page in pages:
        pages_of.setdefault(page.image_id, []).append(page)
    return pages_of


def _erase_replaced_outputs(
    replaced: Sequence[PageId],
    given: Sequence[PageId],
    pages: Sequence[PageId],
    output_dir: Path,
    layout_direction: LayoutDirection,
    file_labels: Mapping[Path, int],
) -> None:
    """Delete the output files of pages Page Split replaced, sparing the new pages'.

    :func:`erase_output_files` tries every name a removed page could have had,
    which includes the names of its image's new pages, so those files and
    the source images are passed as ``keep``. ``given`` is the batch's page
    list before Page Split and ``pages`` the list after it. ``file_labels`` has
    every source image of the project, also those outside this batch.
    """
    new_names = output_file_names(pages, layout_direction, file_labels).values()
    folders = (output_dir, *(output_dir / layer for layer in _SPLIT_LAYER_DIRS))
    keep = [folder / name for folder in folders for name in new_names]
    keep += file_labels
    deleted = erase_output_files(
        replaced,
        output_dir,
        given,
        layout_direction,
        keep=keep,
        file_labels=file_labels,
    )
    for path in deleted:
        logger.info("deleted {}: Page Split replaced its page", path)


def _files_to_write(
    stages: StageSequence, page: PageId, output_dir: Path, name: str
) -> list[Path]:
    """List the output file of a page and those of its layers, if it has any."""
    params = RenderParams.from_params(stages.output_filter.get_params(page))
    layers = _SPLIT_LAYER_DIRS if params.split_output else ()
    return [output_dir / name, *(output_dir / layer / name for layer in layers)]


def _fail_pages_that_would_replace_a_scan(
    files: Mapping[PageId, Sequence[Path]],
    scans: Iterable[Path],
    report: Callable[[BatchEvent], None],
) -> list[PageId]:
    """Report the pages with a file that is a scan as failed; return the rest."""
    replaced = in_the_place_of(chain.from_iterable(files.values()), scans)
    writable: list[PageId] = []
    for page, paths in files.items():
        scan = next((path for path in paths if path in replaced), None)
        if scan is not None:
            error = (
                f"Not written, because it would replace the scan {scan}. "
                "The project needs another output folder."
            )
            report(PageFailed(page, error))
        else:
            writable.append(page)
    return writable


def _keep_unchanged_outputs(
    ready: Sequence[PageId],
    records: Mapping[PageId, PageOutputRecord],
    names: Mapping[PageId, str],
    output_dir: Path,
    params_hash: Callable[[PageId], str],
    report: Callable[[BatchEvent], None],
    result: BatchResult,
) -> list[PageId]:
    """Report the pages whose output files can be kept; return the rest.

    Returns:
        list[PageId]: Pages that need rendering, in project order.
    """
    to_render: list[PageId] = []
    for page in ready:
        record = records.get(page)
        if record is None or not is_reusable(
            record, params_hash(page), output_dir, names[page]
        ):
            to_render.append(page)
            continue
        result.output_records[page] = record
        files = tuple(output_dir / key for key in record.files)
        report(
            PageDone(
                page, output_dir / names[page], files=files, reused=True, record=record
            )
        )
    return to_render


def _record_output(
    result: BatchResult, done: PageDone, params_hash: str, output_dir: Path
) -> PageDone:
    """Remember what a rendered page's files came from, or forget a stale record.

    Returns:
        PageDone: ``done`` with its record.
    """
    metrics = None if done.info is None else done.info.dewarp_metrics
    record = build_record(done.page, params_hash, output_dir, done.files, metrics)
    if record is None:
        result.output_records.pop(done.page, None)
    else:
        result.output_records[done.page] = record
    return replace(done, record=record)


def _render_ready_pages(
    ready: Sequence[PageId],
    config: _PhaseConfig,
    names: Mapping[PageId, str],
    output_dir: Path,
    dpi_overrides: DpiOverrides,
    pool: ProcessPoolExecutor,
    workers: int,
    worker_limit: Callable[[], int | None] | None,
    cancel: Event | None,
    report: Callable[[BatchEvent], None],
    result: BatchResult,
    scan_folder: Path | None,
    polarities: Mapping[PageId, MeasuredPolarity | None],
) -> None:
    """Render the measured pages on the pool and write each one as a TIFF.

    Args:
        ready (Sequence[PageId]): Pages to render, in project order.
        config (_PhaseConfig): Settings handed to the workers.
        names (Mapping[PageId, str]): Output file name of every page.
        output_dir (pathlib.Path): Directory for the output files.
        dpi_overrides (DpiOverrides): Project resolutions of the images.
        pool (concurrent.futures.ProcessPoolExecutor): Workers to render on.
        workers (int): Size of ``pool``.
        worker_limit (Callable[[], int | None] | None): Live limit on the pages
            rendered at once, as in :func:`run_pool`.
        cancel (threading.Event | None): Stops further pages from starting.
        report (Callable[[BatchEvent], None]): Receives a :class:`PageDone` or
            :class:`PageFailed` per attempted page.
        result (BatchResult): Gets the pages never started.
        scan_folder (pathlib.Path | None): Where detection kept scans.
        polarities (Mapping[PageId, MeasuredPolarity | None]): What detection
            measured on the pages.
    """
    jobs = [
        _PageJob(
            page,
            config,
            output_dir / names[page],
            dpi_overrides.get(page.image_id),
            scan_folder=scan_folder,
            polarity=polarities.get(page),
        )
        for page in ready
    ]

    def on_outcome(
        job: _PageJob,
        rendered: tuple[Path, RenderInfo, tuple[Path, ...]] | None,
        error: BaseException | None,
    ) -> None:
        if rendered is not None:
            path, info, files = rendered
            report(PageDone(job.page, path, info, files))
        else:
            error = error or RuntimeError("no result")
            _log_page_failure(job.page, "render", error)
            report(PageFailed(job.page, _describe(error)))

    unscheduled = run_pool(
        _render_page,
        jobs,
        on_outcome,
        max_workers=workers,
        cancel=cancel,
        executor=pool,
        name_job=_job_page_name,
        worker_limit=worker_limit,
    )
    result.cancelled.extend(job.page for job in unscheduled)


def _batch_summary(result: BatchResult, seconds: float) -> str:
    """Count a batch's outcomes and name its slowest page, for the log."""
    kept = f"{len(result.reused)} kept, " if result.reused else ""
    text = (
        f"{len(result.detected)} detected, "
        f"{len(result.written) - len(result.reused)} written, {kept}"
        f"{len(result.failed)} failed, "
        f"{len(result.cancelled)} cancelled in {seconds:.1f} s"
    )
    timings = {page: info.seconds for page, info in result.render_info.items()}
    if timings:
        slowest = max(timings, key=timings.__getitem__)
        text += (
            f" (median page {statistics.median(timings.values()):.1f} s, "
            f"slowest {page_name(slowest)} {timings[slowest]:.1f} s)"
        )
    return text
