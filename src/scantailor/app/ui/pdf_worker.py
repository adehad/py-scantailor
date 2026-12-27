"""PDF import and export work that runs on a worker thread."""

import os
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import pypdfium2 as pdfium
import shiboken6
from loguru import logger
from PySide6 import QtCore

from scantailor.app.ui.plugin_documents import describe_document
from scantailor.core.models import Dpi, PageId
from scantailor.core.pdf_export import BilevelCodec, export_pdf
from scantailor.core.pdf_import import import_pdf
from scantailor.core.pdf_pool import PdfCancelled
from scantailor.core.pdf_source import SOURCE_FILE_NAME, PdfSource
from scantailor.core.plugins.runner import StepProgress
from scantailor.core.plugins.steps import StepsRun, raise_for_problem
from scantailor.core.plugins.words import add_words
from scantailor.core.project import LayoutDirection
from scantailor.core.text_geometry import TextGeometry, TextLayerJob
from scantailor.core.text_layer import DewarpSpec, TextLayer, build_text_layers
from scantailor.core.transformation import ImageTransformation
from scantailor.core.worker_pool import pool_size, spawn_pool

__all__ = ["SOURCE_FILE_NAME", "PdfSource"]

# Spawning workers costs seconds, which a short document never earns back.
_POOL_MIN_PAGES = 8

Report = Callable[[int, int, str], None]
Work = Callable[[Report, threading.Event], object]


@dataclass(frozen=True)
class ImportedPdf:
    """Result of ``import_pdf_pages``.

    Attributes:
        source: Mapping of the rendered images to PDF pages.
        images: The rendered image files in page order.
    """

    source: PdfSource
    images: list[Path]


def import_pdf_pages(
    pdf_path: Path,
    out_dir: Path,
    dpi: int,
    report: Report,
    cancel: threading.Event,
    *,
    first_page: int = 1,
    last_page: int | None = None,
    clear_existing: bool = False,
) -> ImportedPdf:
    """Render a PDF's pages into ``out_dir`` and record where the images came from.

    Pages are rendered beside ``out_dir`` and moved in only when all are done,
    so a cancel leaves the folder, and any earlier import in it, as it was.

    Args:
        pdf_path (Path): Source PDF.
        out_dir (Path): Directory for the page images.
        dpi (int): Rendering resolution.
        report (Report): Receives ``(done, total, text)``.
        cancel (threading.Event): Set to stop and discard the result.
        first_page (int): First page to render, one-based.
        last_page (int | None): Last page to render, one-based and inclusive;
            None renders to the end.
        clear_existing (bool): Replace the rendered pages already in ``out_dir``
            rather than keeping them; see ``core.pdf_import.import_pdf``.

    Returns:
        ImportedPdf: The images and their mapping, which the project stores.

    Raises:
        PdfCancelled: If ``cancel`` was set.
        ValueError: If the PDF is unreadable, has no pages, or the page range
            is outside it.
    """
    selected = range(
        first_page - 1, _page_count(pdf_path) if last_page is None else last_page
    )
    report(0, len(selected), "Rendering")
    with ExitStack() as stack:
        pool = _pool_if_worth_it(stack, len(selected))
        images = import_pdf(
            pdf_path,
            out_dir,
            dpi,
            first_page=first_page,
            last_page=last_page,
            clear_existing=clear_existing,
            executor=pool,
            cancel=cancel,
            on_page=lambda done, count: report(done, count, "Rendering"),
        )
    source = PdfSource(
        pdf_path=pdf_path,
        dpi=dpi,
        pages_dir=out_dir,
        pages={
            image.name: index for index, image in zip(selected, images, strict=True)
        },
    )
    return ImportedPdf(source, images)


def _page_count(pdf_path: Path) -> int:
    try:
        document = pdfium.PdfDocument(str(pdf_path))
    except pdfium.PdfiumError:
        return 0
    try:
        return len(document)
    finally:
        document.close()


@dataclass(frozen=True)
class TextRequest:
    """What is needed to carry one page's source text over.

    Attributes:
        page_index: Zero-based page of the source PDF.
        transformation: Source pixels to output pixels.
        output_dpi: Resolution of the output image.
        dewarped: True when the output was dewarped.
        dewarp: How it was dewarped; without it a dewarped page has no text.
    """

    page_index: int
    transformation: ImageTransformation
    output_dpi: Dpi
    dewarped: bool
    dewarp: DewarpSpec | None = None


@dataclass(frozen=True)
class StoredTextRequest:
    """Like ``TextRequest``, from geometry that was saved with the project.

    Attributes:
        page_index: Zero-based page of the source PDF.
        geometry: How the output page relates to its source page.
    """

    page_index: int
    geometry: TextGeometry


@dataclass(frozen=True)
class PagePlan:
    """One output page of the PDF.

    Attributes:
        image: The processed output image.
        dpi: Its resolution, horizontal and vertical.
        text: Source text to carry over, or None.
        source: The PDF that rendered the page; required for ``text``.
    """

    image: Path
    dpi: tuple[float, float]
    text: TextRequest | StoredTextRequest | None = None
    source: PdfSource | None = None


@dataclass(frozen=True)
class PdfExportRequest:
    """Everything the export needs, as plain data captured on the GUI thread.

    Attributes:
        pages: Output pages in order.
        out_path: Destination PDF.
        bilevel_codec: Codec of black and white pages.
        jpeg_quality: JPEG quality of grey and colour pages.
        sources: The PDFs the project's pages came from. None of them is ever
            overwritten. Bookmarks and page labels are carried over only when
            there is exactly one.
        carry_text: Whether to carry the source text onto the pages.
        layout_direction: Reading direction of the project.
        steps: Plugins to run on the pages first, or None.
        step_files: Output file of every page, for the plugins.
    """

    pages: list[PagePlan]
    out_path: Path
    bilevel_codec: BilevelCodec = "jbig2"
    jpeg_quality: int = 85
    sources: list[PdfSource] = field(default_factory=list)
    carry_text: bool = True
    layout_direction: LayoutDirection = "LTR"
    steps: StepsRun | None = None
    step_files: Mapping[PageId, Path] = field(default_factory=dict)


@dataclass
class PdfExportResult:
    """Outcome of ``export_pdf_pages``.

    Attributes:
        out_path: The written PDF.
        pages: Number of pages written.
        text_pages: Number of pages that carry a text layer.
        plugin_failures: Number of pages a plugin failed on.
        plugin_documents: What to tell the user about the files plugins wrote.
    """

    out_path: Path
    pages: int = 0
    text_pages: int = field(default=0)
    plugin_failures: int = 0
    plugin_documents: tuple[str, ...] = ()


def export_pdf_pages(
    request: PdfExportRequest, report: Report, cancel: threading.Event
) -> PdfExportResult:
    """Build the text layers and write the PDF.

    The PDF is written beside its destination and moved into place only when
    the export was not cancelled, so a cancel never leaves a partial file or
    replaces an earlier one.

    Args:
        request (PdfExportRequest): The pages and options.
        report (Report): Receives ``(done, total, text)``: while pages are
            encoded on a pool, while each is added to the PDF, and when it is saved.
        cancel (threading.Event): Set to stop; checked between pages and before
            the file is moved into place.

    Returns:
        PdfExportResult: Page and text layer counts.

    Raises:
        PdfCancelled: If ``cancel`` was set.
        ValueError: If the destination is one of the source PDFs.
        PluginError: If a plugin cannot start.
    """
    if any(_same_file(request.out_path, source.pdf_path) for source in request.sources):
        msg = "The output would replace a source PDF; choose another file name"
        raise ValueError(msg)
    total = len(request.pages)
    report(0, total, "Reading text")
    with ExitStack() as stack:
        pool = _pool_if_worth_it(stack, total)
        layers = _text_layers_of(request, pool)
        failures, documents = 0, ()
        if request.steps is not None:
            layers, failures, documents = _with_words(
                request, layers, request.steps, report
            )
        if cancel.is_set():
            raise PdfCancelled
        carries_text = any(layer is not None for layer in layers)
        _write_pdf(request, layers if carries_text else None, pool, cancel, report)
    logger.info("Exported {} pages to {}", total, request.out_path)
    return PdfExportResult(
        request.out_path,
        total,
        sum(layer is not None for layer in layers),
        failures,
        documents,
    )


def _with_words(
    request: PdfExportRequest,
    layers: list[TextLayer | None],
    steps: StepsRun,
    report: Report,
) -> tuple[list[TextLayer | None], int, tuple[str, ...]]:
    def show(number: int, progress: StepProgress) -> None:
        text = progress.describe(steps.runners[number].plugin.name)
        busy = progress.starting or progress.writing
        report(*((0, 0) if busy else (progress.done, progress.total)), text)

    pages = [(page.image, page.dpi) for page in request.pages]
    results = steps.run_book(request.step_files, show)
    raise_for_problem(results)
    failed = {image for result in results for image in result.failed}
    documents = [
        text
        for runner, result in zip(steps.runners, results, strict=True)
        for text in describe_document(runner.plugin.name, result.document)
    ]
    return add_words(pages, layers, results), len(failed), tuple(documents)


def _pool_if_worth_it(stack: ExitStack, pages: int) -> ProcessPoolExecutor | None:
    if pages < _POOL_MIN_PAGES:
        return None
    return stack.enter_context(spawn_pool(pool_size(None)))


def _write_pdf(
    request: PdfExportRequest,
    layers: list[TextLayer | None] | None,
    pool: ProcessPoolExecutor | None,
    cancel: threading.Event,
    report: Report,
) -> None:
    partial = request.out_path.with_name(request.out_path.name + ".part")
    try:
        export_pdf(
            [(page.image, page.dpi) for page in request.pages],
            partial,
            bilevel_codec=request.bilevel_codec,
            colour_quality=request.jpeg_quality,
            text_layers=layers,
            executor=pool,
            cancel=cancel,
            on_progress=report,
            outline_source=_outline_source(request),
            layout_direction=request.layout_direction,
        )
        if cancel.is_set():
            raise PdfCancelled
        os.replace(partial, request.out_path)
    finally:
        partial.unlink(missing_ok=True)


def _outline_source(request: PdfExportRequest) -> Path | None:
    if len(request.sources) != 1:
        return None
    source = request.sources[0]
    return source.pdf_path if source.is_available else None


def _text_layers_of(
    request: PdfExportRequest, pool: ProcessPoolExecutor | None
) -> list[TextLayer | None]:
    jobs: list[TextLayerJob] = []
    positions: list[int] = []
    for position, page in enumerate(request.pages):
        if not request.carry_text or page.text is None or page.source is None:
            continue
        if not page.source.is_available:
            continue
        jobs.append(_text_job(page.source, page.text))
        positions.append(position)
    built = build_text_layers(jobs, executor=pool)
    layers: list[TextLayer | None] = [None] * len(request.pages)
    for position, layer in zip(positions, built, strict=True):
        layers[position] = layer
    return layers


def _text_job(source: PdfSource, text: TextRequest | StoredTextRequest) -> TextLayerJob:
    source_dpi = Dpi.uniform(source.dpi)
    if isinstance(text, StoredTextRequest):
        return text.geometry.job(source.pdf_path, text.page_index, source_dpi)
    return TextLayerJob.of(
        source.pdf_path,
        text.page_index,
        text.transformation,
        source_dpi,
        text.output_dpi,
        dewarped=text.dewarped,
        dewarp=text.dewarp,
    )


def _same_file(first: Path, second: Path) -> bool:
    return os.path.normcase(first.resolve()) == os.path.normcase(second.resolve())


class _Worker(QtCore.QObject):
    progress = QtCore.Signal(int, int, str)
    done = QtCore.Signal(object)
    cancelled = QtCore.Signal()
    failed = QtCore.Signal(str)

    def __init__(self, work: Work, cancel: threading.Event) -> None:
        super().__init__()
        self._work = work
        self._cancel = cancel

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = self._work(self.progress.emit, self._cancel)
        except PdfCancelled:
            self.cancelled.emit()
        except Exception as error:
            logger.exception("PDF job failed")
            self.failed.emit(f"{type(error).__name__}: {error}")
        else:
            self.done.emit(result)


class PdfJob(QtCore.QObject):
    """Runs one piece of work on its own thread and reports it as signals.

    Signals:
        progress: Args: done (int), total (int), text (str).
        finished: The work returned. Args: result (object).
        cancelled: The work stopped after ``cancel``.
        failed: The work raised. Args: message (str).
    """

    progress = QtCore.Signal(int, int, str)
    finished = QtCore.Signal(object)
    cancelled = QtCore.Signal()
    failed = QtCore.Signal(str)

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        """Create an idle job.

        Args:
            parent (QtCore.QObject | None): Owner of the job.
        """
        super().__init__(parent)
        self._thread: QtCore.QThread | None = None
        self._worker: _Worker | None = None
        self._cancel = threading.Event()
        self._outcome: tuple[str, object] | None = None

    @property
    def is_running(self) -> bool:
        """Whether the work has started and its thread has not ended."""
        return self._thread is not None

    def start(self, work: Work) -> None:
        """Run ``work(report, cancel)`` on a new thread.

        Args:
            work (Work): Called on the worker thread; it must not touch widgets.

        Raises:
            RuntimeError: If the job is already running.
        """
        if self.is_running:
            msg = "The job is already running"
            raise RuntimeError(msg)
        self._cancel = threading.Event()
        self._outcome = None
        worker = _Worker(work, self._cancel)
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self.progress)
        worker.done.connect(lambda result: self._record("done", result))
        worker.cancelled.connect(lambda: self._record("cancelled", None))
        worker.failed.connect(lambda message: self._record("failed", message))
        # Direct, so the thread ends even while the GUI thread blocks in wait().
        direct = QtCore.Qt.ConnectionType.DirectConnection
        for signal in (worker.done, worker.cancelled, worker.failed):
            signal.connect(thread.quit, direct)
        thread.finished.connect(self._on_thread_finished)
        self._worker, self._thread = worker, thread
        thread.start()

    def cancel(self) -> None:
        """Ask the work to stop; it ends at its next check."""
        self._cancel.set()

    def wait(self, timeout_ms: int = -1) -> bool:
        """Block until the thread has ended and its outcome was delivered.

        Args:
            timeout_ms (int): Longest wait in milliseconds; negative waits forever.

        Returns:
            bool: True if the job is not running afterwards.
        """
        thread = self._thread
        if thread is None:
            return True
        if not thread.wait(QtCore.QDeadlineTimer(timeout_ms)):
            return False
        QtCore.QCoreApplication.sendPostedEvents(self)
        return not self.is_running

    def _record(self, kind: str, payload: object) -> None:
        self._outcome = (kind, payload)

    def _on_thread_finished(self) -> None:
        thread, worker = self._thread, self._worker
        self._thread = self._worker = None
        outcome, self._outcome = self._outcome, None
        if thread is not None:
            # finished is emitted before the thread runs its last deferred deletes
            # and exits, so a deleteLater() on the worker would race this thread
            # for the object. Once the thread has ended, delete it here instead.
            thread.wait()
            thread.deleteLater()
        if worker is not None:
            shiboken6.delete(worker)
        kind, payload = outcome or ("failed", "The job stopped unexpectedly")
        if kind == "done":
            self.finished.emit(payload)
        elif kind == "cancelled":
            self.cancelled.emit()
        else:
            self.failed.emit(str(payload))
