"""Send output pages to the plugin of one step."""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Timer
from typing import Any

from loguru import logger
from scantailor_plugin import Line, PluginError
from scantailor_plugin.client import PluginExitedError, PluginProcess
from scantailor_plugin.manifest import WORDS
from scantailor_plugin.models import read_debug_images
from scantailor_plugin.settings import check_settings

from scantailor.core.debug_images import DebugImages
from scantailor.core.image_io import ImageLoadError
from scantailor.core.plugins.cache import ResultCache
from scantailor.core.plugins.document import DocumentFolder, DocumentResult
from scantailor.core.plugins.environments import Stopper
from scantailor.core.plugins.pages import page_of
from scantailor.core.plugins.registry import PluginRegistry, RegisteredPlugin
from scantailor.core.project import FileStamp

RUNNABLE_KINDS = frozenset({WORDS})
_MOST_STARTS = 2
_SLOW_PAGE_SECONDS = 60


@dataclass(frozen=True)
class StepProgress:
    """How far a step is.

    Attributes:
        done: Pages finished, including failed ones.
        total: Pages to read.
        starting: Whether the plugin is loading, which can take a while.
        writing: Whether it is writing its files for the whole book.
        image: The page that just finished, or None while the plugin loads.
        error: Why that page has no result, or empty when it has one.
    """

    done: int
    total: int
    starting: bool = False
    writing: bool = False
    image: Path | None = None
    error: str = ""

    def describe(self, plugin: str) -> str:
        """Say how far the step is, for a log or a progress window.

        Args:
            plugin (str): The plugin's name.

        Returns:
            str: A few words, not translated.
        """
        if self.starting:
            return f"Starting {plugin}"
        if self.writing:
            return f"{plugin} is writing files"
        return f"{plugin}: {self.done} of {self.total} pages"


@dataclass
class StepResult:
    """The outcome of a step.

    Attributes:
        lines: What was found, by output file.
        failed: Why a page has no result, by output file.
        cancelled: Whether the step was stopped before its last page.
        problem: Why the plugin could not run at all, or empty.
        document: What became of its files for the whole book, or None when it had
            none to write.
    """

    lines: dict[Path, list[Line]] = field(default_factory=dict)
    failed: dict[Path, str] = field(default_factory=dict)
    cancelled: bool = False
    problem: str = ""
    document: DocumentResult | None = None

    @property
    def empty(self) -> list[Path]:
        """The pages on which the plugin found nothing."""
        return [image for image, lines in self.lines.items() if not lines]


class StepRunner:
    """Runs one plugin over pages in order, in one process at a time.

    The plugin starts when a page has no saved result, when its debug images are
    wanted, or when it has files to write. It starts once more after it stopped.
    """

    def __init__(
        self,
        plugin: RegisteredPlugin,
        chosen: Mapping[str, Any],
        output_directory: Path,
        required: Mapping[str, Any] | None = None,
        timer: Callable[[float, Callable[[], None]], Timer] = Timer,
    ) -> None:
        """Prepare a run.

        Args:
            plugin (RegisteredPlugin): The plugin, which must be enabled.
            chosen (Mapping[str, Any]): The project's settings. A value this version
                of the plugin does not accept gives way to the default.
            output_directory (pathlib.Path): The project's output folder.
            required (Mapping[str, Any] | None): Settings over those, all of which
                must be valid.
            timer (Callable[[float, Callable[[], None]], threading.Timer]): Makes a
                timer that calls a function after some seconds.

        Raises:
            PluginError: When this version cannot run the plugin, or a required
                setting is not valid.
        """
        self._chosen = chosen
        self._required = required or {}
        self._output_directory = output_directory
        self._process: PluginProcess | None = None
        self._starts = 0
        self._stopper = Stopper()
        self._timer = timer
        self._use(plugin)

    @property
    def plugin(self) -> RegisteredPlugin:
        """The plugin, as it last described itself."""
        return self._plugin

    def _use(self, plugin: RegisteredPlugin) -> None:
        manifest = plugin.manifest
        if manifest is None:
            raise PluginError(f"the plugin {plugin.id!r} is not enabled")
        if manifest.kind not in RUNNABLE_KINDS:
            raise PluginError(
                f"this version cannot run the plugin {plugin.id!r}, whose kind is "
                f"{manifest.kind!r}"
            )
        plugin.warn_of_left_out_settings(self._chosen)
        self._plugin = plugin
        self._settings = check_settings(
            manifest.settings,
            plugin.settings_for(self._chosen) | dict(self._required),
        )
        self._cache = ResultCache(
            self._output_directory, plugin.folder, manifest, self._settings
        )

    def run(
        self,
        images: Sequence[Path],
        on_progress: Callable[[StepProgress], None] = lambda _: None,
        debug: DebugImages | None = None,
        numbers: Mapping[Path, int] | None = None,
    ) -> StepResult:
        """Read pages, taking saved results where they still apply.

        Args:
            images (Sequence[pathlib.Path]): Output files, in book order.
            on_progress (Callable[[StepProgress], None]): Called on this thread
                before the plugin starts and after each page.
            debug (DebugImages | None): Receives the images the plugin draws of its
                own steps, also of a page it fails on. Saved results are not used
                then, because the plugin has to run to draw them.
            numbers (Mapping[pathlib.Path, int] | None): The place of each page in the
                project, from 1. None counts the images.

        Returns:
            StepResult: What was found and what failed. A failed page does not stop
                the others.
        """
        with self._outcome() as result:
            self._read_all(_numbered(images, numbers), result, on_progress, debug)
        return result

    def run_book(
        self,
        images: Sequence[Path],
        on_progress: Callable[[StepProgress], None] = lambda _: None,
        numbers: Mapping[Path, int] | None = None,
    ) -> StepResult:
        """Read every page of the step, then have the plugin write its files.

        Args:
            images (Sequence[pathlib.Path]): Output files of those pages, in book order.
            on_progress (Callable[[StepProgress], None]): As for ``run``. Also called
                before the plugin writes.
            numbers (Mapping[pathlib.Path, int] | None): As for ``run``.

        Returns:
            StepResult: As for ``run``, with what became of the files.
        """
        with self._outcome() as result:
            numbered = _numbered(images, numbers)
            self._read_all(numbered, result, on_progress, None)
            if not self._stopper.is_stopped:
                total = len(numbered)
                result.document = self._update_document(
                    numbered,
                    result,
                    lambda: on_progress(StepProgress(total, total, writing=True)),
                )
        return result

    @contextmanager
    def _outcome(self) -> Iterator[StepResult]:
        """Collect a result, and end the plugin afterwards."""
        result = StepResult()
        try:
            yield result
        except PluginError as error:
            if not self._stopper.is_stopped:
                logger.warning("{} cannot run: {}", self._plugin.id, error)
                result.problem = str(error)
        finally:
            self._stop()
        result.cancelled = self._stopper.is_stopped

    def _read_all(
        self,
        images: Mapping[Path, int],
        result: StepResult,
        on_progress: Callable[[StepProgress], None],
        debug: DebugImages | None,
    ) -> None:
        total = len(images)
        saved = {} if debug is not None else self._find_saved(images)
        if len(saved) < len(images) and not self._stopper.is_stopped:
            on_progress(StepProgress(0, total, starting=True))
            if self._start_first():
                saved = {} if debug is not None else self._find_saved(images)
        for done, (image, number) in enumerate(images.items()):
            if self._stopper.is_stopped:
                break
            if image in saved:
                result.lines[image] = saved[image]
            else:
                progress = StepProgress(done, total, starting=True)
                before = partial(on_progress, progress)
                self._read(image, number, result, before, debug)
            if not self._stopper.is_stopped:
                error = result.failed.get(image, "")
                on_progress(StepProgress(done + 1, total, image=image, error=error))

    def cancel(self) -> None:
        """End the plugin and the run. Safe to call from another thread."""
        self._stopper.stop()

    def _find_saved(self, images: Iterable[Path]) -> dict[Path, list[Line]]:
        found = ((image, self._cache.find(image)) for image in images)
        return {image: lines for image, lines in found if lines is not None}

    def _read(
        self,
        image: Path,
        number: int,
        result: StepResult,
        before_start: Callable[[], None],
        debug: DebugImages | None,
    ) -> None:
        try:
            page, stamp = page_of(image, number), FileStamp.of(image)
        except (OSError, ImageLoadError) as error:
            return self._fail(image, error, result)
        if stamp is None:
            return self._fail(image, "the file cannot be read", result)
        try:
            process = self._running(before_start)
            with _debug_folder(debug) as folder, self._watch(image):
                page = page.model_copy(update={"debug_folder": folder})
                lines = process.find_words(page, self._settings)
        except PluginError as error:
            if isinstance(error, PluginExitedError):
                self._stop()
            return self._fail(image, error, result)
        result.lines[image] = lines
        try:
            self._cache.save(image, stamp, lines)
        except OSError as error:
            logger.warning("Cannot save the result of {}: {}", image.name, error)

    @contextmanager
    def _watch(self, image: Path) -> Iterator[None]:
        """Name a page in the log when the plugin takes long, or hangs, on it."""

        def warn() -> None:
            logger.warning(
                "{} is still working on {} after {} seconds",
                self._plugin.id,
                image.name,
                _SLOW_PAGE_SECONDS,
            )

        timer = self._timer(_SLOW_PAGE_SECONDS, warn)
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()

    def _update_document(
        self,
        images: Mapping[Path, int],
        result: StepResult,
        before_write: Callable[[], None],
    ) -> DocumentResult | None:
        """Have the plugin write its files, with a failed page as one without words.

        A page whose file cannot be read is left out. A plugin that was given up on
        writes none, because most of the book's words may be missing then.
        """
        manifest = self._plugin.manifest
        if manifest is None or not manifest.writes_document:
            return None
        words = [
            (image, number, result.lines.get(image, []))
            for image, number in images.items()
        ]

        def write(folder: Path) -> None:
            before_write()
            process = self._running(lambda: None)
            pages = []
            for image, number, lines in words:
                try:
                    pages.append((page_of(image, number), lines))
                except (OSError, ImageLoadError) as error:
                    logger.warning("Left {} out of the book: {}", image.name, error)
            try:
                process.write_document(pages, folder, self._settings)
            except PluginExitedError:
                self._stop()
                raise

        folder = DocumentFolder(
            self._output_directory, self._cache.folder, self._plugin.id
        )
        try:
            return folder.update(words, self._cache.fingerprint, write)
        except (PluginError, OSError) as error:
            if self._stopper.is_stopped:
                return None
            logger.warning("{} wrote no files: {}", self._plugin.id, error)
            return DocumentResult(error=str(error))

    def _fail(self, image: Path, reason: object, result: StepResult) -> None:
        if not self._stopper.is_stopped:
            logger.warning("{} failed on {}: {}", self._plugin.id, image.name, reason)
            result.failed[image] = str(reason)

    def _running(self, before_start: Callable[[], None]) -> PluginProcess:
        """Return the plugin's process, started once more if it has stopped.

        Raises:
            PluginError: When it does not start or has stopped too often.
        """
        if self._process is None:
            if self._starts == _MOST_STARTS:
                raise PluginError("the plugin stopped too often")
            before_start()
            self._start()
        assert self._process is not None
        return self._process

    def _start_first(self) -> bool:
        """Start the plugin, and take over what it says when that is new.

        Returns:
            bool: Whether it describes itself differently, so that saved results may
                no longer apply.

        Raises:
            PluginError: When it does not start, or no longer accepts a setting.
        """
        self._start()
        assert self._process is not None
        plugin = PluginRegistry.refresh(self._plugin, self._process.manifest)
        if plugin is self._plugin:
            return False
        self._use(plugin)
        return True

    def _start(self) -> None:
        self._starts += 1
        plugin_id = self._plugin.id
        self._process = self._plugin.start(
            self._stopper, lambda line: logger.info("{}: {}", plugin_id, line)
        )

    def _stop(self) -> None:
        self._stopper.follow(None)
        process, self._process = self._process, None
        if process is not None:
            process.close()


def _numbered(
    images: Sequence[Path], numbers: Mapping[Path, int] | None
) -> dict[Path, int]:
    if numbers is None:
        return {image: number for number, image in enumerate(images, 1)}
    return {image: numbers[image] for image in images}


@contextmanager
def _debug_folder(debug: DebugImages | None) -> Iterator[Path | None]:
    if debug is None:
        yield None
        return
    with TemporaryDirectory(prefix="scantailor-plugin-") as name:
        try:
            yield Path(name)
        finally:
            for label, file in read_debug_images(Path(name)):
                debug.add_file(file, label)
