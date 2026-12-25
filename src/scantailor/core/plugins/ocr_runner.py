"""Find the words on output pages with a plugin."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

from loguru import logger
from scantailor_plugin import Line, Page, PluginError
from scantailor_plugin.client import PluginExitedError, PluginProcess
from scantailor_plugin.settings import check_settings

from scantailor.core.image_io import ImageLoadError, list_image_pages
from scantailor.core.page_source import FALLBACK_DPI
from scantailor.core.plugins.environments import system_libraries
from scantailor.core.plugins.ocr_cache import OcrCache
from scantailor.core.plugins.registry import RegisteredPlugin
from scantailor.core.project import FileStamp

_MOST_STARTS = 2


@dataclass(frozen=True)
class OcrProgress:
    """How far a run is.

    Attributes:
        done: Pages finished, including failed ones.
        total: Pages to read.
        starting: Whether the plugin is loading, which can take a while.
        image: The page that just finished, or None while the plugin loads.
        error: Why that page has no result, or empty when it has one.
    """

    done: int
    total: int
    starting: bool = False
    image: Path | None = None
    error: str = ""


@dataclass
class OcrResult:
    """The outcome of a run.

    Attributes:
        lines: What was found, by output file.
        failed: Why a page has no result, by output file.
        cancelled: Whether the run was stopped before its last page.
    """

    lines: dict[Path, list[Line]] = field(default_factory=dict)
    failed: dict[Path, str] = field(default_factory=dict)
    cancelled: bool = False


class OcrRunner:
    """Runs one plugin over pages in order, in one process.

    The plugin starts only when a page has no saved result.
    """

    def __init__(
        self,
        plugin: RegisteredPlugin,
        settings: Mapping[str, Any],
        output_directory: Path,
    ) -> None:
        """Prepare a run.

        Args:
            plugin (RegisteredPlugin): The plugin, which must be enabled.
            settings (Mapping[str, Any]): Settings that differ from their default,
                with the paths of this computer.
            output_directory (pathlib.Path): The project's output folder.

        Raises:
            PluginError: When the manifest or a setting is not valid.
        """
        self._plugin = plugin
        self._manifest = plugin.manifest()
        self._settings = check_settings(self._manifest.settings, settings)
        self._cache = OcrCache(output_directory, self._manifest, self._settings)
        self._process: PluginProcess | None = None
        self._starts = 0
        self._cancelled = False
        # Guards the process and the cancel flag, never a wait for the plugin.
        self._lock = Lock()

    def run(
        self,
        images: Sequence[Path],
        on_progress: Callable[[OcrProgress], None] = lambda _: None,
    ) -> OcrResult:
        """Read pages, taking saved results where they still apply.

        Args:
            images (Sequence[pathlib.Path]): Output files.
            on_progress (Callable[[OcrProgress], None]): Called on this thread
                before the plugin starts and after each page.

        Returns:
            OcrResult: Words and failures. A failed page does not stop the others.

        Raises:
            PluginError: When the plugin cannot start at all.
        """
        result = OcrResult()
        try:
            for done, image in enumerate(images):
                if self._cancelled:
                    break
                saved = self._cache.find(image)
                if saved is not None:
                    result.lines[image] = saved
                else:
                    progress = OcrProgress(done, len(images), starting=True)
                    self._read(image, result, lambda p=progress: on_progress(p))
                if not self._cancelled:
                    error = result.failed.get(image, "")
                    on_progress(
                        OcrProgress(done + 1, len(images), image=image, error=error)
                    )
        finally:
            self._stop()
        result.cancelled = self._cancelled
        return result

    def cancel(self) -> None:
        """End the plugin and the run. Safe to call from another thread."""
        with self._lock:
            self._cancelled = True
            process = self._process
        if process is not None:
            process.kill()

    def _read(
        self, image: Path, result: OcrResult, before_start: Callable[[], None]
    ) -> None:
        try:
            page, stamp = page_of(image), FileStamp.of(image)
        except (OSError, ImageLoadError) as error:
            return self._fail(image, error, result)
        if stamp is None:
            return self._fail(image, "the file cannot be read", result)
        process = self._process
        if process is None:
            if self._starts == _MOST_STARTS:
                return self._fail(image, "the plugin stopped too often", result)
            try:
                process = self._start(before_start)
            except PluginError as error:
                if self._starts > 1 or self._cancelled:
                    return self._fail(image, error, result)
                raise
        try:
            lines = process.find_words(page, self._settings)
        except PluginError as error:
            if isinstance(error, PluginExitedError):
                self._stop()
            return self._fail(image, error, result)
        result.lines[image] = lines
        try:
            self._cache.save(image, stamp, lines)
        except OSError as error:
            logger.warning("Cannot save the OCR of {}: {}", image.name, error)

    def _fail(self, image: Path, reason: object, result: OcrResult) -> None:
        if not self._cancelled:
            logger.warning("No OCR text for {}: {}", image.name, reason)
            result.failed[image] = str(reason)

    def _start(self, before_start: Callable[[], None]) -> PluginProcess:
        before_start()
        self._starts += 1
        environment = self._plugin.environment
        python = str(environment.python(self._plugin.folder))
        with system_libraries():
            process = PluginProcess(
                [python],
                self._plugin.folder,
                env=environment.variables(),
                log=lambda line: logger.info("{}: {}", self._plugin.id, line),
            )
        with self._lock:
            self._process = process
            cancelled = self._cancelled
        if cancelled:
            process.kill()
        try:
            process.wait_until_ready()
        except PluginError:
            self._stop()
            raise
        return process

    def _stop(self) -> None:
        with self._lock:
            process, self._process = self._process, None
        if process is not None:
            process.close()


def page_of(image: Path) -> Page:
    """Describe an output file the way a plugin receives it.

    Args:
        image (pathlib.Path): The file.

    Returns:
        Page: Its size and resolution.

    Raises:
        ImageLoadError: When it is not a readable image.
        FileNotFoundError: When it does not exist.
    """
    _, metadata = list_image_pages(image)[0]
    return Page(
        image=image,
        width=metadata.width,
        height=metadata.height,
        dpi_x=metadata.dpi.horizontal or FALLBACK_DPI,
        dpi_y=metadata.dpi.vertical or FALLBACK_DPI,
    )
