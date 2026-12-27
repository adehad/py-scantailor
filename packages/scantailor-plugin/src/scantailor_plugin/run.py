"""Call a plugin's functions in this process, where a debugger can stop in them."""

import os
import shutil
import sys
import traceback
from bdb import BdbQuit
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .check import find_crossing_boxes
from .errors import PluginError
from .image_file import read_page
from .messages import DocumentPage, DocumentRequest, PageRequest, WordsReply
from .models import LABELS_NAME, Line, Page, check_boxes, read_debug_images
from .plugin import Plugin, load_plugin
from .settings import check_settings, parse_settings


def run_plugin(
    folder: Path,
    images: Sequence[Path],
    assignments: Sequence[str] = (),
    debug_folder: Path | None = None,
    book_folder: Path | None = None,
) -> bool:
    """Run a plugin on some images and print what it finds.

    A page that fails is printed with its traceback and does not stop the others.

    Args:
        folder (Path): The plugin folder.
        images (Sequence[Path]): TIFF or PNG files, as the pages of a book.
        assignments (Sequence[str]): Settings, each as NAME=VALUE.
        debug_folder (Path | None): Turns debug mode on and gets a folder of debug
            images for each page.
        book_folder (Path | None): Where the plugin's files for the whole book go. A
            file of the same name is replaced.

    Returns:
        Whether nothing failed.

    Raises:
        PluginError: When the plugin cannot load, a setting is not valid or a file is
            not an image.
    """
    pages = [read_page(image.resolve(), n) for n, image in enumerate(images, 1)]
    debug_folder = debug_folder and debug_folder.resolve()
    book_folder = book_folder and book_folder.resolve()
    folder = folder.resolve()
    plugin = load_plugin(folder)
    chosen = parse_settings(plugin.manifest.settings, assignments)
    settings = check_settings(plugin.manifest.settings, chosen)
    if book_folder is not None and not plugin.manifest.writes_document:
        raise PluginError("no function is marked with @plugin.on_document")
    # ScanTailor starts a plugin there, and relative paths in settings rely on it.
    os.chdir(folder)

    found: list[DocumentPage] = []
    passed = True
    for page in pages:
        lines: list[Line] = []
        try:
            lines = _run_page(plugin, page, settings, debug_folder)
        except BdbQuit:
            raise
        except Exception:
            _show_failure(f"{page.image.name}: failed")
            passed = False
        found.append(DocumentPage(page=page, lines=lines))
    if book_folder is not None:
        try:
            _write_book(plugin, found, settings, book_folder)
        except BdbQuit:
            raise
        except Exception:
            _show_failure("book files: failed")
            passed = False
    return passed


def _run_page(
    plugin: Plugin[Any, Any],
    page: Page,
    settings: dict[str, Any],
    debug_folder: Path | None,
) -> list[Line]:
    if debug_folder is None:
        return _find_words(plugin, page, settings)
    folder = debug_folder / f"{page.number}-{page.image.stem}"
    folder.mkdir(parents=True, exist_ok=True)
    # The plugin would number its images after those of the last run.
    (folder / LABELS_NAME).unlink(missing_ok=True)
    try:
        return _find_words(
            plugin, page.model_copy(update={"debug_folder": folder}), settings
        )
    finally:
        for label, file in read_debug_images(folder):
            print(f"  debug image {label!r}: {file}")


def _find_words(
    plugin: Plugin[Any, Any], page: Page, settings: dict[str, Any]
) -> list[Line]:
    reply = plugin.answer(
        PageRequest(request=page.number, page=page, settings=settings)
    )
    if not isinstance(reply, WordsReply):
        raise PluginError(f"this version cannot run {plugin.kind!r} plugins")
    check_boxes(reply.lines, page)
    count = sum(len(line.words) for line in reply.lines)
    print(f"{page.image.name}: {count} words in {len(reply.lines)} lines")
    for line in reply.lines:
        print(f"  {_describe(line)}")
    for finding in find_crossing_boxes(reply.lines, page):
        print(f"  {finding.level}: {finding.message}")
    return reply.lines


def _describe(line: Line) -> str:
    return " ".join(
        word.text if word.confidence is None else f"{word.text} ({word.confidence:.2f})"
        for word in line.words
    )


def _write_book(
    plugin: Plugin[Any, Any],
    pages: list[DocumentPage],
    settings: dict[str, Any],
    destination: Path,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    # The plugin may rely on an empty folder, and on paths that start beside it.
    with TemporaryDirectory(prefix=".new-", dir=destination.parent) as name:
        folder = Path(name)
        plugin.answer(
            DocumentRequest(request=0, pages=pages, folder=folder, settings=settings)
        )
        written = sorted(
            p.relative_to(folder) for p in folder.rglob("*") if p.is_file()
        )
        shutil.copytree(folder, destination, dirs_exist_ok=True)
    print(f"book files: {len(written)}")
    for file in written:
        print(f"  {destination / file}")


def _show_failure(title: str) -> None:
    print(title, flush=True)
    traceback.print_exc()
    sys.stderr.flush()
