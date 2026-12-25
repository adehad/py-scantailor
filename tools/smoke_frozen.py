"""End-to-end smoke test of a frozen scantailor-cli and ScanTailor window.

Renders a few sample pages, then drives the frozen executable through
``create``, ``run`` and ``export pdf`` and checks each JSON result, the page
count of the PDF and the log file ``run --log-file`` wrote. Creates a project
from that PDF as well, tests an OCR plugin on the Python that runs this script,
and opens a project in the window when its executable is in the same folder.
Exits non-zero with a message on the first failure.

Usage:
    python tools/smoke_frozen.py dist/ScanTailor/scantailor-cli
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Final

import pikepdf
from PIL import Image
from sample_book import SAMPLE_DPI, render_sample_page

# Single pages only, so page split leaves the count unchanged.
SMOKE_PAGES: Final = ("01_single_page.png", "05_skewed.tif", "08_pictures.jpg")
FROZEN_BANNER: Final = "frozen (PyInstaller)"
SESSION_ENDED: Final = "| session ended"
_COMMAND_TIMEOUT_SECONDS: Final = 600
# Fails when the executable's own libraries come before those of the plugin.
OCR_PLUGIN: Final = """
import ctypes
import os
import sys

from scantailor_plugin import Box, Line, PluginSettings, Word, WordsPlugin

plugin = WordsPlugin(
    id="smoke-ocr", name="Smoke OCR", version="1", settings=PluginSettings
)


@plugin.on_page
def find_words(page, settings):
    bundled = [name for name, value in os.environ.items() if "_internal" in value]
    if bundled:
        raise RuntimeError(f"these variables name the bundled libraries: {bundled}")
    if sys.platform == "win32":
        folder = ctypes.create_unicode_buffer(1024)
        ctypes.windll.kernel32.GetDllDirectoryW(len(folder), folder)
        if folder.value:
            raise RuntimeError(f"Windows looks for libraries in {folder.value}")
    box = Box(left=10, top=10, right=page.width / 2, bottom=40)
    return [Line(words=[Word(text="smoke", box=box)])]
"""
_WINDOW_TIMEOUT_SECONDS: Final = 120


class SmokeFailure(Exception):
    """A step of the smoke test produced the wrong result."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line.

    Args:
        argv (list[str] | None): Command line without the program name; the
            process arguments when ``None``.

    Returns:
        argparse.Namespace: ``cli`` (the executable) and ``workers``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cli", type=Path, help="path to the frozen scantailor-cli")
    parser.add_argument(
        "--workers", type=int, default=2, help="worker processes for run (default 2)"
    )
    return parser.parse_args(argv)


def write_pages(directory: Path) -> list[Path]:
    """Render the smoke pages, each in the format of its suffix.

    Args:
        directory (Path): Folder to write the images into; created when missing.

    Returns:
        list[Path]: The written images, in project order.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in SMOKE_PAGES:
        path = directory / name
        Image.fromarray(render_sample_page(path.stem).image).save(
            path, dpi=(SAMPLE_DPI, SAMPLE_DPI)
        )
        paths.append(path)
    return paths


def run_cli(cli: Path, *args: str | Path) -> dict[str, Any]:
    """Run one CLI command and parse the JSON it prints.

    Args:
        cli (Path): The frozen executable.
        *args (str | Path): The command and its arguments.

    Returns:
        dict[str, Any]: The command's JSON result.

    Raises:
        SmokeFailure: The command exited non-zero or printed something other
            than JSON.
    """
    command = [str(cli), *map(str, args)]
    sys.stderr.write(f"$ {' '.join(command)}\n")
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=_COMMAND_TIMEOUT_SECONDS,
        check=False,
    )
    sys.stderr.write(completed.stderr)
    if completed.returncode != 0:
        raise SmokeFailure(
            f"{args[0]} exited with {completed.returncode}:\n{completed.stdout}"
        )
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise SmokeFailure(
            f"{args[0]} printed no JSON ({error}):\n{completed.stdout}"
        ) from error
    sys.stderr.write(json.dumps(result, indent=2) + "\n")
    return result


def expect(condition: bool, message: str) -> None:
    """Raise when a check fails.

    Args:
        condition (bool): The check's outcome.
        message (str): What went wrong, shown when ``condition`` is false.

    Raises:
        SmokeFailure: ``condition`` is false.
    """
    if not condition:
        raise SmokeFailure(message)


def check_log_file(path: Path) -> None:
    """Check that a frozen CLI session wrote its banner and ended cleanly.

    Args:
        path (Path): The file passed to ``--log-file``.

    Raises:
        SmokeFailure: The file is missing, lacks the frozen-build banner line, or
            does not end with the clean-exit marker.
    """
    expect(path.is_file(), f"no log file at {path}")
    lines = path.read_text(encoding="utf-8").rstrip().splitlines()
    expect(
        any(line.endswith(FROZEN_BANNER) for line in lines),
        f"{path} has no '{FROZEN_BANNER}' banner line",
    )
    expect(
        bool(lines) and lines[-1].endswith(SESSION_ENDED),
        f"{path} does not end with '{SESSION_ENDED}'",
    )


def wait_until_opened(window: subprocess.Popen[bytes], logs: Path) -> str:
    """Wait until the window logs that its project is open.

    Args:
        window (subprocess.Popen[bytes]): The running window.
        logs (Path): The folder the window writes its log into.

    Returns:
        str: The log so far.

    Raises:
        SmokeFailure: The window exited, could not open the project or took too
            long.
    """
    deadline = time.monotonic() + _WINDOW_TIMEOUT_SECONDS
    while True:
        exited = window.poll() is not None
        # The window may be half way through writing a character.
        log = "".join(
            path.read_text("utf-8", errors="replace") for path in logs.glob("gui-*.log")
        )
        expect("Cannot open project" not in log, f"the project did not open:\n{log}")
        expect(not exited, f"the window exited early:\n{log}")
        if "Opened project" in log:
            return log
        expect(time.monotonic() < deadline, f"the window took too long:\n{log}")
        time.sleep(0.2)


def check_plugin(cli: Path, page: Path, work_dir: Path) -> None:
    """Test an OCR plugin that runs on another Python than the frozen one.

    Args:
        cli (Path): The frozen executable.
        page (Path): An image for the plugin to read.
        work_dir (Path): Folder to write the plugin into.

    Raises:
        SmokeFailure: A step of the test failed or the page has no words.
    """
    folder = work_dir / "plugin"
    folder.mkdir()
    (folder / "plugin.py").write_text(OCR_PLUGIN, encoding="utf-8")
    subprocess.run(
        [sys.executable, "-m", "scantailor_plugin", "build", folder], check=True
    )
    marked = work_dir / "marked.png"
    report = run_cli(
        cli,
        "plugins",
        "check",
        folder,
        "--python",
        sys.executable,
        "--page",
        page,
        marked,
    )
    expect(report["passed"], f"the plugin's test failed: {report['steps']}")
    expect(report["page_words"] == 1, f"the plugin found {report['page_words']} words")


def check_window(gui: Path, project: Path) -> None:
    """Open a project in the frozen window, in German, and close it again.

    Args:
        gui (Path): The frozen window executable. A portable ``config`` folder
            is put beside it for the settings and the log, and removed.
        project (Path): The project to open.

    Raises:
        SmokeFailure: The window did not open the project, or did not load a
            German catalogue.
    """
    config = gui.parent / "config"
    config.mkdir()
    try:
        (config / "settings.json").write_text('{"language": "de"}', encoding="utf-8")
        with subprocess.Popen([gui, project]) as window:
            try:
                log = wait_until_opened(window, config / "logs")
            finally:
                window.kill()
    finally:
        shutil.rmtree(config)
    for catalogue in ("qtbase_de.qm", "scantailor_de.qm"):
        expect(catalogue in log, f"the window did not load {catalogue}:\n{log}")


def smoke(cli: Path, workers: int, work_dir: Path) -> None:
    """Drive the frozen CLI, and the window beside it, through a small project.

    Args:
        cli (Path): The frozen executable.
        workers (int): Worker processes for ``run``.
        work_dir (Path): Empty scratch folder.

    Raises:
        SmokeFailure: A step failed or reported the wrong counts.
    """
    pages = write_pages(work_dir / "pages")
    project = work_dir / "smoke.json"
    pdf = work_dir / "smoke.pdf"
    log_file = work_dir / "run.log"

    created = run_cli(cli, "create", pages[0].parent, project)
    expect(
        created["pages"] == len(pages),
        f"create added {created['pages']} pages, expected {len(pages)}",
    )

    batch = run_cli(
        cli, "--log-file", log_file, "run", project, "--workers", str(workers)
    )
    expect(not batch["failed"], f"run failed pages: {batch['failed']}")
    expect(not batch["cancelled"], f"run cancelled {batch['cancelled']} pages")
    expect(
        batch["written"] == len(pages),
        f"run wrote {batch['written']} pages, expected {len(pages)}",
    )
    check_log_file(log_file)

    exported = run_cli(cli, "export", "pdf", project, pdf)
    expect(not exported["skipped"], f"export skipped pages: {exported['skipped']}")
    expect(
        exported["exported"] == len(pages),
        f"export wrote {exported['exported']} pages, expected {len(pages)}",
    )
    with pikepdf.open(pdf) as document:
        pdf_pages = len(document.pages)
    expect(pdf_pages == len(pages), f"{pdf} has {pdf_pages} pages, not {len(pages)}")

    imported = run_cli(cli, "create", pdf, work_dir / "imported.json")
    expect(
        imported["pages"] == len(pages),
        f"create read {imported['pages']} pages from {pdf}, expected {len(pages)}",
    )

    check_plugin(cli, pages[0], work_dir)

    # An AppImage started through its symlink has no window executable beside it.
    gui = cli.with_name(f"ScanTailor{cli.suffix}")
    if gui.is_file():
        check_window(gui, project)


def main(argv: list[str] | None = None) -> int:
    """Run the smoke test from the command line.

    Args:
        argv (list[str] | None): Command line without the program name.

    Returns:
        int: 0 when every check passed, 1 otherwise.
    """
    args = parse_args(argv)
    if not args.cli.is_file():
        sys.stderr.write(f"smoke test FAILED: no executable at {args.cli}\n")
        return 1
    with tempfile.TemporaryDirectory(prefix="scantailor-smoke-") as scratch:
        try:
            # Not resolve(): an AppImage picks the CLI by the symlink name it
            # was started through.
            smoke(args.cli.absolute(), args.workers, Path(scratch))
        except (SmokeFailure, subprocess.TimeoutExpired) as error:
            sys.stderr.write(f"smoke test FAILED: {error}\n")
            return 1
    sys.stderr.write(f"smoke test passed: {len(SMOKE_PAGES)} pages end to end\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
