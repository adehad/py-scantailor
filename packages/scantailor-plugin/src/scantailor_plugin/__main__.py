"""The commands for plugin authors, and the one ScanTailor starts a plugin with."""

import argparse
import io
import sys
from bdb import BdbQuit
from collections.abc import Sequence
from pathlib import Path

from .check import check_plugin, describe
from .client import PluginProcess
from .errors import PluginError
from .new import create_plugin
from .run import run_plugin
from .serve import serve
from .settings import parse_settings


def build_parser() -> argparse.ArgumentParser:
    """Describe the command line."""
    parser = argparse.ArgumentParser(prog="python -m scantailor_plugin")
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("new", help="write a new plugin that works")
    new.add_argument("folder", type=Path, help="a folder that is empty or not there")
    run = commands.add_parser(
        "run", help="run the plugin on images in this process, so a debugger works"
    )
    run.add_argument("folder", type=Path, help="the plugin folder")
    run.add_argument(
        "images", type=Path, nargs="+", metavar="IMAGE", help="TIFF or PNG"
    )
    run.add_argument(
        "--debug", type=Path, metavar="FOLDER", help="write the debug images here"
    )
    run.add_argument(
        "--book", type=Path, metavar="FOLDER", help="write the book files here"
    )
    check = commands.add_parser("check", help="test the plugin and say what is wrong")
    answer = commands.add_parser("serve", help="answer ScanTailor's requests")
    for command in (check, answer):
        command.add_argument("folder", type=Path, nargs="?", default=Path())
    for command in (run, check):
        command.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a command.

    Args:
        argv (list[str] | None): Command line without the program name.

    Returns:
        The exit code.
    """
    args = build_parser().parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        # A redirected stdout on Windows cannot write every script.
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        if args.command == "new":
            _new(args.folder)
        elif args.command == "serve":
            serve(args.folder)
        elif args.command == "check":
            return _check(args.folder, args.set)
        elif not run_plugin(args.folder, args.images, args.set, args.debug, args.book):
            return 1
    except PluginError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except BdbQuit:
        return 1
    return 0


def _new(folder: Path) -> None:
    for file in create_plugin(folder):
        print(f"wrote {file}")
    print("Test it from its folder with: uv run python -m scantailor_plugin check")


def _check(folder: Path, assignments: Sequence[str]) -> int:
    def start() -> PluginProcess:
        process = PluginProcess([sys.executable], folder)
        process.wait_until_ready()
        return process

    report = check_plugin(
        start, lambda manifest: parse_settings(manifest.settings, assignments)
    )
    print(describe(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
