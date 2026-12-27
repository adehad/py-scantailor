"""Command-line grammar for scantailor-cli."""

import argparse
from pathlib import Path

from scantailor.core.worker_pool import automatic_workers

PROGRAM = "scantailor-cli"
DEFAULT_PDF_DPI = 300
_AUTOMATIC = "auto"


def _worker_count(text: str) -> int:
    if text == _AUTOMATIC:
        return automatic_workers()
    if text.isdecimal() and int(text) > 0:
        return int(text)
    msg = f"expected a whole number from 1 up, or {_AUTOMATIC}, not {text!r}"
    raise argparse.ArgumentTypeError(msg)


def build_parser() -> argparse.ArgumentParser:
    """Build the parser with one subcommand per action.

    Returns:
        argparse.ArgumentParser: The configured parser. Parsing a command line
            yields a namespace whose ``command`` attribute names the action.
    """
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description=(
            "Headless ScanTailor: create projects, set options, run the batch and "
            "export. Results are written to stdout as JSON; diagnostics go to stderr."
        ),
    )
    parser.add_argument("--verbose", action="store_true", help="log progress to stderr")
    parser.add_argument(
        "--log-file",
        type=Path,
        metavar="PATH",
        help="write the full log to PATH (run and export write one to the log "
        "folder without it)",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    create = commands.add_parser(
        "create", help="create a project from a folder of images or a PDF"
    )
    create.add_argument("source", type=Path, help="image folder or PDF file")
    create.add_argument("project", type=Path, help="project JSON file to write")
    create.add_argument(
        "--dpi",
        type=int,
        help=f"resolution for every image; the PDF render resolution "
        f"(default {DEFAULT_PDF_DPI} for PDFs)",
    )
    create.add_argument(
        "--layout-direction",
        choices=["LTR", "RTL"],
        default="LTR",
        help="reading order of split pages (default LTR)",
    )
    create.add_argument(
        "--output-dir", type=Path, help="folder for processed files (default out/)"
    )
    create.add_argument(
        "--pages-dir", type=Path, help="folder for rendered PDF pages (PDF only)"
    )
    create.add_argument(
        "--force", action="store_true", help="replace an existing project file"
    )

    status = commands.add_parser("status", help="print project state as JSON")
    status.add_argument("project", type=Path)

    options = commands.add_parser("options", help="read or change stage-wide options")
    option_commands = options.add_subparsers(
        dest="options_command", required=True, metavar="ACTION"
    )
    show = option_commands.add_parser("show", help="print every option as JSON")
    show.add_argument("project", type=Path)
    set_ = option_commands.add_parser("set", help="change one option and save")
    set_.add_argument("project", type=Path)
    set_.add_argument("name", help="option name from 'options show'")
    set_.add_argument("value", help="new value; JSON, or plain text")

    run = commands.add_parser(
        "run", help="process every page through all stages and save the project"
    )
    run.add_argument("project", type=Path)
    run.add_argument(
        "--workers",
        type=_worker_count,
        default=_AUTOMATIC,
        metavar=f"N|{_AUTOMATIC}",
        help=f"worker processes (default: {_AUTOMATIC}, "
        f"{automatic_workers()} on this computer)",
    )
    run.add_argument(
        "--no-temp-scans",
        dest="keep_scans",
        action="store_const",
        const=False,
        help="decode each scan twice instead of keeping it in a temporary file "
        "in between",
    )

    _add_plugin_options(run)

    export = commands.add_parser("export", help="write processed output elsewhere")
    export_kinds = export.add_subparsers(
        dest="export_kind", required=True, metavar="FORMAT"
    )
    pdf = export_kinds.add_parser("pdf", help="write the processed pages as one PDF")
    pdf.add_argument("project", type=Path)
    pdf.add_argument("destination", type=Path, help="PDF file to write")
    pdf.add_argument(
        "--bilevel-codec",
        choices=["jbig2", "g4"],
        default="jbig2",
        help="codec for black and white pages (default jbig2)",
    )
    _add_plugin_options(pdf)
    tiff = export_kinds.add_parser("tiff", help="copy the processed TIFF files")
    tiff.add_argument("project", type=Path)
    tiff.add_argument("destination", type=Path, help="folder to copy into")

    _add_plugin_commands(commands.add_parser("plugins", help="manage plugins"))
    return parser


def _add_plugin_options(command: argparse.ArgumentParser) -> None:
    """Add the options that choose the plugins of one command."""
    choice = command.add_mutually_exclusive_group()
    choice.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="ID",
        help="run this plugin instead of the project's; can be repeated, and they "
        "run in this order",
    )
    choice.add_argument(
        "--no-plugins", action="store_true", help="leave out the project's plugins"
    )
    command.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="ID.NAME=VALUE",
        help="change a setting of a plugin for this command; can be repeated",
    )
    command.add_argument(
        "--settings",
        action="append",
        default=[],
        metavar="ID=FILE.json",
        help="take a plugin's settings from a JSON object; --set goes over them; "
        "can be repeated",
    )


def _add_plugin_commands(plugins: argparse.ArgumentParser) -> None:
    """Add the actions of ``plugins``."""
    actions = plugins.add_subparsers(
        dest="plugins_command", required=True, metavar="ACTION"
    )
    actions.add_parser(
        "list", help="print the added plugins and their settings as JSON"
    )
    add = actions.add_parser(
        "add", help="add a plugin folder, without running it, and show its commands"
    )
    add.add_argument("folder", type=Path)
    _add_environment_options(add, required=True)
    check = actions.add_parser(
        "check", help="run a plugin on sample pages and say what to fix"
    )
    check.add_argument("plugin", metavar="ID_OR_FOLDER")
    _add_environment_options(check, required=False)
    check.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="try a setting; can be repeated",
    )
    check.add_argument(
        "--page",
        type=Path,
        nargs=2,
        metavar=("IMAGE", "DESTINATION"),
        help="also read IMAGE, and write a copy with the words marked",
    )
    for name, text in (
        (
            "enable",
            "install a plugin's packages and let it run, without a sandbox; "
            "also asks an updated plugin for its settings",
        ),
        ("disable", "stop a plugin from running"),
        ("remove", "forget a plugin and leave its folder alone"),
    ):
        actions.add_parser(name, help=text).add_argument(
            "plugin", metavar="ID_OR_FOLDER"
        )


def _add_environment_options(
    command: argparse.ArgumentParser, *, required: bool
) -> None:
    """Add the choice of what runs a plugin."""
    choice = command.add_mutually_exclusive_group(required=required)
    choice.add_argument(
        "--uv", action="store_true", help="let uv install the packages it declares"
    )
    choice.add_argument(
        "--python",
        type=Path,
        metavar="PATH",
        help="use this Python or virtual environment",
    )
    choice.add_argument(
        "--app-python",
        action="store_true",
        help="use the Python that runs ScanTailor from source",
    )
