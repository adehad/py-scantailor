"""Dispatch parsed commands to their operations and map failures to exit codes."""

import sys
from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path
from typing import Final, TextIO

from loguru import logger

from scantailor.cli.errors import CliError, ExitCode
from scantailor.cli.parser import build_parser
from scantailor.cli.plugin_choice import PluginChoice
from scantailor.cli.reports import Report
from scantailor.core import diagnostics

# Commands that process pages, where a failure is worth a log file by default.
_COMMANDS_WITH_A_LOG_FILE: Final = frozenset({"run", "export"})


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return its exit code.

    Args:
        argv (Sequence[str] | None): Arguments without the program name; the
            process arguments when None.

    Returns:
        int: An ExitCode value.
    """
    args = build_parser().parse_args(argv)
    session = diagnostics.configure_logging(
        "cli",
        stderr_level="INFO" if args.verbose else "WARNING",
        log_file=args.log_file,
        write_to_log_folder=args.command in _COMMANDS_WITH_A_LOG_FILE,
    )
    exit_code = _run(args, session.log_file)
    session.end()
    return exit_code


def _run(args: Namespace, log_file: Path | None) -> int:
    """Run the parsed command, write its JSON report and pick the exit code.

    Args:
        args (argparse.Namespace): The parsed command line.
        log_file (Path | None): This session's log, named in the message about
            an unexpected failure.

    Returns:
        int: An ExitCode value.
    """
    try:
        report = _dispatch(args)
    except CliError as error:
        sys.stderr.write(f"error: {error.message}\n")
        return int(error.code)
    except _plugin_error() as error:
        sys.stderr.write(f"error: {error}\n")
        return int(ExitCode.PLUGIN)
    except Exception:
        logger.exception("Unexpected failure")
        where = f"see the log in {log_file}" if log_file else "see the log on stderr"
        sys.stderr.write(f"error: unexpected failure, {where}\n")
        return int(ExitCode.FAILED)
    _write_json(sys.stdout, report)
    return int(report.exit_code)


def _plugin_error() -> type[Exception]:
    """Load the plugin interface's error, once a command has failed."""
    from scantailor_plugin import PluginError

    return PluginError


def _plugins_of(args: Namespace) -> PluginChoice:
    return PluginChoice(
        plugins=tuple(args.plugin),
        no_plugins=args.no_plugins,
        assignments=tuple(args.set),
        files=tuple(args.settings),
    )


def _dispatch(args: Namespace) -> Report:
    """Call the operation named by the parsed arguments.

    Each command imports what it needs, so ``run`` can start its workers before
    the image and PDF libraries load.

    Args:
        args (argparse.Namespace): The parsed command line.

    Returns:
        Report: The report of the operation, written as JSON by the caller.
    """
    command = args.command
    if command == "run":
        from scantailor.cli.run import run_project

        return run_project(
            args.project,
            args.workers,
            args.keep_scans,
            _plugins_of(args),
        )
    if command == "create":
        from scantailor.cli.create import create_project

        return create_project(
            args.source,
            args.project,
            dpi=args.dpi,
            layout_direction=args.layout_direction,
            output_directory=args.output_dir,
            pages_directory=args.pages_dir,
            force=args.force,
        )
    if command == "plugins":
        from scantailor.cli.plugins import manage_plugins

        return manage_plugins(args)
    from scantailor.cli import operations

    if command == "status":
        return operations.project_status(args.project)
    if command == "options":
        if args.options_command == "show":
            return operations.show_options(args.project)
        return operations.set_option(args.project, args.name, args.value)
    if args.export_kind == "pdf":
        return operations.export_pdf_file(
            args.project,
            args.destination,
            args.bilevel_codec,
            _plugins_of(args),
        )
    return operations.export_tiff_files(args.project, args.destination)


def _write_json(stream: TextIO, report: Report) -> None:
    """Write a report as indented JSON followed by a newline."""
    stream.write(report.model_dump_json(indent=2) + "\n")
