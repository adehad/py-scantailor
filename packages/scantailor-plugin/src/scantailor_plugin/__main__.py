"""Commands for plugin authors, and the one ScanTailor starts a plugin with."""

import argparse
import json
import sys
from pathlib import Path

from .check import check_plugin, describe
from .errors import PluginError
from .manifest import write_manifest
from .plugin import load_plugin
from .serve import serve


def main(argv: list[str] | None = None) -> int:
    """Run a command.

    Args:
        argv (list[str] | None): Command line without the program name.

    Returns:
        The exit code.
    """
    parser = argparse.ArgumentParser(prog="python -m scantailor_plugin")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write the plugin's manifest")
    answer = commands.add_parser("serve", help="answer ScanTailor's requests")
    check = commands.add_parser("check", help="test the plugin and say what to fix")
    check.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    check.add_argument("--json", action="store_true", help="write the report as JSON")
    for command in (build, check, answer):
        command.add_argument("folder", type=Path, nargs="?", default=Path())
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            print(write_manifest(load_plugin(args.folder).manifest, args.folder))
        elif args.command == "serve":
            serve(args.folder)
        else:
            return _check(args.folder, args.set, as_json=args.json)
    except PluginError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _check(folder: Path, assignments: list[str], *, as_json: bool) -> int:
    report = check_plugin(folder, assignments)
    text = describe(report)
    if as_json:
        text = json.dumps(report.model_dump(mode="json"))
    encoding = sys.stdout.encoding
    print(text.encode(encoding, "backslashreplace").decode(encoding))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
