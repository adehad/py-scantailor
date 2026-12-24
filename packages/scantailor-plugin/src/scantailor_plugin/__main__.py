"""Commands for plugin authors, and the one ScanTailor starts a plugin with."""

import argparse
import sys
from pathlib import Path

from .errors import PluginError
from .manifest import write_manifest
from .plugin import load_plugin
from .serve import serve


def main(argv: list[str] | None = None) -> int:
    """Run a command.

    Args:
        argv: Command line without the program name.

    Returns:
        The exit code.
    """
    parser = argparse.ArgumentParser(prog="python -m scantailor_plugin")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write the plugin's manifest")
    answer = commands.add_parser("serve", help="answer ScanTailor's requests")
    for command in (build, answer):
        command.add_argument("folder", type=Path, nargs="?", default=Path())
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            print(write_manifest(load_plugin(args.folder).manifest, args.folder))
        else:
            serve(args.folder)
    except PluginError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
