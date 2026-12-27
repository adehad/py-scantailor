"""The commands and the code in the plugin guide work as printed."""

import re
import subprocess
import sys
import textwrap
from argparse import ArgumentParser, _SubParsersAction
from pathlib import Path

from scantailor_plugin import Box, Word
from scantailor_plugin.__main__ import build_parser as build_author_parser
from scantailor_plugin.new import TEMPLATE

from scantailor.cli.parser import build_parser

ROOT = Path(__file__).resolve().parents[2]
GUIDE = (ROOT / "docs/plugins.rst").read_text(encoding="utf-8")


def guide_example(text: str) -> str:
    """Return the Python example of the guide that holds some text.

    Args:
        text (str): Part of the example.

    Returns:
        str: The example without its indentation.
    """
    blocks = re.findall(r"code-block:: python\n\n((?: {3}.*\n|\n)+)", GUIDE)
    return textwrap.dedent(next(block for block in blocks if text in block))


def test_the_example_plugin_with_book_files_passes_the_check(tmp_path):
    source = (TEMPLATE / "plugin.py").read_text(encoding="utf-8")
    source += guide_example("@plugin.on_document")
    (tmp_path / "plugin.py").write_text(source, encoding="utf-8")

    done = subprocess.run(
        [sys.executable, "-m", "scantailor_plugin", "check", str(tmp_path)],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )

    assert done.returncode == 0, done.stdout + done.stderr


def test_the_colour_example_makes_words():
    box = Box(left=10, top=10, right=90, bottom=40)

    exec(guide_example("color="), {"Word": Word, "box": box})


def subcommands(parser: ArgumentParser) -> dict[str, ArgumentParser]:
    """Return the commands of a parser.

    Args:
        parser (ArgumentParser): A parser of the command line.

    Returns:
        dict[str, ArgumentParser]: The parser of each command.
    """
    actions = parser._actions
    return next(dict(a.choices) for a in actions if isinstance(a, _SubParsersAction))


def test_every_command_and_option_in_the_guide_exists():
    commands = subcommands(build_parser())
    plugins = subcommands(commands["plugins"])
    pdf = subcommands(commands["export"])["pdf"]
    for_authors = subcommands(build_author_parser())
    known = {
        option
        for parser in (
            *(commands["run"], pdf, *plugins.values()),
            *for_authors.values(),
        )
        for option in parser._option_string_actions
    }
    known.add("--with")  # An option of uv.
    options = set(re.findall(r"(?<![-\w])--[a-z][a-z-]+", GUIDE))
    actions = set(re.findall(r"``plugins ([a-z]+)", GUIDE))

    assert options
    assert options <= known
    assert actions
    assert actions <= set(plugins)
    author_actions = set(re.findall(r"-m scantailor_plugin ([a-z]+)", GUIDE))
    assert author_actions == {"new", "run", "check"}
    assert author_actions <= set(for_authors)
