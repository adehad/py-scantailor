"""Flag documentation that the reference and the editor's hints cannot show.

Both read docstrings. They show a variable's own docstring beside it, and turn a
Sphinx reference into a link.

Rules:
    STD001: An ``Attributes:`` section in a class docstring, or a line there that
        starts with the name of a class attribute and a colon, under whatever
        heading. Put a docstring under each attribute.
    STD002: A comment directly above a module variable or a class attribute, or
        after its value. Put a docstring under it. Tool directives, dividers and
        comments followed by a blank line pass.
    STD003: A name in double backticks that the module defines or imports from its
        own package. Write a Sphinx reference such as ``:func:`` for it. The
        parameters of the function around the docstring pass, and those of
        ``__init__`` in its class docstring.
    STD004: A colon in the first line of an attribute's docstring. Sphinx reads the
        text before it as the type. References and double-backticked text pass.

Suppress a finding with ``# doc: ok <reason>`` in the flagged comment or after the
closing quotes of the flagged docstring. STD000 reports one without a reason.

Usage:
    python tools/check_docstrings.py [PATH ...]

With no paths it checks ``src``, ``packages`` and ``tools``.
"""

import ast
import io
import re
import sys
import tokenize
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

DEFAULT_ROOTS = tuple(
    Path(__file__).resolve().parents[1] / folder
    for folder in ("src", "packages", "tools")
)
PACKAGES = frozenset({"scantailor", "jbig2"})
"""Import roots whose names count as this project's own."""

_ENTRY = re.compile(r"^\s*(?:[-*] )?[`*]*(\w+)[`*]*(?: \(.*\))?:(?:\s|$)")
_LITERAL = re.compile(r"``([A-Za-z_]\w*)((?:\.\w+)*)(?:\(\))?``")
_SUPPRESSION = re.compile(r"#\s*doc:\s*ok\b(?P<reason>.*)$")
_DIRECTIVE = re.compile(r"#\s*(?:noqa|npd|type|pyrefly|ruff|fmt|pragma|isort)\b")
_DIVIDER = re.compile(r"#[\s#]*(?:$|[-=*]{2,})")
_REFERENCE_OR_LITERAL = re.compile(r":[\w:.+-]+:`[^`]+`|``.+?``")
_COLON = re.compile(r"(?<!:):(?!:)")


@dataclass(frozen=True)
class Finding:
    """One flagged comment or docstring."""

    path: Path
    line: int
    """1-based line number."""
    end_line: int
    """Last line of the comment or docstring, where a suppression may sit."""
    code: str
    """Rule id, such as ``STD001``."""
    message: str

    def __str__(self) -> str:
        """Format as ``path:line: CODE message``, as compilers print."""
        return f"{self.path.as_posix()}:{self.line}: {self.code} {self.message}"


def _docstring_lines(node: ast.stmt) -> list[tuple[int, str]]:
    """Return the lines of a docstring with their numbers, or none for other code.

    An escaped newline shifts the numbers, which stop at the closing quotes.
    """
    match node:
        case ast.Expr(value=ast.Constant(value=str(text)), end_lineno=int(last)):
            lines = enumerate(text.splitlines(), node.lineno)
            return [(min(number, last), line) for number, line in lines]
    return []


def _variables(node: ast.stmt) -> list[str]:
    """Return the plain names a statement assigns."""
    match node:
        case ast.Assign(targets=targets):
            return [
                each.id
                for target in targets
                for each in ast.walk(target)
                if isinstance(each, ast.Name) and isinstance(each.ctx, ast.Store)
            ]
        case ast.AnnAssign(target=ast.Name(id=name)):
            return [name]
        case ast.TypeAlias(name=ast.Name(id=name)):
            return [name]
    return []


def _statements(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield the statements of a body, with those inside ``if`` and ``try``."""
    for node in body:
        yield node
        if isinstance(node, ast.If | ast.Try):
            yield from _statements([*node.body, *node.orelse])
        if isinstance(node, ast.Try):
            handled = [each for handler in node.handlers for each in handler.body]
            yield from _statements([*handled, *node.finalbody])


def _own_names(body: list[ast.stmt]) -> set[str]:
    """Return what a module defines or imports from its own package."""
    names: set[str] = set()
    for node in _statements(body):
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                names.add(node.name)
            case ast.Import():
                for each in node.names:
                    root = each.name.split(".")[0]
                    if root in PACKAGES:
                        names.add(each.asname or root)
            case ast.ImportFrom():
                if node.level or (node.module or "").split(".")[0] in PACKAGES:
                    names.update(each.asname or each.name for each in node.names)
            case _:
                names.update(_variables(node))
    return names


@dataclass(frozen=True)
class _Comment:
    text: str
    alone: bool
    """Whether nothing else is on its line."""


def _comments(source: str) -> dict[int, _Comment]:
    """Return the comments of a module by line number."""
    return {
        token.start[0]: _Comment(token.string, not token.line[: token.start[1]].strip())
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    }


class _Checker(ast.NodeVisitor):
    """Walk one module and collect findings."""

    def __init__(
        self, path: Path, comments: dict[int, _Comment], names: set[str]
    ) -> None:
        self.path = path
        self.comments = comments
        self.names = names
        self.findings: list[Finding] = []

    def visit_Module(self, node: ast.Module) -> None:
        self._comments_on_variables(node.body)
        self._colons_in_first_lines(node)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._comments_on_variables(node.body)
        self._listed_attributes(node)
        constructors = [
            each
            for each in node.body
            if isinstance(each, ast.FunctionDef) and each.name == "__init__"
        ]
        with self._parameters_excused(constructors):
            self.visit(node.body[0])
        for each in node.body[1:]:
            self.visit(each)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        with self._parameters_excused([node]):
            self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    @contextmanager
    def _parameters_excused(
        self, functions: Iterable[ast.FunctionDef | ast.AsyncFunctionDef]
    ) -> Iterator[None]:
        outside = self.names
        self.names = outside - {
            each.arg
            for function in functions
            for each in ast.walk(function.args)
            if isinstance(each, ast.arg)
        }
        yield
        self.names = outside

    def visit_Expr(self, node: ast.Expr) -> None:
        for number, text in _docstring_lines(node):
            for name, member in _LITERAL.findall(text):
                if name in self.names:
                    message = f"{name}{member} needs a Sphinx reference"
                    self._add("STD003", number, node.end_lineno, message)

    def _add(self, code: str, line: int, end_line: int | None, message: str) -> None:
        self.findings.append(Finding(self.path, line, end_line or line, code, message))

    def _listed_attributes(self, node: ast.ClassDef) -> None:
        listed = {name for each in node.body for name in _variables(each)}
        listed.add("Attributes")
        for number, text in _docstring_lines(node.body[0]):
            entry = _ENTRY.match(text)
            if entry and entry[1] in listed:
                message = "put a docstring under each attribute instead"
                self._add("STD001", number, node.body[0].end_lineno, message)
                return

    def _colons_in_first_lines(self, tree: ast.Module) -> None:
        bodies = [getattr(node, "body", None) for node in ast.walk(tree)]
        for body in bodies:
            for node, below in pairwise(body if isinstance(body, list) else []):
                if not isinstance(node, ast.Assign | ast.AnnAssign | ast.TypeAlias):
                    continue
                texts = [text for _, text in _docstring_lines(below) if text.strip()]
                if texts and _COLON.search(_REFERENCE_OR_LITERAL.sub("", texts[0])):
                    message = "Sphinx reads the text before the colon as the type"
                    self._add("STD004", below.lineno, below.end_lineno, message)

    def _comments_on_variables(self, body: list[ast.stmt]) -> None:
        for node in _statements(body):
            names = _variables(node)
            if not names:
                continue
            first = node.lineno
            while (above := self.comments.get(first - 1)) and above.alone:
                first -= 1
            last = node.end_lineno or node.lineno
            for lines in (range(first, node.lineno), range(last, last + 1)):
                texts = [
                    self.comments[each].text for each in lines if each in self.comments
                ]
                if not all(
                    _DIRECTIVE.match(each) or _DIVIDER.match(each) for each in texts
                ):
                    message = f"put this in a docstring under {names[0]}"
                    self._add("STD002", lines[0], lines[-1], message)


def check_source(path: Path, text: str) -> list[Finding]:
    """Check one module's source.

    Args:
        path (Path): Reported in each finding.
        text (str): The module's source.

    Returns:
        list[Finding]: Findings not suppressed by ``# doc: ok <reason>``, plus a
            ``STD000`` finding for each suppression without a reason.
    """
    tree = ast.parse(text, filename=str(path))
    comments = _comments(text)
    checker = _Checker(path, comments, _own_names(tree.body))
    checker.visit(tree)
    suppressions = {
        line: match
        for line, comment in comments.items()
        if (match := _SUPPRESSION.search(comment.text))
    }
    kept = {
        finding
        for finding in checker.findings
        if suppressions.keys().isdisjoint(range(finding.line, finding.end_line + 1))
    }
    kept |= {
        Finding(path, line, line, "STD000", "doc: ok needs a reason")
        for line, match in suppressions.items()
        if not match["reason"].strip()
    }
    return sorted(kept, key=lambda finding: (finding.line, finding.code))


def _python_files(paths: Iterable[Path]) -> Iterator[Path]:
    for path in paths:
        if path.is_dir():
            yield from sorted(path.rglob("*.py"))
        elif path.suffix == ".py":
            yield path


def main(argv: list[str] | None = None) -> int:
    """Check the given files or folders and print each finding.

    Args:
        argv (list[str] | None): Paths; :data:`DEFAULT_ROOTS` when empty.

    Returns:
        int: 1 when anything was found, else 0.
    """
    args = sys.argv[1:] if argv is None else argv
    roots = [Path(arg) for arg in args] if args else list(DEFAULT_ROOTS)
    findings = [
        finding
        for path in _python_files(roots)
        for finding in check_source(path, path.read_text(encoding="utf-8"))
    ]
    for finding in findings:
        sys.stdout.write(f"{finding}\n")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
