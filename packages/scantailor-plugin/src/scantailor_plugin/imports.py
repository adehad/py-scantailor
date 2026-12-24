"""Find what a plugin imports, and where from, without running any of it."""

import ast
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from importlib.machinery import PathFinder
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

_IMPORT_ERRORS = frozenset(
    {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}
)
_PLATFORM_FACTS = frozenset(
    {"sys.platform", "sys.version_info", "os.name", "platform.system"}
)
# Plugins write their settings with Pydantic, so this package brings it along.
_ALWAYS_THERE = frozenset({"pydantic"})
_INLINE_METADATA = re.compile(
    r"^# /// script\s*$\n(?P<body>(?:^#(?: .*)?$\n)+?)^# ///\s*$", re.MULTILINE
)


@dataclass(frozen=True)
class Import:
    """An import statement.

    Attributes:
        module: The module's full name.
        file: The file that imports it.
        line: The line of the statement.
        optional: Whether the plugin can work without the module, because the code
            handles its absence or imports it only on some platforms.
        names: Names taken from the module, which may be modules themselves.
    """

    module: str
    file: Path
    line: int
    optional: bool
    names: tuple[str, ...] = ()

    @property
    def top(self) -> str:
        """The first part of the module's name."""
        return self.module.partition(".")[0]


def find_imports(folder: Path) -> list[Import]:
    """List the imports of `plugin.py` and of the plugin's own modules it uses.

    Args:
        folder (Path): The plugin folder.

    Returns:
        Every import, including those inside functions.

    Raises:
        SyntaxError: When a file is not valid Python.
        OSError: When a file cannot be read.
    """
    found: list[Import] = []
    needed, optional = [folder / "plugin.py"], []
    seen = set()
    while needed or optional:
        # A file that is needed anywhere must be read as needed, so those go first.
        only_optional = not needed
        file = (needed or optional).pop()
        if file in seen:
            continue
        seen.add(file)
        visitor = _ImportVisitor(folder, file, optional=only_optional)
        visitor.visit(ast.parse(file.read_bytes(), filename=str(file)))
        found += visitor.found
        for used in visitor.found:
            modules = [used.module, *(f"{used.module}.{name}" for name in used.names)]
            for module in modules:
                files = local_files(folder, module) or []
                (optional if used.optional else needed).extend(files)
    return found


def local_files(folder: Path, module: str) -> list[Path] | None:
    """Find a module among the plugin's own files.

    Args:
        folder (Path): The plugin folder.
        module (str): The module's full name.

    Returns:
        The files that importing it runs, or None when the folder has no such module.
    """
    if module.startswith("."):
        return None
    files: list[Path] = []
    path = folder
    parts = module.split(".")
    for position, part in enumerate(parts):
        file, path = path / f"{part}.py", path / part
        if (path / "__init__.py").is_file():
            files.append(path / "__init__.py")
        elif file.is_file():
            files.append(file)
            return files if position == len(parts) - 1 else None
        elif not (path.is_dir() and any(path.rglob("*.py"))):
            return None
    return files


def is_local(folder: Path, used: Import) -> bool:
    """Say whether an import is meant for one of the plugin's own files."""
    return not used.top or local_files(folder, used.top) is not None


def is_installed(module: str, folder: Path) -> bool:
    """Look a module up in this Python without importing it or its parents.

    Args:
        module (str): The module's full name.
        folder (Path): The plugin folder, whose own files do not count.

    Returns:
        Whether it is there.
    """
    if module.partition(".")[0] in sys.stdlib_module_names:
        return True
    own = {folder.resolve(), Path.cwd()}
    search: Any = [entry for entry in sys.path if Path(entry).resolve() not in own]
    parts = module.split(".")
    for end in range(1, len(parts) + 1):
        spec = PathFinder.find_spec(".".join(parts[:end]), search)
        if spec is None:
            return False
        if spec.submodule_search_locations is None:
            # A single-file module can still offer names that look like submodules.
            return True
        search = spec.submodule_search_locations
    return True


def declared_packages(folder: Path) -> set[str] | None:
    """Read the packages a plugin says it needs.

    Args:
        folder (Path): The plugin folder.

    Returns:
        Their normalised names from `pyproject.toml`, or from the comment block at the
        top of `plugin.py`. None when the plugin has neither.

    Raises:
        ValueError: When the declaration is not valid TOML or not a list of texts.
        OSError: When a file cannot be read.
    """
    project = folder / "pyproject.toml"
    if project.is_file():
        data = tomllib.loads(project.read_text(encoding="utf-8")).get("project", {})
    else:
        source = (folder / "plugin.py").read_text(encoding="utf-8")
        block = _INLINE_METADATA.search(source)
        if block is None:
            return None
        lines = block["body"].splitlines()
        data = tomllib.loads("\n".join(line[2:] for line in lines))
    needs = data.get("dependencies", []) if isinstance(data, dict) else None
    if not isinstance(needs, list) or not all(isinstance(n, str) for n in needs):
        raise ValueError("dependencies must be a list of texts")
    names = (re.match(r"[\w.-]+", need) for need in needs)
    return {normalised(name[0]) for name in names if name} | _ALWAYS_THERE


def packages_by_module() -> dict[str, set[str]]:
    """Map each installed top-level module to the packages that provide it."""
    packages: dict[str, set[str]] = defaultdict(set)
    for package in distributions():
        name = normalised(package.metadata["Name"])
        for file in package.files or []:
            packages[file.parts[0].partition(".")[0]].add(name)
    return packages


def normalised(package: str) -> str:
    """Write a package name the way package indexes compare them."""
    return re.sub(r"[-_.]+", "-", package).lower()


class _ImportVisitor(ast.NodeVisitor):
    def __init__(self, folder: Path, file: Path, *, optional: bool) -> None:
        self.found: list[Import] = []
        self._file = file
        self._package = file.parent.relative_to(folder).parts
        self._optional = optional

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._add(alias.name, node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if node.level:
            keep = len(self._package) - node.level + 1
            if keep <= 0:
                # Python refuses this at run time, and no module has such a name.
                module = "." * node.level + module
            else:
                module = ".".join(
                    [*self._package[:keep], *([module] if module else [])]
                )
        self._add(module, node, tuple(alias.name for alias in node.names))

    def visit_If(self, node: ast.If) -> None:
        test = node.test
        name = test.attr if isinstance(test, ast.Attribute) else getattr(test, "id", "")
        outer = self._optional
        self._optional = outer or _depends_on_platform(test)
        for child in (
            node.orelse if name == "TYPE_CHECKING" else [*node.body, *node.orelse]
        ):
            self.visit(child)
        self._optional = outer

    def visit_Try(self, node: ast.Try) -> None:
        outer = self._optional
        self._optional = outer or any(map(_catches_import_error, node.handlers))
        for child in node.body:
            self.visit(child)
        self._optional = outer
        for child in [*node.handlers, *node.orelse, *node.finalbody]:
            self.visit(child)

    def _add(self, module: str, node: ast.stmt, names: tuple[str, ...] = ()) -> None:
        self.found.append(
            Import(module, self._file, node.lineno, self._optional, names)
        )


def _depends_on_platform(test: ast.expr) -> bool:
    return any(
        ast.unparse(node) in _PLATFORM_FACTS
        for node in ast.walk(test)
        if isinstance(node, ast.Attribute)
    )


def _catches_import_error(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    names = {n.id for n in ast.walk(handler.type) if isinstance(n, ast.Name)}
    return not _IMPORT_ERRORS.isdisjoint(names)
