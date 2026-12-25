"""The Python that runs a plugin, which the user chooses when adding it."""

import ctypes
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Container, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field
from scantailor_plugin import PluginError
from scantailor_plugin.client import kill_tree

# These describe the Python that runs ScanTailor and would mislead another one.
_PYTHON_VARIABLES = ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__")
# PyInstaller points these at the libraries it bundles and keeps the user's own
# value under the same name with this suffix.
_LIBRARY_VARIABLES = ("LD_LIBRARY_PATH", "LIBPATH", "DYLD_LIBRARY_PATH")
_SAVED = "_ORIG"
_DLL_FOLDER_LOCK = Lock()
_INLINE_METADATA = re.compile(r"^# /// script\s*$", re.MULTILINE)


class _Environment(BaseModel):
    model_config = ConfigDict(frozen=True)

    def variables(self) -> dict[str, str]:
        """Return the environment variables the plugin's process gets."""
        variables = {k: v for k, v in os.environ.items() if k not in _PYTHON_VARIABLES}
        if getattr(sys, "frozen", False):
            for name in _LIBRARY_VARIABLES:
                variables.pop(name, None)
                if (own := os.environ.get(name + _SAVED)) is not None:
                    variables[name] = own
            variables = _without_bundled_paths(variables)
        return variables | {"PYTHONUNBUFFERED": "1"}

    def prepare_command(self, folder: Path) -> list[str] | None:
        """Return the command that installs the plugin's packages, if there is one.

        Args:
            folder (pathlib.Path): The plugin folder.
        """
        return None


class UvEnvironment(_Environment):
    """uv creates the environment from what the plugin declares."""

    kind: Literal["uv"] = "uv"

    def prepare_command(self, folder: Path) -> list[str]:
        """Return the command that creates or updates the environment.

        Args:
            folder (pathlib.Path): The plugin folder.

        Returns:
            list[str]: The program and its arguments.

        Raises:
            PluginError: When uv is missing or the plugin declares no packages.
        """
        target = _uv_target(folder)
        lock = "uv.lock" if target[0] == "--project" else "plugin.py.lock"
        locked = ["--locked"] if (folder / lock).is_file() else []
        return [_uv(), "sync", *target, "--compile-bytecode", *locked]

    def python(self, folder: Path) -> Path:
        """Ask uv for the environment's Python.

        Args:
            folder (pathlib.Path): The plugin folder.

        Returns:
            pathlib.Path: The interpreter.

        Raises:
            PluginError: When uv is missing or finds none.
        """
        command = [_uv(), "python", "find", *_uv_target(folder)]
        return Path(run(command, folder, self.variables()).output.strip())


class PythonEnvironment(_Environment):
    """An interpreter the user names, such as the one in a virtual environment.

    Attributes:
        path: The interpreter, or the folder of a virtual environment.
    """

    kind: Literal["python"] = "python"
    path: Path

    def python(self, folder: Path) -> Path:
        """Find the interpreter.

        Args:
            folder (pathlib.Path): The plugin folder.

        Returns:
            pathlib.Path: The interpreter.

        Raises:
            PluginError: When there is none at the path.
        """
        inside = ("Scripts/python.exe", "bin/python")
        for candidate in (self.path, *(self.path / name for name in inside)):
            if candidate.is_file():
                return candidate
        raise PluginError(f"there is no Python at {self.path}")


class ApplicationEnvironment(_Environment):
    """The Python that runs ScanTailor, when it runs from source."""

    kind: Literal["application"] = "application"

    def variables(self) -> dict[str, str]:
        """Return ScanTailor's own variables, which suit its own Python."""
        return dict(os.environ) | {"PYTHONUNBUFFERED": "1"}

    def python(self, folder: Path) -> Path:
        """Return the running interpreter.

        Args:
            folder (pathlib.Path): The plugin folder.

        Returns:
            pathlib.Path: The interpreter.

        Raises:
            PluginError: In a packaged build, which has none to offer.
        """
        if getattr(sys, "frozen", False):
            raise PluginError(
                "a packaged ScanTailor cannot lend its Python to a plugin. "
                "Use uv or name a Python"
            )
        return Path(sys.executable)


Environment = Annotated[
    UvEnvironment | PythonEnvironment | ApplicationEnvironment,
    Field(discriminator="kind"),
]


@dataclass(frozen=True)
class Written:
    """What a finished program wrote.

    Attributes:
        output: Its standard output.
        log: Its standard error.
    """

    output: str
    log: str


class Stopper:
    """Ends the program that a job is running."""

    def __init__(self) -> None:
        """Create one that has not been asked to stop."""
        self._lock = Lock()
        self._process: subprocess.Popen[str] | None = None
        self._stopped = False

    @property
    def is_stopped(self) -> bool:
        """Whether the job was asked to stop."""
        return self._stopped

    def stop(self) -> None:
        """End the program, and any later one. Safe to call from another thread."""
        with self._lock:
            self._stopped = True
            process = self._process
        if process is not None:
            kill_tree(process, leads_group=True)

    def follow(self, process: subprocess.Popen[str] | None) -> None:
        """Take charge of a program that was just started.

        Args:
            process (subprocess.Popen[str] | None): The program, which leads its own
                session on POSIX, or None once it has ended.
        """
        with self._lock:
            self._process = process
            stopped = self._stopped
        if stopped and process is not None:
            kill_tree(process, leads_group=True)


@contextmanager
def system_libraries() -> Iterator[None]:
    """Let a program started inside this block find its own libraries on Windows.

    A packaged build makes Windows look in its folder first, and the programs it
    starts inherit that.
    """
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        set_folder = ctypes.windll.kernel32.SetDllDirectoryW
        with _DLL_FOLDER_LOCK:
            set_folder(None)
            try:
                yield
            finally:
                set_folder(_bundle_folder())
    else:
        yield


def run(
    command: list[str],
    folder: Path,
    variables: dict[str, str],
    *,
    accept: Container[int] = (0,),
    stopper: Stopper | None = None,
) -> Written:
    """Run a program to its end.

    Args:
        command (list[str]): The program and its arguments.
        folder (pathlib.Path): The folder to run in.
        variables (dict[str, str]): Its environment variables.
        accept (Container[int]): Exit codes that are not a failure.
        stopper (Stopper | None): Lets another thread end the program.

    Returns:
        Written: What it wrote.

    Raises:
        PluginError: When it cannot start, reports a failure or was stopped.
    """
    stopper = stopper or Stopper()
    try:
        with system_libraries():
            process = subprocess.Popen(
                command,
                cwd=folder,
                env=variables,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                start_new_session=os.name == "posix",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    except OSError as error:
        raise PluginError(f"cannot start {command[0]}: {error}") from error
    with process:
        try:
            stopper.follow(process)
            output, log = process.communicate()
        except BaseException:
            kill_tree(process, leads_group=True)
            raise
        finally:
            stopper.follow(None)
    if stopper.is_stopped:
        raise PluginError("stopped")
    if process.returncode not in accept:
        shown = subprocess.list2cmdline(command)
        raise PluginError(f"this command failed: {shown}\n{log.strip()}")
    return Written(output, log.strip())


def _bundle_folder() -> str:
    # PyInstaller adds this attribute, which the type checker does not know.
    return vars(sys)["_MEIPASS"]


def _without_bundled_paths(variables: dict[str, str]) -> dict[str, str]:
    """Drop the folders of a packaged build, such as those of its Qt plugins."""
    bundle = Path(_bundle_folder())
    kept = {}
    for name, value in variables.items():
        paths = value.split(os.pathsep)
        others = [path for path in paths if not Path(path).is_relative_to(bundle)]
        if others:
            kept[name] = os.pathsep.join(others)
    return kept


def _uv() -> str:
    uv = shutil.which("uv")
    if uv is None:
        raise PluginError(
            "uv is not installed or not on the PATH. Install it from "
            "https://docs.astral.sh/uv, or name a Python instead"
        )
    return uv


def _uv_target(folder: Path) -> list[str]:
    if (folder / "pyproject.toml").is_file():
        return ["--project", str(folder)]
    script = folder / "plugin.py"
    try:
        code = script.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise PluginError(f"cannot read {script}: {error}") from error
    if _INLINE_METADATA.search(code):
        return ["--script", str(script)]
    raise PluginError(
        f"{folder} does not say which packages it needs. Add a pyproject.toml, or a "
        "script block at the top of plugin.py"
    )
