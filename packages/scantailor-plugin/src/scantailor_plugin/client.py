"""Start a plugin in its own process and ask it for pages."""

import contextlib
import os
import signal
import subprocess
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from threading import Thread
from types import TracebackType
from typing import Any

from pydantic import ValidationError
from typing_extensions import Self

from .errors import PluginError, explain
from .manifest import Manifest
from .messages import (
    PLUGIN_MESSAGE,
    DocumentPage,
    DocumentReply,
    DocumentRequest,
    PageError,
    PageRequest,
    PluginMessage,
    WordsReply,
    is_unknown,
    read_hello,
)
from .models import FROM_ANY_VERSION, Line, Page, check_boxes

_LOG_LINES_IN_ERRORS = 20
_SECONDS_TO_EXIT = 5


class PluginExitedError(PluginError):
    """The plugin's process ended while an answer was expected."""


class PluginProcess:
    """A plugin's process, used as a context manager.

    Entering waits until the plugin has loaded. One thread asks for pages, and another
    may call `kill` at any time to cancel.

    Attributes:
        manifest: The plugin as it describes itself. Set once it is ready.
    """

    manifest: Manifest

    def __init__(
        self,
        python: Sequence[str],
        folder: Path,
        *,
        env: Mapping[str, str] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        """Start the process.

        Args:
            python (Sequence[str]): Command that runs the plugin's Python.
            folder (Path): The plugin folder.
            env (Mapping[str, str] | None): Environment variables, or None to pass on
                this process's own.
            log (Callable[[str], None] | None): Called with each line the plugin prints,
                from another thread.

        Raises:
            PluginError: When the process cannot start.
        """
        folder = folder.resolve()
        command = [*python, "-m", "scantailor_plugin", "serve", str(folder)]
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=folder,
                env=env,
                encoding="utf-8",
                errors="replace",
                start_new_session=os.name == "posix",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            raise PluginError(f"cannot start {command[0]}: {error}") from error
        self._requests = 0
        self._last_printed: deque[str] = deque(maxlen=_LOG_LINES_IN_ERRORS)
        self._reader = Thread(target=self._read_log, args=(log,), daemon=True)
        self._reader.start()

    def __enter__(self) -> Self:
        """Wait until the plugin is ready."""
        self.wait_until_ready()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Close the plugin, or end it at once after an error."""
        if kind is not None:
            self.kill()
        self.close()

    def wait_until_ready(self) -> None:
        """Wait until the plugin has loaded. Must come before the first page.

        Raises:
            PluginError: When it ends before that or needs a newer ScanTailor. The
                process is closed then.
        """
        try:
            self.manifest = read_hello(self._read_message())
        except BaseException:
            self.kill()
            self.close()
            raise

    def find_words(self, page: Page, settings: Mapping[str, Any]) -> list[Line]:
        """Ask for the words on a page.

        Args:
            page (Page): The page.
            settings (Mapping[str, Any]): A value for every setting.

        Returns:
            The lines the plugin found.

        Raises:
            PluginExitedError: When the process ended. It cannot take more pages.
            PluginError: When this page failed. The next one may work.
        """
        self._requests += 1
        reply = self._ask(
            PageRequest(request=self._requests, page=page, settings=dict(settings))
        )
        if not isinstance(reply, WordsReply):
            raise PluginError("the plugin answered a page without words")
        check_boxes(reply.lines, page)
        return reply.lines

    def write_document(
        self,
        pages: Sequence[tuple[Page, list[Line]]],
        folder: Path,
        settings: Mapping[str, Any],
    ) -> None:
        """Have the plugin write its files for the whole book.

        Args:
            pages (Sequence[tuple[Page, list[Line]]]): Every page in book order, with
                its lines.
            folder (Path): An empty folder to write into.
            settings (Mapping[str, Any]): A value for every setting.

        Raises:
            PluginExitedError: When the process ended.
            PluginError: When the plugin failed.
        """
        self._requests += 1
        reply = self._ask(
            DocumentRequest(
                request=self._requests,
                pages=[DocumentPage(page=page, lines=lines) for page, lines in pages],
                folder=folder,
                settings=dict(settings),
            )
        )
        if not isinstance(reply, DocumentReply):
            raise PluginError("the plugin did not say that it wrote its files")

    def _ask(self, request: PageRequest | DocumentRequest) -> PluginMessage:
        assert self._process.stdin is not None
        try:
            self._process.stdin.write(request.model_dump_json() + "\n")
            self._process.stdin.flush()
        except OSError:
            raise self._exited() from None
        reply = self._receive()
        if reply.request != request.request:
            raise PluginError("the plugin answered a request that was not made")
        if isinstance(reply, PageError):
            raise PluginError(reply.message)
        return reply

    def kill(self) -> None:
        """End the plugin and every program it started."""
        kill_tree(self._process)

    def _read_message(self) -> str:
        assert self._process.stdout is not None
        line = self._process.stdout.readline()
        if not line:
            raise self._exited()
        return line

    def _receive(self) -> PluginMessage:
        while True:
            text = self._read_message()
            try:
                return PLUGIN_MESSAGE.validate_json(text, context=FROM_ANY_VERSION)
            except ValidationError as error:
                if not is_unknown(error):
                    reason = f"the plugin sent an invalid message: {explain(error)}"
                    raise PluginError(reason) from error

    def _read_log(self, log: Callable[[str], None] | None) -> None:
        assert self._process.stderr is not None
        for line in self._process.stderr:
            self._last_printed.append(line.rstrip())
            if log is not None:
                log(line.rstrip())

    def _exited(self) -> PluginExitedError:
        self.close()
        printed = "\n".join(self._last_printed)
        message = f"the plugin stopped with exit code {self._process.returncode}"
        return PluginExitedError(f"{message}\n{printed}" if printed else message)

    def close(self) -> None:
        """Let the plugin finish, and end it when it does not."""
        assert self._process.stdin is not None
        assert self._process.stdout is not None
        assert self._process.stderr is not None
        # A process that ended may have left a request in the pipe.
        with contextlib.suppress(OSError):
            self._process.stdin.close()
        try:
            self._process.wait(_SECONDS_TO_EXIT)
        except subprocess.TimeoutExpired:
            self.kill()
            self._process.wait()
        self._process.stdout.close()
        # A program the plugin left running can hold the log open for ever.
        self._reader.join(_SECONDS_TO_EXIT)
        if not self._reader.is_alive():
            self._process.stderr.close()


def kill_tree(process: subprocess.Popen[str]) -> None:
    """End a process and every program it started.

    Args:
        process (subprocess.Popen[str]): The process, which on POSIX must lead its own
            session. The programs it started then end even when it already has.
    """
    if os.name == "posix":
        # The group keeps its leader's id for as long as it has a member.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    elif process.poll() is None:
        # A virtual environment's python.exe starts the real one as a child, so
        # ending only the process we know would leave the plugin running.
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(process.pid)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
