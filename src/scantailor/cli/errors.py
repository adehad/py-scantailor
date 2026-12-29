"""Exit codes and the error type that carries them out of a command."""

from enum import IntEnum


class ExitCode(IntEnum):
    """Process exit status of every command."""

    OK = 0
    """The command completed."""
    FAILED = 1
    """The command ran but some pages failed to process."""
    USAGE = 2
    """The command line could not be parsed (argparse's own code)."""
    PROJECT = 3
    """The project file is missing, unreadable, would be overwritten, would lose parts
    this version does not know, or lists stages that cannot run.
    """
    INPUT = 4
    """The source folder or PDF is missing, unreadable or has no pages."""
    OPTION = 5
    """A stage option name or value was rejected."""
    NOTHING_TO_EXPORT = 6
    """No processed output exists to export."""


class CliError(Exception):
    """A failure that ends the command with a specific exit code.

    Args:
        code (ExitCode): Status the process exits with.
        message (str): One line for stderr, without a trailing newline.
    """

    def __init__(self, code: ExitCode, message: str) -> None:
        """Store the exit code and the message shown to the user."""
        super().__init__(message)
        self.code = code
        self.message = message
