"""Entry point of ``scantailor-cli`` and of ``python -m scantailor.cli``.

A worker process of an installed program imports the program's entry point
again, so nothing is imported here before :func:`main` runs.
"""


def main() -> int:
    """Run the command line.

    Returns:
        int: The process exit code.
    """
    from scantailor.cli.main import main as run_command_line
    from scantailor.core.blas_threads import one_blas_thread

    with one_blas_thread():
        return run_command_line()


if __name__ == "__main__":
    raise SystemExit(main())
