"""Entry point of the window application.

A worker process of an installed program imports the program's entry point
again, so nothing is imported here before :func:`main` runs. No relative imports,
so PyInstaller doesn't get confused.
"""


def main() -> int:
    """Run the window application.

    Returns:
        int: The process exit code.
    """
    from scantailor.core.blas_threads import one_blas_thread

    with one_blas_thread():
        from scantailor.main import main as run_application

    return run_application()


if __name__ == "__main__":
    raise SystemExit(main())
