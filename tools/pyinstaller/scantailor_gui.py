"""Frozen entry point for the ScanTailor window."""

import multiprocessing

if __name__ == "__main__":
    # Batch and PDF export spawn workers by relaunching this executable;
    # freeze_support turns that relaunch into a worker instead of a second window.
    multiprocessing.freeze_support()

    # After freeze_support, which never returns in a worker, so that workers do
    # not load the program's own modules.
    from scantailor.__main__ import main

    raise SystemExit(main())
