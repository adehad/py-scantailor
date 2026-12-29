"""Pools of worker processes, and how many workers a computer has room for.

Nothing here loads NumPy or OpenCV, so a program can start its workers first and
load both while the workers do the same.
"""

import math
import multiprocessing
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import suppress

from scantailor.core.blas_threads import BLAS_THREADS_VARIABLE
from scantailor.core.system_memory import (
    available_ram_bytes,
    process_rss_bytes,
    total_ram_bytes,
)
from scantailor.core.worker_log import (
    WorkerLogging,
    start_worker_logging,
    worker_logging,
)

_MAX_WINDOWS_WORKERS = 61
"""Most workers a pool can have on Windows.

:class:`~concurrent.futures.ProcessPoolExecutor` refuses more than
``WaitForMultipleObjects`` can wait on.
"""

_FULL_USE_PROCESSORS = 8
"""Processors up to which every one gets a worker.

On 8 cores with 16 threads, more than 8 workers took no less time and up to 70 % more
memory. On 4 cores, 8 workers were faster than 4.
"""


def pool_size(max_workers: int | None) -> int:
    """Worker count to use: the request or the CPU count, within platform limits."""
    workers = max_workers or os.cpu_count() or 1
    if sys.platform == "win32":
        workers = min(workers, _MAX_WINDOWS_WORKERS)
    return workers


def automatic_workers() -> int:
    """Pages a batch runs at once when the user has not chosen a number.

    Returns:
        int: Half the logical processors this process may use, but all of them
            up to :data:`_FULL_USE_PROCESSORS`, within platform limits.
    """
    logical = os.process_cpu_count() or 1
    return pool_size(max(min(logical, _FULL_USE_PROCESSORS), logical // 2))


WORKER_BASE_BYTES = 150 << 20
"""Resident memory of a spawned worker besides its page.

With the pipeline imported a worker holds 74 MiB on Windows and 94 MiB on Linux; after
it has rendered a 2400 x 1800 page it holds 108 MiB and 146 MiB, part of which the
allocator keeps for the next page. The rest is room for OpenCV's own buffers.
"""

_RAM_SHARE = 0.75
"""Share of physical memory the batch may fill.

The rest is left to the system and the user's other programs.
"""

_FREE_RAM_SHARE = 0.1
"""Share of physical memory the batch leaves free where other programs already fill more
than the rest.
"""

_EARLY_PAGE_BYTES = 1 << 30
"""Room every worker must have for its page before :func:`start_workers` starts any.

It is about what a black and white A4 page at 600 dpi takes.
"""

_IDLE_FREE_RAM_SHARE = 0.25
"""Share of physical memory that has to be free for workers to stay without work."""


def _workers_rss_bytes() -> list[int]:
    """Resident memory of each of this process's worker processes, largest first."""
    return sorted(
        (
            process_rss_bytes(child.pid) or 0
            for child in multiprocessing.active_children()
        ),
        reverse=True,
    )


def memory_worker_limit(workers: int, page_bytes: int) -> int:
    """Pages that fit in memory at once, at most ``workers``.

    The batch may fill :data:`_RAM_SHARE` of the machine's memory less what this
    process holds, or the memory that is free now less :data:`_FREE_RAM_SHARE`,
    whichever is smaller. A page may use what the worker it runs in already
    holds, up to the page's price; more than that is no room for another page.
    The workers with the most memory are taken to be the ones running
    pages; the others keep theirs. Without a reading of the machine's memory
    the limit is ``workers``.

    Args:
        workers (int): Pool size.
        page_bytes (int): Peak memory of the costliest page, beyond a worker's
            base; see :func:`~scantailor.core.batch.largest_page_bytes`.

    Returns:
        int: Pages to run at once, between 1 and ``workers``.
    """
    ram = total_ram_bytes()
    if ram is None:
        return workers
    page_cost = WORKER_BASE_BYTES + page_bytes
    budget = _RAM_SHARE * ram - (process_rss_bytes() or 0)
    limit = max(1, min(workers, math.floor(budget / page_cost)))
    free = available_ram_bytes()
    if free is None:
        return limit
    budget = free - _FREE_RAM_SHARE * ram
    held = [min(rss, page_cost) for rss in _workers_rss_bytes()]
    while limit > 1 and limit * page_cost > budget + sum(held[:limit]):
        limit -= 1
    return limit


def room_for_idle_workers() -> bool:
    """Whether enough memory is free to keep workers that have no work.

    Returns:
        bool: False also where the system does not say how much is free.
    """
    ram, free = total_ram_bytes(), available_ram_bytes()
    return ram is not None and free is not None and free >= _IDLE_FREE_RAM_SHARE * ram


def configure_worker_threads() -> None:
    """Limit OpenCV to one thread in this process.

    The pool already runs one page per core, so per-process threading only
    oversubscribes the CPU.
    """
    import cv2

    cv2.setNumThreads(1)


def _exit_with_parent() -> None:
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _init_pool_worker(worker_log: WorkerLogging | None) -> None:
    # Idle OpenBLAS threads spin, taking the CPU from other pages. It reads the
    # count when NumPy loads, so this comes before every import that loads it.
    os.environ[BLAS_THREADS_VARIABLE] = "1"
    # A worker holds both ends of the pipe its jobs come through, so it never sees
    # that the parent crashed and would wait for the next job forever.
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    start_worker_logging(worker_log)
    configure_worker_threads()
    # Loaded here so that a worker started early is ready for its first page.
    import scantailor.core.batch  # noqa: F401


def spawn_pool(workers: int) -> ProcessPoolExecutor:
    """Create a pool of spawned workers with the thread limits applied.

    The workers log into the current diagnostics session, if there is one.

    Args:
        workers (int): Pool size.

    Returns:
        concurrent.futures.ProcessPoolExecutor: A pool to use as a context manager.
    """
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_pool_worker,
        initargs=(worker_logging(),),
    )


def start_workers(pool: ProcessPoolExecutor, count: int) -> None:
    """Start ``count`` workers of a new pool now instead of with their first jobs.

    Does nothing when memory may be too short for ``count`` pages at once. The
    batch then starts only the workers it has room for, once it knows the pages.

    Args:
        pool (concurrent.futures.ProcessPoolExecutor): A pool from :func:`spawn_pool`
            that has had no job.
        count (int): Workers to start, at most the pool's size.
    """
    if memory_worker_limit(count, _EARLY_PAGE_BYTES) < count:
        return
    # The batch reports the pages of a pool that a dying worker breaks here.
    with suppress(BrokenProcessPool):
        for _ in range(count):
            # The pool starts a worker for each job that finds none idle.
            pool.submit(os.getpid)
