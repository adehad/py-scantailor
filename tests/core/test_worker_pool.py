"""Starting a pool's workers early, keeping them idle, and their end."""

import subprocess
import sys
from concurrent.futures.process import BrokenProcessPool
from multiprocessing.connection import Listener
from types import SimpleNamespace

import pytest

from scantailor.core import worker_pool

_GIB = 1 << 30


@pytest.mark.parametrize(
    ("free", "started"),
    [
        pytest.param(64 * _GIB, 4, id="room for a page in each"),
        pytest.param(8 * _GIB, 0, id="room for two pages"),
    ],
)
def test_workers_start_early_only_with_memory_for_a_page_in_each(
    free, started, monkeypatch
):
    monkeypatch.setattr(worker_pool, "total_ram_bytes", lambda: 64 * _GIB)
    monkeypatch.setattr(worker_pool, "available_ram_bytes", lambda: free)
    jobs = []

    worker_pool.start_workers(SimpleNamespace(submit=jobs.append), 4)

    assert len(jobs) == started


def test_a_worker_that_dies_during_the_early_start_is_left_to_the_batch(monkeypatch):
    monkeypatch.setattr(worker_pool, "memory_worker_limit", lambda count, _bytes: count)
    jobs = []

    def submit(job):
        jobs.append(job)
        if len(jobs) == 2:
            raise BrokenProcessPool

    worker_pool.start_workers(SimpleNamespace(submit=submit), 4)

    assert len(jobs) == 2


@pytest.mark.parametrize(
    ("ram", "free", "stay"),
    [
        pytest.param(8 * _GIB, 2 * _GIB, True, id="a quarter free"),
        pytest.param(8 * _GIB, 2 * _GIB - 1, False, id="less than a quarter free"),
        pytest.param(8 * _GIB, None, False, id="free memory unknown"),
        pytest.param(None, None, False, id="memory unknown"),
    ],
)
def test_idle_workers_need_a_quarter_of_the_memory_free(ram, free, stay, monkeypatch):
    monkeypatch.setattr(worker_pool, "total_ram_bytes", lambda: ram)
    monkeypatch.setattr(worker_pool, "available_ram_bytes", lambda: free)

    assert worker_pool.room_for_idle_workers() is stay


@pytest.mark.parametrize(("processors", "workers"), [(4, 4), (8, 8), (16, 8), (32, 16)])
def test_the_automatic_count_is_half_the_processors_but_all_of_the_first_eight(
    processors, workers, monkeypatch
):
    monkeypatch.setattr("os.process_cpu_count", lambda: processors)

    assert worker_pool.automatic_workers() == workers


_CRASHING_PARENT = """
import os, sys
from scantailor.core.worker_pool import spawn_pool
if __name__ == "__main__":
    connect = (
        "import builtins; from multiprocessing.connection import Client; "
        f"builtins.kept = Client(('localhost', {sys.argv[1]}))"
    )
    pool = spawn_pool(1)
    pool.submit(exec, connect).result()
    os._exit(3)
"""


@pytest.mark.slow
def test_an_idle_worker_ends_when_its_parent_crashes(tmp_path):
    """The worker holds a connection open, which closes only when it ends."""
    script = tmp_path / "parent.py"
    script.write_text(_CRASHING_PARENT)
    # Not a pipe, which a worker that outlives its parent would keep open.
    errors = tmp_path / "stderr.txt"
    with Listener(("localhost", 0)) as listener, errors.open("w") as stderr:
        parent = subprocess.run(
            [sys.executable, script, str(listener.address[1])],
            timeout=60,
            check=False,
            stderr=stderr,
        )
        assert parent.returncode == 3, errors.read_text()
        with listener.accept() as worker:
            assert worker.poll(30), "the worker outlived its parent"
            with pytest.raises((EOFError, ConnectionResetError)):
                worker.recv()
