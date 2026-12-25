"""Starting a pool's workers before there is work for them."""

from concurrent.futures.process import BrokenProcessPool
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
