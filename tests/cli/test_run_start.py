"""What ``scantailor-cli run`` does before its batch."""

import pytest

from scantailor.cli import run


class _Started(Exception):
    pass


def test_run_starts_a_worker_per_image_at_most_before_it_builds_the_stages(
    project_path, monkeypatch
):
    def start(_pool, count):
        raise _Started(count)

    monkeypatch.setattr(run, "start_workers", start)
    monkeypatch.delattr(run, "restore_project_stages")

    with pytest.raises(_Started) as started:
        run.run_project(project_path, max_workers=5)

    assert started.value.args == (2,)
