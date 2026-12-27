"""Several plugin steps in one run."""

import os
import sys

import pytest

from scantailor.core.models import ImageId, PageId
from scantailor.core.plugins.runner import StepRunner
from scantailor.core.plugins.steps import StepsRun
from scantailor.core.project import PluginStep
from tests.core.fake_plugin import (
    enabled_plugin,
    switch_plugin,
    write_fake_plugin,
    write_output_page,
)


@pytest.fixture
def two_steps(tmp_path, monkeypatch):
    """Two plugins that are ready to run, of which the first cannot start."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, sys.path)))
    broken = write_fake_plugin(tmp_path / "broken", plugin_id="broken")
    plugins = [
        enabled_plugin(broken),
        enabled_plugin(write_fake_plugin(tmp_path / "works")),
    ]
    switch_plugin(broken, id="broken", error="no engine")
    return StepsRun(
        [PluginStep(plugin=plugin.id) for plugin in plugins],
        [StepRunner(plugin, {}, tmp_path) for plugin in plugins],
    )


def test_a_step_that_cannot_start_does_not_stop_the_next(two_steps, tmp_path):
    image = write_output_page(tmp_path / "page.tif")
    seen = []

    broken, works = two_steps.run(
        {image: 1}, lambda step, p: seen.append((step, p.done))
    )

    assert "no engine" in broken.problem
    assert list(works.lines) == [image]
    assert seen == [(0, 0), (1, 0), (1, 1)]


def test_cancelling_leaves_out_the_steps_that_have_not_started(two_steps, tmp_path):
    image = write_output_page(tmp_path / "page.tif")

    results = two_steps.run({image: 1}, lambda *_: two_steps.cancel())

    assert [(r.cancelled, r.problem) for r in results] == [(True, ""), (True, "")]


def test_each_step_reads_only_its_own_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, sys.path)))
    plugin = enabled_plugin(write_fake_plugin(tmp_path / "words"))
    images = [write_output_page(tmp_path / f"{n}.tif") for n in range(3)]
    files = {PageId(image_id=ImageId(file_path=image)): image for image in images}
    first, _, last = files
    limits = [None, [last, first], []]
    steps = [PluginStep(plugin=plugin.id, pages=pages) for pages in limits]
    runners = [StepRunner(plugin, {}, tmp_path) for _ in steps]

    results = StepsRun(steps, runners).run_book(files)

    assert [list(result.lines) for result in results] == [
        images,
        [images[0], images[2]],
        [],
    ]
