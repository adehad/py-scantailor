"""A thumbnail that renders during a batch does not change the batch's files."""

import pytest

from scantailor.app.ui import batch_runner
from scantailor.app.ui.thumbnails import PictureSize
from scantailor.core.batch import PageDetected
from scantailor.core.image_io import read_image_metadata
from scantailor.core.models import ImageId
from scantailor.core.stage_sequence import FilterStage
from scantailor.filters.select_content.content_box import ContentBox
from tests.ui.conftest import PAGE_HEIGHT, PAGE_WIDTH, RENDER_TIMEOUT_MS, settle


@pytest.mark.slow
def test_a_late_thumbnail_of_a_split_scan_does_not_widen_the_other_pages(
    qtbot, project_window, monkeypatch
):
    """The page list holds the whole scan until the batch ends, so it can render."""
    window = project_window
    whole, *others = window.pages()
    for page in others:
        window.stages.select_content_filter.set_manual_content(
            page, ContentBox(x=60, y=80, width=100, height=100)
        )
    late = []
    run_batch = batch_runner.run_batch

    def with_a_late_thumbnail(*args, on_progress, **kwargs):
        def report(event):
            # Its halves are detected once every scan is split.
            of_a_half = isinstance(event, PageDetected) and (
                event.page.image_id == whole.image_id
            )
            if of_a_half and not late:
                assert whole in window.pages()
                late.append(
                    window._render_page_thumbnail(
                        whole,
                        str(int(FilterStage.PAGE_LAYOUT)),
                        PictureSize((200, 200), (200, 200)),
                    )
                )
            on_progress(event)

        return run_batch(*args, on_progress=report, **kwargs)

    monkeypatch.setattr(batch_runner, "run_batch", with_a_late_thumbnail)
    window._select_stage_row(int(FilterStage.OUTPUT))
    settle(window)
    window.stages.page_split_filter.set_manual_split(
        whole, 300.0, PAGE_WIDTH, PAGE_HEIGHT
    )

    with qtbot.waitSignal(window.batch_runner.finished, timeout=RENDER_TIMEOUT_MS):
        window.startBatchProcessing()
    settle(window)

    assert len(late) == 1
    assert not late[0].isNull()
    written = window.last_batch_result.written
    assert sorted(written) == sorted(window.pages())
    shared = window.stages.page_layout_filter.get_aggregate_hard_size()
    for path in written.values():
        output = read_image_metadata(ImageId(file_path=path))
        width_mm = output.width / output.dpi.horizontal * 25.4
        assert width_mm == pytest.approx(shared.width_mm, abs=0.1)
