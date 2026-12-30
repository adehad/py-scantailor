"""Tell from stored numbers whether a page has to go through a stage again.

A page is up to date at a stage when a run to that stage would read none of its pixels,
and at Output when a batch would keep the file it wrote. Both answers come from the code
that runs: :func:`~scantailor.core.pipeline.is_settled` and
:func:`~scantailor.core.output_reuse.output_params_hash`.

Asking looks at no file. Whoever asks hands over the output files and scans it found,
and without them the files count as unchanged. One change stays unseen until the next
run: a shared page size that only changes once another page is measured again.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import IntEnum
from functools import cached_property
from typing import Any

from scantailor.core.models import ImageId, PageId
from scantailor.core.output_reuse import (
    VIEW_ONLY_DEFAULTS,
    FilesOnDisk,
    output_params_hash,
)
from scantailor.core.page_source import FALLBACK_DPI, effective_dpi
from scantailor.core.pipeline import (
    DEFAULT_STAGES,
    PipelineOptions,
    is_settled,
    run_order,
)
from scantailor.core.project import ImageMetadata, PageOutputRecord
from scantailor.core.settings import BlackOnWhiteDetection, TiffCompressions
from scantailor.core.stage_findings import StageListError
from scantailor.core.stage_params import collect_stage_defaults, restore_stages
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.core.stages import Stage
from scantailor.filters.page_layout.params import ContentSize


class PageStatus(IntEnum):
    """What a page's result at a stage is worth; a higher value needs a run more."""

    UP_TO_DATE = 0
    """A run would leave the result as it is."""
    OUT_OF_DATE = 1
    """There is a result, and a run would make it again."""
    MISSING = 2
    """The stage has not processed the page."""


@dataclass(frozen=True)
class RunSetup:
    """What a run of a project takes besides the settings of its stages."""

    images: Mapping[ImageId, ImageMetadata] = field(default_factory=dict)
    """Size and resolution of each scan, as the project stores them."""
    stage_list: tuple[Stage, ...] = DEFAULT_STAGES
    """The stages that run, first to last."""
    black_on_white_detection: BlackOnWhiteDetection = field(
        default_factory=BlackOnWhiteDetection
    )
    """Which stages take the polarity measured on the page."""
    tiff_compressions: TiffCompressions = field(default_factory=TiffCompressions)
    """Methods the output files are written with."""
    output_names: Mapping[PageId, str] = field(default_factory=dict)
    """Output file name of every page."""
    output_records: Mapping[PageId, PageOutputRecord] = field(default_factory=dict)
    """What the output files were rendered from."""
    files_on_disk: Mapping[PageId, FilesOnDisk] = field(default_factory=dict)
    """The output files and scans as last seen. The files of a page count as unchanged
    unless it has an entry for its current record.
    """


_REMEMBERED = 2
"""Answers kept per page and stage, so that undo and redo find theirs again."""

type _Answer = tuple[tuple[object, ...], PageStatus]
"""A page's status and the inputs it follows from."""


class PageStatusCheck:
    """Tells the status of pages and remembers it while nothing changes for them."""

    def __init__(self) -> None:
        """Start without any answer."""
        self._answers: dict[tuple[PageId, FilterStage], tuple[_Answer, ...]] = {}

    def forget_others(self, pages: Iterable[PageId]) -> None:
        """Drop what is remembered of all pages but these.

        Args:
            pages (Iterable[PageId]): The pages to keep the answers of.
        """
        kept = set(pages)
        self._answers = {
            key: answers for key, answers in self._answers.items() if key[0] in kept
        }

    def at(
        self, stages: StageSequence, stage: FilterStage, setup: RunSetup
    ) -> Callable[[PageId], PageStatus]:
        """Ask about a stage.

        Args:
            stages (StageSequence): The project's settings; only read.
            stage (FilterStage): The stage. While it cannot run, a page with a result
                counts as up to date.
            setup (RunSetup): What the run would take.

        Returns:
            Callable[[PageId], PageStatus]: Tells the status of a page from its current
            settings. What pages have in common is read once, so ask again after
            that changed.
        """
        question = _Question(stages, stage, setup)

        def status_of(page: PageId) -> PageStatus:
            inputs = _inputs(page, question)
            known = self._answers.get((page, stage), ())
            answer = next((each for each in known if each[0] == inputs), None)
            if answer is None:
                answer = (inputs, _check(page, question))
            others = [each for each in known if each is not answer]
            self._answers[page, stage] = (answer, *others[: _REMEMBERED - 1])
            return answer[1]

        return status_of


@dataclass(frozen=True)
class _Question:
    """What the answers for all pages have in common."""

    stages: StageSequence
    """The project's settings."""
    stage: FilterStage
    """The stage asked about."""
    setup: RunSetup
    """What the run would take."""

    @cached_property
    def runs(self) -> bool:
        """Whether :attr:`stage` is among the stages that run."""
        return self.stage in run_order(self.setup.stage_list)

    @cached_property
    def defaults(self) -> dict[str, Any]:
        """The stage-wide values."""
        return collect_stage_defaults(self.stages)

    @cached_property
    def defaults_that_count(self) -> dict[str, Any]:
        """The stage-wide values that can change a page."""
        return {
            key: value
            for key, value in self.defaults.items()
            if key not in VIEW_ONLY_DEFAULTS
        }

    @cached_property
    def aggregate_mm(self) -> ContentSize:
        """The size that aligned pages share."""
        return self.stages.page_layout_filter.settings.get_aggregate_hard_size_mm()


def _inputs(page: PageId, question: _Question) -> tuple[object, ...]:
    """Return everything that decides a page's status, comparable by value."""
    setup, at_output = question.setup, question.stage is FilterStage.OUTPUT
    orientation = question.stages.fix_orientation_filter
    aligned = question.stages.page_layout_filter.get_alignment(page)
    sized_by_others = at_output and aligned.aligned_with_others()
    return (
        setup.stage_list,
        setup.black_on_white_detection,
        question.defaults_that_count,
        setup.images.get(page.image_id),
        orientation.get_rotation(page.image_id),
        orientation.get_trim(page.image_id),
        [
            (settings.is_params_set(page), settings.get_params(page))
            for settings in _page_settings(question.stages)
        ],
        question.aggregate_mm if sized_by_others else None,
        (
            setup.tiff_compressions,
            setup.output_names.get(page),
            setup.output_records.get(page),
            setup.files_on_disk.get(page),
        )
        if at_output
        else None,
    )


def _check(page: PageId, question: _Question) -> PageStatus:
    """Work out a page's status.

    Args:
        page (PageId): The page.
        question (_Question): What all pages have in common.
    """
    setup, stage = question.setup, question.stage
    record = setup.output_records.get(page)
    name = setup.output_names.get(page)
    files = setup.files_on_disk.get(page)
    if files is not None and files.record != record:
        files = None
    at_output = stage is FilterStage.OUTPUT
    if at_output:
        seen = {} if files is None else files.files
        gone = {key for key, stamp in seen.items() if stamp is None}
        processed = record is not None and name not in gone
    else:
        processed = is_processed(question.stages, stage, page)
    needs_result = stage in (FilterStage.PAGE_LAYOUT, FilterStage.OUTPUT)
    if needs_result and not processed:
        return PageStatus.MISSING
    without_a_run = PageStatus.UP_TO_DATE if processed else PageStatus.MISSING
    metadata = setup.images.get(page.image_id)
    if not question.runs or not metadata or not (metadata.width and metadata.height):
        return without_a_run
    # Checking a page stores what a run would, so it works on a copy.
    copy = _copy_page(question.stages, page, question.defaults)
    try:
        up_to_date = is_settled(
            page,
            copy,
            PipelineOptions(
                stages=setup.stage_list,
                end_stage=stage,
                dpi=effective_dpi(metadata.dpi),
                black_on_white_detection=setup.black_on_white_detection,
            ),
            (metadata.width, metadata.height),
        )
    except StageListError:
        # A list can work for the other pages and not for this scan, such as one
        # that is turned while Fix Orientation is left out.
        return without_a_run
    if up_to_date and at_output and record is not None:
        if files is not None and files.source is None:
            # A run cannot make this page again, and the page itself says why.
            files = replace(files, source=record.source)
        files_unchanged = files is None or files.unchanged
        up_to_date = (
            files_unchanged
            and name in record.files
            and (
                record.params_hash
                == output_params_hash(
                    copy,
                    page,
                    dpi_override=metadata.dpi if metadata.is_dpi_ok() else None,
                    default_dpi=FALLBACK_DPI,
                    tiff_compressions=setup.tiff_compressions,
                    aggregate_mm=question.aggregate_mm,
                    measures_polarity=setup.black_on_white_detection.output,
                    stage_list=setup.stage_list,
                )
            )
        )
    if up_to_date:
        return PageStatus.UP_TO_DATE
    return PageStatus.OUT_OF_DATE if processed else PageStatus.MISSING


def is_processed(stages: StageSequence, stage: FilterStage, page: PageId) -> bool:
    """Tell whether a run took a page through a stage above Output, however long ago.

    Settings alone do not say so: a default profile and "Apply to" store them for
    pages that no run has reached.

    Args:
        stages (StageSequence): The project's settings.
        stage (FilterStage): The stage. The files of Output are not in the settings.
        page (PageId): The page.
    """
    match stage:
        case FilterStage.PAGE_SPLIT:
            return stages.page_split_filter.get_page_layout(page) is not None
        case FilterStage.DESKEW:
            return not stages.deskew_filter.get_params(page).dependencies.is_null()
        case FilterStage.SELECT_CONTENT:
            selection = stages.select_content_filter.get_params(page)
            return bool(selection.dependencies.rotated_page_outline)
        case FilterStage.PAGE_LAYOUT:
            return stages.page_layout_filter.get_params(page).is_measured()
    return True


def _page_settings(stages: StageSequence) -> list[Any]:
    """Return the settings of the stages that store parameters per page."""
    per_page = [stage for stage in FilterStage if stage != FilterStage.FIX_ORIENTATION]
    return [stages.filter_at(stage).settings for stage in per_page]


def _copy_page(
    stages: StageSequence, page: PageId, defaults: dict[str, Any]
) -> StageSequence:
    """Return stages that hold the settings of one page alone.

    Args:
        stages (StageSequence): The project's settings; only read.
        page (PageId): The page, which gets no settings where it has none.
        defaults (dict[str, Any]): The stage-wide values of ``stages``.
    """
    copy = restore_stages(defaults, {})
    orientation = stages.fix_orientation_filter.settings
    if orientation.has_params(page.image_id):
        copy.fix_orientation_filter.settings.load_params(
            page.image_id, orientation.dump_params(page.image_id)
        )
    for source, target in zip(
        _page_settings(stages), _page_settings(copy), strict=True
    ):
        if source.is_params_set(page):
            target.set_params(page, source.get_params(page))
    return copy
