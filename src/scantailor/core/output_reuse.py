"""Decide whether a page's output files can be kept instead of rendered again.

A batch records, per written page, a digest of everything that decides its
output and the size and modification time of its source and output files. A
later batch keeps a page whose digest and files still match, as upstream's
output stage does with its stored output parameters.
"""

import functools
import hashlib
import json
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from scantailor.core.models import Dpi, PageId
from scantailor.core.pipeline import DEFAULT_STAGES, run_order
from scantailor.core.project import FileStamp, PageOutputRecord
from scantailor.core.settings import TiffCompressions
from scantailor.core.stage_params import (
    STAGE_KEYS,
    collect_effective_stage_params,
    collect_stage_defaults,
)
from scantailor.core.stage_sequence import (
    FilterStage,
    StageSequence,
)
from scantailor.core.stages import Stage
from scantailor.dewarping.metrics import DewarpMetrics
from scantailor.filters.deskew.dependencies import DETECTION_SETTINGS
from scantailor.filters.deskew.params import KEPT_DETECTIONS
from scantailor.filters.page_layout.params import ContentSize
from scantailor.filters.select_content.params import DRAWING_FIELDS

RECORD_FORMAT = 7
"""Number that goes into every page's digest.

Bump it when a change to rendering makes earlier output files stale.
"""

OUTPUT_FILES_LOCK = threading.Lock()
"""Held while an output file is read, renamed or deleted.

Windows refuses to rename or delete a file that another thread has open.
"""

VIEW_ONLY_DEFAULTS = frozenset({"page_layout_middle_rect_shown", "page_layout_guides"})
"""Stage-wide values that only steer the interactive view, never a page's pixels."""

_DEFAULTS_COUNTED_PER_PAGE = frozenset(
    {
        "page_split_layout_type",
        "output_dpi",
        "output_color_mode",
        "output_despeckle_level",
        "deskew_auto_oblique",
        "page_layout_frozen_aggregate_size",
    }
)
"""Stage-wide values that the digest has in another form.

They reach a page only through its effective parameters or, for the frozen size, through
the aggregate size.
"""


_STAGE_OF_DEFAULT = {
    "page_detection_box": FilterStage.SELECT_CONTENT,
    "page_detection_tolerance": FilterStage.SELECT_CONTENT,
    "deskew_content_based": FilterStage.DESKEW,
}
"""The stage whose detection reads each stage-wide value the digest has.

A value missing here counts as Output's, which at worst renders a page once
too often.
"""


def output_params_hash(
    stages: StageSequence,
    page: PageId,
    *,
    dpi_override: Dpi | None,
    default_dpi: float,
    tiff_compressions: TiffCompressions,
    aggregate_mm: ContentSize,
    measures_polarity: bool,
    stage_list: Sequence[Stage] = DEFAULT_STAGES,
) -> str:
    """Digest everything that decides how a page's output files come out.

    That is the page's effective parameters at every listed stage, the
    stage-wide values that detection reads directly, the aggregate page size
    when the page is aligned with the others, the resolution it is read at, the
    TIFF compression it is written with and, unless the user chose the page's
    polarity, whether Output measures it. A stage list that runs in another
    order than the default is part of the digest too, as the order it runs in,
    and so is the version of each listed stage past the first.

    Args:
        stages (StageSequence): Settings the page would be rendered with.
        page (PageId): The page.
        dpi_override (Dpi | None): Project resolution of the page's image.
        default_dpi (float): Resolution for sources that do not define one.
        tiff_compressions (TiffCompressions): Methods the files are written with.
        aggregate_mm (ContentSize): The shared size of aligned pages. The caller
            takes it once per batch, since computing it reads every page's
            layout.
        measures_polarity (bool): Whether Output takes the polarity measured on
            pages without a chosen one.
        stage_list (Sequence[Stage]): The stages the page runs through.

    Returns:
        str: A hex digest; equal digests mean equal output.
    """
    order = run_order(stage_list)
    chosen = stages.output_filter.get_params(page).black_on_white_set_manually
    aligned = stages.page_layout_filter.get_params(page).alignment.aligned_with_others()
    defaults = {
        key: value
        for key, value in collect_stage_defaults(stages).items()
        if key not in VIEW_ONLY_DEFAULTS | _DEFAULTS_COUNTED_PER_PAGE
        and _STAGE_OF_DEFAULT.get(key, FilterStage.OUTPUT) in order
    }
    params = collect_effective_stage_params(stages, [page])
    for entry in params[STAGE_KEYS[FilterStage.DESKEW]]:
        for name in DETECTION_SETTINGS:
            del entry["params"]["dependencies"][name]
        for name in KEPT_DETECTIONS:
            del entry["params"][name]
    if not deskew_follows_select_content(order):
        for entry in params[STAGE_KEYS[FilterStage.SELECT_CONTENT]]:
            for name in DRAWING_FIELDS:
                del entry["params"][name]
    for stage in set(FilterStage) - set(order):
        # Fix Orientation has an entry only for an image with a turn or a trim.
        params.pop(STAGE_KEYS[stage], None)
    aligned = aligned and FilterStage.PAGE_LAYOUT in order
    data: dict[str, Any] = {
        "format": RECORD_FORMAT,
        "params": params,
        "defaults": defaults,
        "aggregate": aggregate_mm.model_dump(mode="json") if aligned else None,
        "dpi_override": None
        if dpi_override is None
        else dpi_override.model_dump(mode="json"),
        "default_dpi": default_dpi,
        "tiff_compressions": [tiff_compressions.bw.name, tiff_compressions.color.name],
        "measures_polarity": measures_polarity and not chosen,
    }
    if order != list(FilterStage):
        # The default order is left out because the records of older versions,
        # which name no order, must still match.
        data["stages"] = [STAGE_KEYS[stage] for stage in order]
    versions = {stage.id: stage.version for stage in stage_list if stage.version != 1}
    if versions:
        # Version 1 is left out because those records name no version either.
        data["stage_versions"] = versions
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def deskew_follows_select_content(order: Sequence[FilterStage]) -> bool:
    """Tell whether Deskew turns the view after Select Content.

    The boxes are then taken from the drawings again, in the turned view, so the
    stored boxes alone do not decide the page.

    Args:
        order (Sequence[FilterStage]): The stages as they run.
    """
    select_content, deskew = FilterStage.SELECT_CONTENT, FilterStage.DESKEW
    return select_content in order and deskew in order[order.index(select_content) :]


def build_record(
    page: PageId,
    params_hash: str,
    output_dir: Path,
    written: Iterable[Path],
    dewarp_metrics: DewarpMetrics | None = None,
) -> PageOutputRecord | None:
    """Record the files just written for a page.

    Args:
        page (PageId): The page.
        params_hash (str): :func:`output_params_hash` of the settings it was
            rendered with.
        output_dir (pathlib.Path): The output folder the files are in.
        written (Iterable[pathlib.Path]): Every file written for the page.
        dewarp_metrics (DewarpMetrics | None): What automatic dewarping found on
            the page; None when it did not run or had nothing to work on.

    Returns:
        PageOutputRecord | None: The record, or None when the source or a
            written file cannot be stamped, so the page is rendered next time.
    """
    source = FileStamp.of(page.image_id.file_path)
    if source is None:
        return None
    files: dict[str, FileStamp] = {}
    for path in written:
        stamp = FileStamp.of(path)
        if stamp is None:
            return None
        files[_relative_key(path, output_dir)] = stamp
    return PageOutputRecord(
        page=page,
        params_hash=params_hash,
        source=source,
        files=files,
        dewarp_metrics=dewarp_metrics,
        dewarp_metrics_noted=True,
    )


def _relative_key(path: Path, output_dir: Path) -> str:
    return PurePosixPath(Path(path).relative_to(output_dir)).as_posix()


@dataclass(frozen=True)
class FilesOnDisk:
    """A page's scan and output files as found, to compare with a record."""

    record: PageOutputRecord
    """What they are compared with."""
    source: FileStamp | None
    """The scan, or None when it cannot be found."""
    files: dict[str, FileStamp | None]
    """The files that :attr:`record` names, or None for each that is gone."""

    @classmethod
    def of(
        cls,
        record: PageOutputRecord,
        output_dir: Path,
        stamp: Callable[[Path], FileStamp | None] = FileStamp.of,
    ) -> FilesOnDisk:
        """Look for the files of a record.

        Args:
            record (PageOutputRecord): The record.
            output_dir (pathlib.Path): The project's output folder.
            stamp (Callable[[pathlib.Path], FileStamp | None]): Looks at one file.
        """
        return cls(
            record,
            stamp(record.page.image_id.file_path),
            {key: stamp(output_dir / PurePosixPath(key)) for key in record.files},
        )

    @property
    def unchanged(self) -> bool:
        """Whether every file is the one that was recorded."""
        return self.source == self.record.source and self.files == self.record.files


def find_files(
    records: Mapping[PageId, PageOutputRecord],
    output_dir: Path,
    stopped: Callable[[], bool],
) -> dict[PageId, FilesOnDisk]:
    """Look for the files of many pages, each file and folder once.

    The files of a folder that cannot be reached count as gone without a look at each,
    as every look at a lost network drive can take many seconds.

    Args:
        records (Mapping[PageId, PageOutputRecord]): The records of the pages.
        output_dir (pathlib.Path): The project's output folder.
        stopped (Callable[[], bool]): Asked before each page; True ends the search.
    """
    reachable = functools.cache(Path.is_dir)

    @functools.cache
    def stamp(path: Path) -> FileStamp | None:
        return FileStamp.of(path) if reachable(path.parent) else None

    found: dict[PageId, FilesOnDisk] = {}
    for page, record in records.items():
        if stopped():
            break
        found[page] = FilesOnDisk.of(record, output_dir, stamp)
    return found


def is_reusable(
    record: PageOutputRecord,
    params_hash: str,
    output_dir: Path,
    output_name: str,
) -> bool:
    """Tell whether a page's existing output files can stand for a new render.

    Args:
        record (PageOutputRecord): What the files were rendered from.
        params_hash (str): :func:`output_params_hash` of the current settings.
        output_dir (pathlib.Path): The project's output folder.
        output_name (str): The page's current output file name.

    Returns:
        bool: True when the settings, the source file and every recorded output
            file are as they were, and the main output file is among them.
    """
    return (
        record.params_hash == params_hash
        and output_name in record.files
        and FilesOnDisk.of(record, output_dir).unchanged
    )


def read_reusable(
    record: PageOutputRecord,
    params_hash: str,
    output_dir: Path,
    output_name: str,
) -> bytes | None:
    """Read a page's main output file if :func:`is_reusable` accepts the page.

    Args:
        record (PageOutputRecord): What the files were rendered from.
        params_hash (str): :func:`output_params_hash` of the current settings.
        output_dir (pathlib.Path): The project's output folder.
        output_name (str): The page's current output file name.

    Returns:
        bytes | None: The file's contents, or None when the page must be
            rendered or its file cannot be read.
    """
    if not is_reusable(record, params_hash, output_dir, output_name):
        return None
    path = output_dir / output_name
    with OUTPUT_FILES_LOCK:
        try:
            data = path.read_bytes()
        except OSError:
            return None
        # A file replaced since the check above may hold another picture.
        return data if FileStamp.of(path) == record.files[output_name] else None
