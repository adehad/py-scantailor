"""Project management for ScanTailor.

Handles loading, saving, and managing ScanTailor projects. Supports:
- JSON format (primary, for new projects)
- XML format (read-only, for C++ ScanTailor compatibility)
"""

import json
import os
import stat
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal, Self

from loguru import logger
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    model_serializer,
    model_validator,
)

from scantailor.__about__ import __version__
from scantailor.core.known_values import Loss, LostPart, read_known_values
from scantailor.core.models import Dpi, ImageId, PageId, SubPage
from scantailor.core.pdf_source import PdfSource
from scantailor.core.project_migrations import (
    PROJECT_FORMAT,
    SPLIT_PAGES,
    STAGE_PARAMS_KEYS,
    default_stage_list,
    migrate_project_data,
    version_for_1_0_0,
)
from scantailor.dewarping.metrics import DewarpMetrics

LayoutDirection = Literal["LTR", "RTL"]

_MM_PER_INCH = 25.4
_MIN_RELIABLE_DPI = 150
_MAX_DPI = 9999
_MAX_PHYSICAL_SIZE_MM = 500
_MAX_USUAL_AREA_MM2 = 420 * 594 * 1.02
"""Area above which a page's size is taken for a wrong DPI, in square millimetres.

It is A2, the size of a two-page A3 spread, plus 2% for rounding. A larger page more
often comes from a wrong DPI than from large paper.
"""


class DpiStatus(IntEnum):
    """Status of DPI validation for an image."""

    OK = 0
    UNDEFINED = 1
    TOO_LARGE = 2
    TOO_SMALL = 3
    TOO_SMALL_FOR_PIXEL_SIZE = 4


class ImageMetadata(BaseModel):
    """Metadata for an image file."""

    width: int = Field(default=0, ge=0)
    """Image width in pixels."""
    height: int = Field(default=0, ge=0)
    """Image height in pixels."""
    dpi: Dpi = Field(default_factory=Dpi)
    """Resolution of the image."""
    size_confirmed: bool = False
    """Whether the user said an oversized page really is as large as :attr:`dpi` makes
    it.
    """

    def with_dpi(self, dpi: Dpi) -> ImageMetadata:
        """Return the metadata with another DPI, whose page size is unconfirmed.

        Args:
            dpi (Dpi): The resolution to set.

        Returns:
            ImageMetadata: This object if it already has that DPI, else a copy.
        """
        if dpi == self.dpi:
            return self
        return self.model_copy(update={"dpi": dpi, "size_confirmed": False})

    def with_pixels(self, width: int, height: int) -> ImageMetadata:
        """Return the metadata with other pixel sides, whose size is unconfirmed.

        Args:
            width (int): Image width in pixels.
            height (int): Image height in pixels.

        Returns:
            ImageMetadata: This object if it already has those sides, else a copy.
        """
        if (width, height) == (self.width, self.height):
            return self
        return self.model_copy(
            update={"width": width, "height": height, "size_confirmed": False}
        )

    def size_mm(self) -> tuple[float, float] | None:
        """Return the page's width and height in mm, or None without a DPI."""
        if not self.is_dpi_ok():
            return None
        return (
            _MM_PER_INCH * self.width / self.dpi.horizontal,
            _MM_PER_INCH * self.height / self.dpi.vertical,
        )

    def is_oversized(self) -> bool:
        """Check whether the DPI makes the page larger than A2."""
        size = self.size_mm()
        return size is not None and size[0] * size[1] > _MAX_USUAL_AREA_MM2

    def needs_dpi_check(self) -> bool:
        """Check whether the user has to set the DPI or confirm the page size."""
        return not self.is_dpi_ok() or (self.is_oversized() and not self.size_confirmed)

    def is_dpi_ok(self) -> bool:
        """Check that the DPI is defined on both axes.

        Implausible but defined values still count as OK; only the finer
        ``*_dpi_status`` methods report them.
        """
        return (
            self.horizontal_dpi_status() != DpiStatus.UNDEFINED
            and self.vertical_dpi_status() != DpiStatus.UNDEFINED
        )

    def horizontal_dpi_status(self) -> DpiStatus:
        """Check the status of horizontal DPI."""
        return self._dpi_status(self.width, self.dpi.horizontal)

    def vertical_dpi_status(self) -> DpiStatus:
        """Check the status of vertical DPI."""
        return self._dpi_status(self.height, self.dpi.vertical)

    @staticmethod
    def _dpi_status(pixel_size: int, dpi: int) -> DpiStatus:
        """Determine DPI status based on pixel size and DPI value.

        Args:
            pixel_size (int): Size in pixels along the axis the DPI applies to.
            dpi (int): DPI value.

        Returns:
            DpiStatus: The status of the DPI value.
        """
        if dpi <= 1:
            return DpiStatus.UNDEFINED
        if dpi < _MIN_RELIABLE_DPI:
            return DpiStatus.TOO_SMALL
        if dpi > _MAX_DPI:
            return DpiStatus.TOO_LARGE
        # A physical size this large usually means the DPI is wrong, and a DPI
        # that is too low inflates memory use quadratically.
        if _MM_PER_INCH * pixel_size / dpi > _MAX_PHYSICAL_SIZE_MM:
            return DpiStatus.TOO_SMALL_FOR_PIXEL_SIZE
        return DpiStatus.OK


class ImageInfo(BaseModel):
    """Information about an image in the project."""

    id: ImageId
    """Identifier for the image."""
    metadata: ImageMetadata = Field(default_factory=ImageMetadata)
    """Image dimensions and DPI."""
    num_sub_pages: int = Field(default=1, ge=1, le=2)
    """Number of logical pages (1 or 2)."""
    left_half_removed: bool = False
    """Whether left half was removed."""
    right_half_removed: bool = False
    """Whether right half was removed."""


class PageInfo(BaseModel):
    """Information about a logical page."""

    page_id: PageId
    """Identifier for the page."""
    image_info: ImageInfo
    """Information about the source image."""


class StageListEntry(BaseModel):
    """One stage of a project's stage list."""

    model_config = ConfigDict(frozen=True)

    id: str
    """The stage's name in a stage list, :attr:`~scantailor.core.stages.Stage.id`."""
    version: int = 1
    """The :attr:`~scantailor.core.stages.Stage.version` its values were saved by."""
    writes: tuple[str, ...] | None = Field(
        default=None, exclude_if=lambda names: names is None
    )
    """What the stage writes, by :func:`~scantailor.core.stages.stored_names`.

    A version without the stage finds out from it which other stages can run. None
    when the file does not say.
    """
    _unknown: dict[str, Any] = PrivateAttr(default_factory=dict)

    @property
    def unknown(self) -> Mapping[str, Any]:
        """What the file says of the stage that this version has no field for."""
        return self._unknown

    @model_validator(mode="wrap")
    @classmethod
    def _gather_unknown(
        cls, data: Any, handler: ModelWrapValidatorHandler[Self]
    ) -> Self:
        if not isinstance(data, dict):
            return handler(data)
        fields = cls.model_fields
        entry = handler({name: data[name] for name in data if name in fields})
        entry._unknown.update((name, data[name]) for name in data if name not in fields)
        return entry

    @model_serializer(mode="wrap")
    def _with_unknown(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return {**handler(self), **self._unknown}


def _default_stages() -> list[StageListEntry]:
    return [StageListEntry(**entry) for entry in default_stage_list()]


class StageParamsEntry(BaseModel):
    """Serialised parameters of one filter stage for one page."""

    page: PageId
    """The page the parameters belong to.

    Stages that store parameters per image use the image's single-page id.
    """
    params: dict[str, Any]
    """The stage's Params model dumped as JSON data."""


class PageTextGeometry(BaseModel):
    """How one output page relates to its source page, for carrying text over."""

    page: PageId
    """The page."""
    geometry: dict[str, Any]
    """A :class:`~scantailor.core.text_geometry.TextGeometry` dumped as JSON data.

    It is kept as data so that loading a project needs no PDF library.
    """
    params_hash: str | None = None
    """:attr:`PageOutputRecord.params_hash` of the output it describes.

    None when it comes from an older project file, which did not note it.
    """


class FileStamp(BaseModel):
    """Size and modification time that tell whether a file was replaced or edited."""

    model_config = ConfigDict(frozen=True)

    size: int = Field(ge=0)
    """File size in bytes."""
    mtime_ns: int
    """Modification time in nanoseconds since the epoch."""

    @classmethod
    def of(cls, path: Path) -> FileStamp | None:
        """Stamp a file as it is now.

        Args:
            path (pathlib.Path): The file.

        Returns:
            FileStamp | None: Its stamp, or None when it is not a readable file.
        """
        try:
            status = path.stat()
        except OSError:
            return None
        if not stat.S_ISREG(status.st_mode):
            return None
        return cls(size=status.st_size, mtime_ns=status.st_mtime_ns)


class PageOutputRecord(BaseModel):
    """What a page's output files were rendered from, so a batch can reuse them."""

    page: PageId
    """The page."""
    params_hash: str
    """Digest of everything that decides the page's output pixels and encoding; see
    :func:`~scantailor.core.output_reuse.output_params_hash`.
    """
    source: FileStamp
    """The source image file as it was rendered."""
    files: dict[str, FileStamp]
    """Every file written for the page, keyed by its POSIX path relative to the output
    folder, as written.
    """
    dewarp_metrics: DewarpMetrics | None = None
    """What automatic dewarping found on the page; None when it did not run or had
    nothing to work on.
    """
    dewarp_metrics_noted: bool = False
    """Whether :attr:`dewarp_metrics` was noted.

    An older project file did not note it, so None there says nothing.
    """


class OutputFileLabel(BaseModel):
    """The number that tells apart source files sharing a file name.

    It appears in the output file name as ``name(label).tif``. The labels
    outlive the images: removing a page keeps its file's label, so the other
    outputs keep their names.
    """

    file_path: Path
    """The source file."""
    label: int = Field(ge=0)
    """Zero for the first file of a name, then counting up."""


def assign_output_file_labels(
    files: Iterable[Path], known: Mapping[Path, int] | None = None
) -> dict[Path, int]:
    """Give every source file an output label, keeping the known ones.

    A file without a label gets one more than the highest label of any file
    with the same name, or zero when it is the first of its name.

    Args:
        files (Iterable[pathlib.Path]): Source files in project order; the order decides
            which colliding file gets which new label.
        known (Mapping[pathlib.Path, int] | None): Labels to keep, for instance those
            written by an earlier session.

    Returns:
        dict[pathlib.Path, int]:
            The known labels plus a label for each file in ``files``.
    """
    labels = dict(known or {})
    highest: dict[str, int] = {}
    for file_path, label in labels.items():
        highest[file_path.name] = max(highest.get(file_path.name, -1), label)
    for file_path in files:
        if file_path not in labels:
            labels[file_path] = highest.get(file_path.name, -1) + 1
            highest[file_path.name] = labels[file_path]
    return labels


class Project(BaseModel):
    """A ScanTailor project."""

    format: int = Field(default=PROJECT_FORMAT, strict=True)
    """Project file format, see :mod:`scantailor.core.project_migrations`."""
    written_by: str | None = None
    """The ScanTailor version that last saved the file; None when it did not say."""
    output_directory: Path = Field(default_factory=lambda: Path("out"))
    """Directory for output files."""
    layout_direction: LayoutDirection = "LTR"
    """Text layout direction (LTR or RTL)."""
    images: list[ImageInfo] = Field(default_factory=list)
    """List of images in the project."""
    selected_page: PageId | None = None
    """Currently selected page."""
    stages: list[StageListEntry] = Field(default_factory=_default_stages)
    """The stages the project runs, first to last.

    It can hold stages this version cannot run, see
    :func:`~scantailor.core.stage_list.kept_stages`.
    """
    unlisted_stages: list[StageListEntry] = Field(
        default_factory=list, exclude_if=lambda entries: not entries
    )
    """The stages that left :attr:`stages`, as they were listed.

    Their values stay in the project, and an entry tells which version saved them. A
    stage that returns to the list gets its entry back. A stage that this version lacks
    is here only while the project has values of it.
    """
    stage_params: dict[str, list[StageParamsEntry]] = Field(default_factory=dict)
    """Explicitly set parameters of the pages in the page list, keyed by stage key (see
    :data:`~scantailor.core.project_migrations.STAGE_PARAMS_KEYS`).
    """
    unlisted_params: dict[str, list[StageParamsEntry]] = Field(default_factory=dict)
    """The parameters of :meth:`get_unlisted_pages`, keyed like :attr:`stage_params`.

    They wait here until the page returns. 1.0.0 ignores this field, and would count
    the pages in :attr:`stage_params` when it works out the size the pages share.
    A page that still has exactly :attr:`new_page_params` is left out.
    """
    new_page_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    """The parameters the default profile gave every page of a new scan, by stage key.

    A stage the profile leaves at the built-in defaults is not among them.
    """
    stage_defaults: dict[str, Any] = Field(default_factory=dict)
    """Stage-wide values that unset pages fall back to (see
    :func:`~scantailor.core.stage_params.collect_stage_defaults`).
    """
    output_file_labels: list[OutputFileLabel] = Field(default_factory=list)
    """Labels that keep output file names stable; see
    :func:`~scantailor.core.batch.output_file_names`.
    """
    pdf_sources: list[PdfSource] = Field(default_factory=list)
    """The PDFs the pages were rendered from."""
    text_geometry: list[PageTextGeometry] = Field(default_factory=list)
    """Geometry of pages written by a batch, so that their source text can be carried
    over in a later session.
    """
    output_records: list[PageOutputRecord] = Field(default_factory=list)
    """What each page's output files were rendered from, so a later batch skips pages
    that would come out the same.
    """

    def source_of(self, image_file: Path) -> PdfSource | None:
        """Return the source PDF that rendered an image file, if any.

        Args:
            image_file (pathlib.Path): Image file of the project, with its folder.

        Returns:
            PdfSource | None: The first source that rendered the file.
        """
        for source in self.pdf_sources:
            if source.page_index(image_file) is not None:
                return source
        return None

    def get_pages(self) -> list[PageId]:
        """Get all page IDs in the project, respecting layout direction.

        Returns:
            list[PageId]: All pages in display order.
        """
        return [page for info in self.images for page in self.pages_of_image(info)]

    def get_image_pages(self) -> list[PageId]:
        """Get one page per image, for the stages that work on whole images.

        Returns:
            list[PageId]: The first page of each image, in display order. It
                stands for the whole image, so a two-page spread appears once.
        """
        return [self.pages_of_image(info)[0] for info in self.images]

    def get_unlisted_pages(self) -> list[PageId]:
        """Get the whole scans and halves that can return to the page list.

        A half is out of it while its scan counts as one page, and a whole scan while
        it is split. A removed half is not among them, since its settings are gone.
        """
        listed = set(self.get_pages())
        return [
            page
            for info in self.images
            for sub_page in SubPage
            if not (sub_page is SubPage.LEFT_PAGE and info.left_half_removed)
            and not (sub_page is SubPage.RIGHT_PAGE and info.right_half_removed)
            and (page := PageId(image_id=info.id, sub_page=sub_page)) not in listed
        ]

    @property
    def known_stages(self) -> list[StageListEntry]:
        """The entries of :attr:`stages`, then those of stages that left it.

        An entry of :attr:`unlisted_stages` with a listed id does not count.
        """
        listed = {entry.id for entry in self.stages}
        left = [entry for entry in self.unlisted_stages if entry.id not in listed]
        return [*self.stages, *left]

    @property
    def splits_pages(self) -> bool:
        """Whether Split Pages is in :attr:`stages`."""
        return any(stage.id == SPLIT_PAGES for stage in self.stages)

    def pages_of_image(self, image_info: ImageInfo) -> list[PageId]:
        """List the pages one image contributes, in display order.

        Without Split Pages in :attr:`stages` that is the whole image, whatever the
        image's page count and removed half, which stay for when the stage returns.

        Args:
            image_info (ImageInfo): The image; it need not be in the project,
                so a copy with another page count shows what that count gives.

        Returns:
            list[PageId]: One page, or the two halves in reading order.
        """
        if not self.splits_pages:
            return [PageId(image_id=image_info.id)]
        if image_info.num_sub_pages == 1:
            if image_info.left_half_removed:
                sub_page = SubPage.RIGHT_PAGE
            elif image_info.right_half_removed:
                sub_page = SubPage.LEFT_PAGE
            else:
                sub_page = SubPage.SINGLE_PAGE
            return [PageId(image_id=image_info.id, sub_page=sub_page)]
        halves = [SubPage.LEFT_PAGE, SubPage.RIGHT_PAGE]
        if self.layout_direction == "RTL":
            halves.reverse()
        return [PageId(image_id=image_info.id, sub_page=half) for half in halves]

    def add_image(
        self, image_id: ImageId, metadata: ImageMetadata | None = None
    ) -> ImageInfo:
        """Add an image to the project.

        Args:
            image_id (ImageId): The image identifier.
            metadata (ImageMetadata | None): Optional metadata for the image.

        Returns:
            ImageInfo: The created image info.
        """
        info = ImageInfo(
            id=image_id,
            metadata=metadata or ImageMetadata(),
        )
        self.images.append(info)
        return info

    def insert_image(
        self,
        image_info: ImageInfo,
        existing: ImageId | None,
        *,
        before: bool,
    ) -> list[PageId]:
        """Insert an image next to an image already in the project.

        Args:
            image_info (ImageInfo): The image to insert. Both halves of a
                two-page image are kept; for a one-page image, removing both
                halves is read as removing none.
            existing (ImageId | None): The image to insert beside. None with
                ``before=True`` appends at the end.
            before (bool): Insert before ``existing`` rather than after it.

        Returns:
            list[PageId]: The pages the image adds, in display order; empty if
                ``existing`` is not in the project (and is not the append case).
        """
        if existing is None:
            if not before:
                return []
            position = len(self.images)
        else:
            position = next(
                (n for n, info in enumerate(self.images) if info.id == existing),
                None,
            )
            if position is None:
                return []
            if not before:
                position += 1

        both_removed = image_info.left_half_removed and image_info.right_half_removed
        if image_info.num_sub_pages == 2 or both_removed:
            image_info = image_info.model_copy(
                update={"left_half_removed": False, "right_half_removed": False}
            )
        self.images.insert(position, image_info)
        return self.pages_of_image(image_info)

    def insert_images(
        self,
        image_infos: Sequence[ImageInfo],
        existing: ImageId | None,
        *,
        before: bool,
    ) -> list[PageId]:
        """Insert several images as one block, keeping their given order.

        Args:
            image_infos (Sequence[ImageInfo]): Images in the order they should
                appear, such as the pages of a multi-page TIFF.
            existing (ImageId | None): The image to insert beside; see
                :meth:`insert_image`.
            before (bool): Insert the block before ``existing`` rather than after.

        Returns:
            list[PageId]: The pages added, in display order.
        """
        added: list[PageId] = []
        anchor = existing
        for image_info in image_infos:
            pages = self.insert_image(image_info, anchor, before=before)
            if not pages:
                break
            added.extend(pages)
            if not before:
                anchor = image_info.id
        return added

    def remove_pages(self, pages: Iterable[PageId]) -> list[PageId]:
        """Remove pages, whole images or single halves of split images.

        Removing a single-page entry removes its image. Removing one half of a
        two-page image keeps the other half as a one-page image; removing both
        halves removes the image. Parameters of pages that remain are kept and
        those of removed pages are dropped.

        Args:
            pages (Iterable[PageId]): Pages to remove; pages not in the project
                are ignored.

        Returns:
            list[PageId]: The pages that were removed, in display order.
        """
        wanted = set(pages)
        present = self.get_pages()
        doomed = [page for page in present if page in wanted]
        if not doomed:
            return []
        doomed_set = set(doomed)

        remaining: list[ImageInfo] = []
        for info in self.images:
            image_pages = self.pages_of_image(info)
            kept = [page for page in image_pages if page not in doomed_set]
            if len(kept) == len(image_pages):
                remaining.append(info)
            elif kept:
                removed_half = next(p for p in image_pages if p in doomed_set)
                remaining.append(
                    info.model_copy(
                        update={
                            "num_sub_pages": 1,
                            "left_half_removed": removed_half.sub_page
                            == SubPage.LEFT_PAGE,
                            "right_half_removed": removed_half.sub_page
                            == SubPage.RIGHT_PAGE,
                        }
                    )
                )
        self.images = remaining

        surviving_images = {info.id for info in remaining}
        survivors = set(self.get_pages())
        if self.selected_page is not None and self.selected_page not in survivors:
            self.selected_page = None
        self.stage_params = {
            stage: kept_entries
            for stage, entries in self.stage_params.items()
            if (
                kept_entries := [
                    entry
                    for entry in entries
                    if entry.page in survivors
                    or (
                        entry.page.sub_page == SubPage.SINGLE_PAGE
                        and entry.page.image_id in surviving_images
                    )
                ]
            )
        }
        self.unlisted_params = {
            stage: kept_entries
            for stage, entries in self.unlisted_params.items()
            if (
                kept_entries := [
                    entry
                    for entry in entries
                    if entry.page.image_id in surviving_images
                ]
            )
        }
        self.text_geometry = [
            entry for entry in self.text_geometry if entry.page in survivors
        ]
        self.output_records = [
            entry for entry in self.output_records if entry.page in survivors
        ]
        return doomed

    def store_source_size(self, image_id: ImageId, width: int, height: int) -> bool:
        """Record the size an image's file now decodes to.

        The file may have been replaced since the project recorded it. The
        resolution is left alone: a project resolution that differs from the
        file's may be one the user fixed.

        Args:
            image_id (ImageId): The decoded image.
            width (int): Width of the decoded pixels, before Fix Orientation.
            height (int): Height of the decoded pixels.

        Returns:
            bool: True if the stored size changed; False when it already
                matched or the image is not in the project.
        """
        info = next((i for i in self.images if i.id == image_id), None)
        if info is None or (info.metadata.width, info.metadata.height) == (
            width,
            height,
        ):
            return False
        logger.info(
            "{} is now {}x{} pixels, not {}x{}; storing the new size",
            image_id.file_path.name,
            width,
            height,
            info.metadata.width,
            info.metadata.height,
        )
        info.metadata = info.metadata.with_pixels(width, height)
        return True

    def restore_removed_half(self, image_id: ImageId) -> list[PageId]:
        """Bring back the half of a split image that was removed.

        Args:
            image_id (ImageId): The image whose removed half returns.

        Returns:
            list[PageId]: The pages of the image afterwards, in display order;
                empty if the image is unknown or has no removed half.
        """
        for position, info in enumerate(self.images):
            if info.id != image_id:
                continue
            if not (info.left_half_removed or info.right_half_removed):
                return []
            restored = info.model_copy(
                update={
                    "num_sub_pages": 2,
                    "left_half_removed": False,
                    "right_half_removed": False,
                }
            )
            self.images[position] = restored
            return self.pages_of_image(restored)
        return []

    def set_text_geometry(
        self, page: PageId, geometry: dict[str, Any], params_hash: str | None = None
    ) -> None:
        """Remember how a page's output relates to its source page.

        Args:
            page (PageId): The page.
            geometry (dict[str, Any]): A
                :class:`~scantailor.core.text_geometry.TextGeometry` dumped as JSON
                data.
            params_hash (str | None): Digest in the output record it belongs to.
        """
        kept = [entry for entry in self.text_geometry if entry.page != page]
        entry = PageTextGeometry(page=page, geometry=geometry, params_hash=params_hash)
        self.text_geometry = [*kept, entry]

    def text_geometry_of(self, page: PageId) -> dict[str, Any] | None:
        """Return the geometry stored for a page, or None."""
        return next(
            (entry.geometry for entry in self.text_geometry if entry.page == page),
            None,
        )

    def output_record_map(self) -> dict[PageId, PageOutputRecord]:
        """Return the stored output records keyed by page."""
        return {entry.page: entry for entry in self.output_records}

    def set_output_records(self, records: Mapping[PageId, PageOutputRecord]) -> None:
        """Store new output records, replacing those of the same pages.

        Args:
            records (Mapping[PageId, PageOutputRecord]): Records by page, such as
                :attr:`~scantailor.core.batch.BatchResult.output_records`.
        """
        kept = [entry for entry in self.output_records if entry.page not in records]
        self.output_records = [*kept, *records.values()]

    def forget_output_records(self, pages: Iterable[PageId]) -> None:
        """Drop the output records of pages that no longer exist.

        Args:
            pages (Iterable[PageId]): Pages whose records go, such as
                :attr:`~scantailor.core.batch.BatchResult.replaced`.
        """
        gone = set(pages)
        self.output_records = [
            entry for entry in self.output_records if entry.page not in gone
        ]

    def most_common_dpi(self) -> Dpi | None:
        """Return the resolution most of the project's images were scanned at.

        Images without a usable DPI are left out of the count.

        Returns:
            Dpi | None: The resolution shared by more images than any other; None
            when no image has a usable DPI or two resolutions are equally common.
        """
        counts = Counter(
            info.metadata.dpi for info in self.images if info.metadata.is_dpi_ok()
        ).most_common(2)
        if not counts or (len(counts) == 2 and counts[0][1] == counts[1][1]):
            return None
        return counts[0][0]

    def image_ids(self) -> list[ImageId]:
        """Return the id of every image in the project."""
        return [info.id for info in self.images]

    def output_file_label_map(self) -> dict[Path, int]:
        """Return the stored output labels keyed by source file."""
        return {entry.file_path: entry.label for entry in self.output_file_labels}

    def register_output_file_labels(self) -> None:
        """Store a label for every source file of the project that lacks one."""
        labels = assign_output_file_labels(
            (info.id.file_path for info in self.images), self.output_file_label_map()
        )
        self.output_file_labels = [
            OutputFileLabel(file_path=file_path, label=label)
            for file_path, label in labels.items()
        ]

    def remap_image_paths(self, remap: Callable[[Path], Path]) -> None:
        """Replace the file path of every image, including in stored parameters.

        Args:
            remap (Callable[[pathlib.Path], pathlib.Path]):
                Maps an image file path to its new path.
        """

        def remap_id(image_id: ImageId) -> ImageId:
            return ImageId(file_path=remap(image_id.file_path), page=image_id.page)

        def remap_page(page: PageId) -> PageId:
            return PageId(image_id=remap_id(page.image_id), sub_page=page.sub_page)

        self.images = [
            info.model_copy(update={"id": remap_id(info.id)}) for info in self.images
        ]
        if self.selected_page is not None:
            self.selected_page = remap_page(self.selected_page)
        self.output_file_labels = [
            OutputFileLabel(file_path=remap(entry.file_path), label=entry.label)
            for entry in self.output_file_labels
        ]
        self.text_geometry = [
            entry.model_copy(update={"page": remap_page(entry.page)})
            for entry in self.text_geometry
        ]
        self.output_records = [
            entry.model_copy(update={"page": remap_page(entry.page)})
            for entry in self.output_records
        ]
        self.stage_params, self.unlisted_params = (
            {
                stage: [
                    StageParamsEntry(page=remap_page(entry.page), params=entry.params)
                    for entry in entries
                ]
                for stage, entries in params.items()
            }
            for params in (self.stage_params, self.unlisted_params)
        )

    def save(self, path: Path) -> None:
        """Save the project to a JSON file.

        Image and output paths are written relative to the project file when
        they can be, so a project moved together with its images still opens.

        Args:
            path (pathlib.Path): Path to save the project to.
        """
        self.register_output_file_labels()
        self.format = PROJECT_FORMAT
        self.written_by = __version__
        data = self.model_dump(mode="json")
        entries = [entry.model_dump() for entry in self.known_stages]
        data = {"version": version_for_1_0_0(entries), **data}
        base = path.resolve().parent
        _map_paths(data, lambda stored: _to_stored_path(Path(stored), base))
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LoadedProject:
        """Load a project together with what this version does not know in it.

        The content decides between the JSON and the XML format.

        Args:
            path (pathlib.Path): Path to the project file.

        Returns:
            LoadedProject: The project and what was left out of it, which is
                nothing for an XML project.

        Raises:
            ValueError: If the file format is not recognized, or a broken value
                has no usable default.
        """
        from scantailor.core.xml_reader import decode_project_bytes

        content = decode_project_bytes(path.read_bytes())

        # Detect format by content
        stripped = content.lstrip()
        if stripped.startswith("{"):
            try:
                data = json.loads(content)
            except RecursionError as error:
                msg = f"Nested too deeply for a project file: {path}"
                raise ValueError(msg) from error
            migrate_project_data(data)
            unreadable = _take_unreadable_stages(data)
            base = path.resolve().parent
            _map_paths(data, lambda stored: _from_stored_path(stored, base))
            known = read_known_values(cls, data, required={"images"})
            return LoadedProject(known.model, known.lost, unreadable)
        if stripped.startswith("<?xml") or stripped.startswith("<project"):
            return LoadedProject(cls._load_xml(path, content))

        msg = f"Unknown project file format: {path}"
        raise ValueError(msg)

    @classmethod
    def _load_xml(cls, path: Path, content: str) -> Project:
        """Load a project from C++ ScanTailor XML format.

        Args:
            path (pathlib.Path):
                Path to the project file (for resolving relative paths).
            content (str): XML content.

        Returns:
            Project: The loaded project.
        """
        # Import here to avoid hard dependency on lxml at module load
        from scantailor.core.xml_compat import parse_xml_project

        return parse_xml_project(path, content)


@dataclass(frozen=True)
class LoadedProject:
    """A project from a file, and what this version left out of it."""

    project: Project
    """The project, with defaults for the values that were left out."""
    lost: tuple[LostPart, ...] = ()
    """What was left out, except in the settings of the known stages, which the project
    keeps as stored.
    """
    unreadable_stages: dict[str, Any] = field(default_factory=dict)
    """What was stored for each stage 1.0.0 does not have, when that is no list of
    :class:`StageParamsEntry`, which the project would keep.
    """

    @property
    def stage_list_is_broken(self) -> bool:
        """Whether :attr:`Project.stages` differs from the stored list."""
        return any(
            part.path[0] == "stages" and part.loss is not Loss.UNKNOWN_NAME
            for part in self.lost
        )


_STAGE_PARAMS_FIELDS = ("stage_params", "unlisted_params")
_ENTRIES = TypeAdapter(list[StageParamsEntry])


def _take_unreadable_stages(data: dict[str, Any]) -> dict[str, Any]:
    """Take the values :attr:`LoadedProject.unreadable_stages` describes out of data.

    Validation would refuse the whole project over a broken page in one of them.
    """
    taken: dict[str, Any] = {}
    for name in _STAGE_PARAMS_FIELDS:
        stages = data.get(name)
        if not isinstance(stages, dict):
            continue
        for key in [key for key in stages if key not in STAGE_PARAMS_KEYS.values()]:
            try:
                _ENTRIES.validate_python(stages[key], extra="forbid")
            except ValidationError:
                taken[key] = stages.pop(key)
    return taken


def _is_drive_less_rooted(path: Path) -> bool:
    """Whether ``path`` starts at a root but names no drive (``/x`` on Windows).

    Such a path is neither absolute nor relative on Windows, so it is kept as is.
    """
    return bool(path.root) and not path.drive and not path.is_absolute()


def _to_stored_path(path: Path, base: Path) -> str:
    """Express ``path`` relative to ``base`` with forward slashes when possible.

    Args:
        path (pathlib.Path): Path to store; relative paths are taken relative to the
            working directory.
        base (pathlib.Path): Absolute directory of the project file.

    Returns:
        str: The relative path, or the absolute path when none exists (e.g. on
            another drive).
    """
    if _is_drive_less_rooted(path):
        return path.as_posix()
    absolute = Path(os.path.abspath(path))
    try:
        return Path(os.path.relpath(absolute, base)).as_posix()
    except ValueError:
        return absolute.as_posix()


def _from_stored_path(stored: str, base: Path) -> str:
    """Resolve a stored path against the project file's directory.

    Args:
        stored (str): Absolute path, or one relative to ``base``.
        base (pathlib.Path): Absolute directory of the project file.

    Returns:
        str: The absolute, normalised path.
    """
    path = Path(stored)
    if path.is_absolute() or _is_drive_less_rooted(path):
        return str(path)
    return str(Path(os.path.normpath(base / path)))


def _dicts(value: object) -> list[dict[str, Any]]:
    """Return the mappings in a JSON list, or nothing for any other value."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _path_holders(data: dict[str, Any]) -> Iterator[tuple[dict[str, Any], str]]:
    """Yield every ``(mapping, key)`` of a dumped project that holds a path.

    Malformed parts are skipped so validation reports them instead.
    """
    yield data, "output_directory"
    image_ids = [info.get("id") for info in _dicts(data.get("images"))]
    pages = [data.get("selected_page")]
    for key in ("text_geometry", "output_records"):
        pages.extend(entry.get("page") for entry in _dicts(data.get(key)))
    for source in _dicts(data.get("pdf_sources")):
        yield source, "pdf_path"
        yield source, "pages_dir"
    for key in _STAGE_PARAMS_FIELDS:
        stage_params = data.get(key)
        if isinstance(stage_params, dict):
            for entries in stage_params.values():
                pages.extend(entry.get("page") for entry in _dicts(entries))
    image_ids.extend(page.get("image_id") for page in pages if isinstance(page, dict))
    for image_id in image_ids:
        if isinstance(image_id, dict):
            yield image_id, "file_path"
    yield from (
        (entry, "file_path") for entry in _dicts(data.get("output_file_labels"))
    )


def _map_paths(data: dict[str, Any], convert: Callable[[str], str]) -> None:
    """Convert, in place, every path string of a dumped project.

    Args:
        data (dict[str, Any]): Project data as produced by ``model_dump(mode="json")``.
        convert (Callable[[str], str]): Maps one stored path string to another.
    """
    if not isinstance(data, dict):
        return
    for holder, key in _path_holders(data):
        value = holder.get(key)
        if isinstance(value, str):
            holder[key] = convert(value)
