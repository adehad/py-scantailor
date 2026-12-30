"""List model that renders page thumbnails lazily on a worker pool."""

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import chain, islice
from typing import Any

from loguru import logger
from PySide6.QtCore import (
    QAbstractListModel,
    QCoreApplication,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import QImage

from scantailor.app.ui.thumbnails.cache import (
    PictureSize,
    ThumbnailCache,
    ThumbnailKey,
)
from scantailor.core.models import ImageId, PageId, SubPage, page_name
from scantailor.core.page_status import PageStatus
from scantailor.core.project import Project

ThumbnailRenderer = Callable[[PageId, str, PictureSize], QImage]
"""Renders a small preview of a page at a stage. Called on worker threads."""

FileDigestProvider = Callable[[PageId, str], str | None]
"""Digests everything a page's preview at a stage is rendered from, in a form
that stays valid across sessions, or returns None when the preview must not be
kept on disk. Called on worker threads."""

PageRole = Qt.ItemDataRole.UserRole
IsCurrentRole = Qt.ItemDataRole.UserRole + 1
StatusRole = Qt.ItemDataRole.UserRole + 2
DeviantRole = Qt.ItemDataRole.UserRole + 3

StatusProvider = Callable[[str], Callable[[PageId], PageStatus]]
"""Takes a stage and returns what tells the worth of a page's result there. That answers
for the project as it was when the stage was asked about."""

_PAGES_PER_TURN = 4
"""Pages whose status is checked before the window gets to act on input again."""


@dataclass(frozen=True)
class PageEntry:
    """What an order option may inspect about a page."""

    page: PageId
    """The page; when the list shows images, the image's first page, standing for the
    whole image.
    """
    width: int
    """Source width in pixels; half the image for one page of a two-page image, 0 when
    the image size is unknown.
    """
    height: int
    """Source height in pixels, 0 when unknown."""
    position: int
    """Index in the project's natural order."""
    status: PageStatus = PageStatus.UP_TO_DATE
    """What the page's result at the shown stage is worth; the list marks a page whose
    result is missing or out of date.
    """
    deviant: bool = False
    """The page's result stands out from the other pages'; the list marks it with an
    asterisk.
    """

    @property
    def incomplete(self) -> bool:
        """Whether the shown stage has no result for the page to compare."""
        return self.status is PageStatus.MISSING


DeviantPagesProvider = Callable[[Sequence[PageEntry], str], frozenset[PageId]]
"""Finds the pages whose result at a stage stands out among the listed pages."""


@dataclass(frozen=True)
class PageOrderOption:
    """A named way of ordering the thumbnails.

    Orders that need stage results (deviation, split type, completeness) are
    built by ``stage_orders`` for the shown stage.
    """

    name: str
    """Text shown in the sort combo box."""
    key: Callable[[PageEntry], Any]
    """Sort key. Ties keep natural order."""
    prepare: Callable[[Sequence[PageEntry]], None] | None = None
    """Called with every entry, in natural order, before the keys are read, for orders
    whose key depends on all pages such as a deviation from the mean.
    """


def _unknown_last(size: Callable[[PageEntry], int]) -> Callable[[PageEntry], Any]:
    """Sort by size, with unknown (zero) sizes after all known ones."""
    return lambda entry: (size(entry) == 0, size(entry))


def natural_order() -> PageOrderOption:
    """Return the project's own page order."""
    return PageOrderOption("Natural order", lambda entry: entry.position)


def order_by_width() -> PageOrderOption:
    """Return the order by increasing page width."""
    return PageOrderOption(
        "Order by increasing width", _unknown_last(lambda entry: entry.width)
    )


def order_by_height() -> PageOrderOption:
    """Return the order by increasing page height."""
    return PageOrderOption(
        "Order by increasing height", _unknown_last(lambda entry: entry.height)
    )


class _RenderSignals(QObject):
    """Carries worker results to the GUI thread through a queued connection."""

    finished = Signal(object, object, object)
    """A thumbnail was rendered, or failed to be.

    Carries the :class:`~scantailor.app.ui.thumbnails.cache.ThumbnailKey`, the
    ``QImage`` or None, and the :class:`~scantailor.app.ui.thumbnails.cache.PictureSize`
    asked for.
    """
    skipped = Signal(object)
    """A thumbnail was not rendered, as the list does not want it any more.

    Carries its :class:`~scantailor.app.ui.thumbnails.cache.ThumbnailKey`.
    """


class _RenderTask(QRunnable):
    def __init__(
        self,
        key: ThumbnailKey,
        renderer: ThumbnailRenderer,
        cache: ThumbnailCache,
        size: PictureSize,
        signals: _RenderSignals,
        is_wanted: Callable[[ThumbnailKey], bool],
        file_digest: FileDigestProvider | None,
    ) -> None:
        super().__init__()
        self._is_wanted = is_wanted
        self._key = key
        self._renderer = renderer
        self._file_digest = file_digest
        self._cache = cache
        self._size = size
        self._signals = signals

    def run(self) -> None:
        if not self._is_wanted(self._key):
            self._signals.skipped.emit(self._key)
            return
        with logger.contextualize(page=page_name(self._key.page)):
            try:
                image = self._picture()
            except Exception:
                logger.exception("Thumbnail render failed")
                image = None
        self._signals.finished.emit(self._key, image, self._size)

    def _picture(self) -> QImage | None:
        """Load the thumbnail or render it; None when the render gives nothing."""
        digest = self._digest()
        image = (
            None
            if digest is None
            else self._cache.load_from_disk(self._key, digest, self._size)
        )
        if image is None:
            rendered = self._renderer(self._key.page, self._key.stage, self._size)
            if rendered.isNull():
                return None
            image = rendered.scaled(
                QSize(*self._size.box),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            # A render that detected parameters, or raced an edit, drew from
            # other parameters than either digest names, so it is not kept.
            if digest is not None and self._digest() == digest:
                self._cache.store_to_disk(self._key, digest, image)
        return image

    def _digest(self) -> str | None:
        if self._file_digest is None or self._cache.disk_directory is None:
            return None
        return self._file_digest(self._key.page, self._key.stage)


class ThumbnailModel(QAbstractListModel):
    """One row per page, or per image; thumbnails are rendered off the GUI thread.

    At stages that work on whole images the model lists images: each row's page
    is the image's first page, and every method that takes a page finds the row
    of any page of that image.

    Checking what every page's result is worth takes seconds for a long book, so it is
    spread over turns of the event loop, the rows on screen first. A row keeps its mark
    until its turn, and rows move once, at the end.

    Args:
        renderer (ThumbnailRenderer): Renders a preview for (page, stage, size).
        cache (ThumbnailCache | None): Cache to use; a default in-memory one
            when None.
        params_hash (Callable[[PageId, str], Hashable] | None): Digest of the
            parameters that affect a page's preview at a stage. Evaluated on
            the GUI thread whenever a thumbnail is requested.
        file_digest (FileDigestProvider | None): Names what a preview kept on
            disk was rendered from; without it, previews are not kept on disk.
        find_status (StatusProvider | None): Tells what the pages' results at a
            stage are worth. Evaluated on the GUI thread.
        find_deviant (DeviantPagesProvider | None): Finds the pages that stand
            out at a stage. Evaluated on the GUI thread whenever the statuses
            of all pages are looked at again.
        picture_size (PictureSize | None): Size thumbnails are made at; defaults
            to 160x160, drawn pixel for pixel.
        thread_count (int): Worker threads.
        parent (QObject | None): Parent object.
    """

    def __init__(
        self,
        renderer: ThumbnailRenderer,
        cache: ThumbnailCache | None = None,
        params_hash: Callable[[PageId, str], Hashable] | None = None,
        picture_size: PictureSize | None = None,
        thread_count: int = 2,
        parent: QObject | None = None,
        find_status: StatusProvider | None = None,
        find_deviant: DeviantPagesProvider | None = None,
        file_digest: FileDigestProvider | None = None,
    ) -> None:
        """Initialise; arguments are described on the class."""
        super().__init__(parent)
        self._renderer = renderer
        self._cache = cache if cache is not None else ThumbnailCache()
        self._params_hash = params_hash
        self._file_digest = file_digest
        self._find_status = find_status
        self._find_deviant = find_deviant
        self._reversed = False
        self.picture_size = picture_size or PictureSize((160, 160), (160, 160))
        """Size thumbnails are made at, a
        :class:`~scantailor.app.ui.thumbnails.cache.PictureSize`.

        After a change a view must be repainted. It then asks again for failed
        thumbnails too, and shows a kept picture that no longer serves until the one
        that replaces it is ready.
        """
        self._project: Project | None = None
        self._lists_images = False
        self._entries: list[PageEntry] = []
        self._rows: dict[PageId, int] = {}
        self._image_pages: dict[ImageId, list[PageId]] = {}
        self._order = natural_order()
        self._stage = ""
        self._current: PageId | None = None
        self._status_of: Callable[[PageId], PageStatus] | None = None
        self._unchecked: dict[PageId, None] = {}
        self._next_turn = QTimer(self, singleShot=True, interval=0)
        self._next_turn.timeout.connect(self._check_some_pages)
        self.rows_in_view: Callable[[], range] = lambda: range(0)
        """Returns the rows on screen; the view that shows the model sets it."""
        self._in_flight: set[ThumbnailKey] = set()
        self._failed: dict[ThumbnailKey, PictureSize] = {}
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(thread_count)
        self._signals = _RenderSignals(self)
        self._signals.finished.connect(self._on_render_finished)
        self._signals.skipped.connect(self._on_render_skipped)

    @property
    def cache(self) -> ThumbnailCache:
        """The thumbnail cache."""
        return self._cache

    @property
    def stage(self) -> str:
        """The stage whose previews are shown."""
        return self._stage

    @property
    def current_page(self) -> PageId | None:
        """The page highlighted as current."""
        return self._current

    @property
    def lists_images(self) -> bool:
        """Whether each row stands for a whole image rather than one page."""
        return self._lists_images

    @property
    def is_checking(self) -> bool:
        """Whether some rows still wait for their status to be looked at again."""
        return bool(self._unchecked)

    def pages(self) -> list[PageId]:
        """Return the page of each row, in display order."""
        return [entry.page for entry in self._entries]

    def row_of(self, page: PageId) -> int:
        """Return the row showing a page, or -1."""
        return self._rows.get(self._row_page(page), -1)

    def pages_of_row(self, page: PageId) -> list[PageId]:
        """Return every page the row showing ``page`` stands for.

        Args:
            page (PageId): Any page of the project.

        Returns:
            list[PageId]: All pages of the image when the list shows images, in
                the project's order; otherwise just ``page``.
        """
        if not self._lists_images:
            return [page]
        return list(self._image_pages.get(page.image_id, [page]))

    def _row_page(self, page: PageId) -> PageId:
        """Return the page that identifies the row showing ``page``."""
        if not self._lists_images:
            return page
        return self._image_pages.get(page.image_id, [page])[0]

    def set_project(self, project: Project | None) -> None:
        """Replace the pages with those of a project.

        Args:
            project (Project | None): The project, or None to empty the list.
        """
        self.beginResetModel()
        self._project = project
        self._current = None
        self._failed.clear()
        self._fill_entries()
        self.endResetModel()
        self.refresh()

    def _fill_entries(self) -> None:
        """List the project's pages or images, with the marks they had."""
        project = self._project
        pages = project.get_pages() if project is not None else []
        self._image_pages = {}
        for page in pages:
            self._image_pages.setdefault(page.image_id, []).append(page)
        marked = {entry.page: entry for entry in self._entries}
        listed = (
            _entries_for(project, self._lists_images) if project is not None else []
        )
        self._entries = [
            replace(entry, status=old.status, deviant=old.deviant)
            if (old := marked.get(entry.page))
            else entry
            for entry in listed
        ]
        self._sort_entries()

    def set_order(self, order: PageOrderOption, reverse: bool | None = None) -> None:
        """Reorder the rows.

        Args:
            order (PageOrderOption): The order to apply.
            reverse (bool | None): Put the rows in the opposite order; keeps the
                current direction when None.
        """
        self.beginResetModel()
        self._order = order
        if reverse is not None:
            self._reversed = reverse
        self._sort_entries()
        self.endResetModel()

    @property
    def reversed_order(self) -> bool:
        """Whether the rows are in the opposite of the chosen order."""
        return self._reversed

    def set_status_provider(self, provider: StatusProvider | None) -> None:
        """Choose how the pages to process at the shown stage are found.

        Args:
            provider (StatusProvider | None): The check, or None to treat every
                page as up to date.
        """
        self._find_status = provider
        self.refresh()

    def set_deviation_provider(self, provider: DeviantPagesProvider | None) -> None:
        """Choose how the pages that stand out at the shown stage are found.

        Args:
            provider (DeviantPagesProvider | None): The finder, or None to mark
                no page.
        """
        self._find_deviant = provider
        self.refresh()

    def refresh(self, page: PageId | None = None, in_place: bool = False) -> None:
        """Look again at which pages to mark, rendering nothing.

        The answer for one page comes at once, for all pages over the next turns of
        the event loop. Rows move without a reset, so selection and current page stay.

        Args:
            page (PageId | None): The only page whose status to look at again, or
                None for all. Deviation is looked at for every page, as one page's
                result moves the mean of all.
            in_place (bool): Look only at the status of ``page`` and move no row, for
                results that a render stores while the user looks at the list.
        """
        self._status_of = self._find_status(self._stage) if self._find_status else None
        if page is None:
            self._unchecked = dict.fromkeys(entry.page for entry in self._entries)
        elif self.row_of(page) >= 0:
            self._check([self._row_page(page)])
        if in_place:
            return
        self._update_deviant_pages()
        if self._status_of is None:
            self._check(list(self._unchecked))
        if self._unchecked:
            self._next_turn.start()
        else:
            self._next_turn.stop()
            self._resort()

    def _check_some_pages(self) -> None:
        """Check the next pages and go on in another turn, or finish."""
        shown = (self._entries[row].page for row in self.rows_in_view())
        waiting = (page for page in shown if page in self._unchecked)
        first = dict.fromkeys(chain(waiting, islice(self._unchecked, _PAGES_PER_TURN)))
        self._check(list(islice(first, _PAGES_PER_TURN)))
        if self._unchecked:
            self._next_turn.start()
            return
        # Which pages are compared depends on their status.
        self._update_deviant_pages()
        self._resort()

    def _check(self, pages: Iterable[PageId]) -> None:
        """Look at the status of listed pages now."""
        for page in pages:
            self._unchecked.pop(page, None)
            row = self._rows[page]
            entry = self._entries[row]
            status = self._status_of(page) if self._status_of else PageStatus.UP_TO_DATE
            if status != entry.status:
                self._entries[row] = replace(entry, status=status)
                self._emit_changed(
                    page,
                    [
                        StatusRole,
                        Qt.ItemDataRole.ToolTipRole,
                        Qt.ItemDataRole.AccessibleTextRole,
                        Qt.ItemDataRole.AccessibleDescriptionRole,
                    ],
                )

    def set_stage(self, stage: str, lists_images: bool = False) -> None:
        """Switch the stage whose previews are shown.

        Switching between listing pages and listing images resets the model, so
        views lose their selection and current index.

        Args:
            stage (str): Stage key passed to the renderer.
            lists_images (bool): Show one row per image instead of one per page.
        """
        if stage == self._stage and lists_images == self._lists_images:
            return
        self._stage = stage
        if lists_images != self._lists_images:
            self.beginResetModel()
            self._lists_images = lists_images
            self._fill_entries()
            self.endResetModel()
        self.invalidate()

    def set_current_page(self, page: PageId | None) -> None:
        """Highlight a page as current.

        Args:
            page (PageId | None): The page, or None for no highlight.
        """
        previous, self._current = self._current, page
        for changed in (previous, page):
            self._emit_changed(changed, [IsCurrentRole])

    def invalidate(self, page: PageId | None = None) -> None:
        """Ask views to re-request thumbnails, for one page or all.

        Call after stage parameters change. The new parameter digest yields a new
        cache key, so the preview is re-rendered.

        Args:
            page (PageId | None): The page to refresh, or None for all.
        """
        self._failed.clear()
        self.refresh(page)
        if page is not None:
            self._emit_changed(page, [Qt.ItemDataRole.DecorationRole])
        elif self._entries:
            self.dataChanged.emit(
                self.index(0),
                self.index(len(self._entries) - 1),
                [Qt.ItemDataRole.DecorationRole],
            )

    def wait_for_idle(self, timeout_ms: int = -1) -> bool:
        """Block until queued renders finish.

        Results reach the model through the event loop afterwards.

        Args:
            timeout_ms (int): Maximum wait, or -1 for no limit.

        Returns:
            bool: True if the pool went idle.
        """
        return self._pool.waitForDone(timeout_ms)

    def stop_renders(self) -> None:
        """Drop the renders that have not begun, and wait for those that have.

        Views have to ask for the thumbnails again, see :meth:`invalidate`.
        """
        self._pool.clear()
        self._pool.waitForDone()
        self._in_flight.clear()

    def rowCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        """Return the number of pages."""
        if parent is not None and parent.isValid():
            return 0
        return len(self._entries)

    def data(  # noqa: D102
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if not index.isValid() or not 0 <= index.row() < len(self._entries):
            return None
        entry = self._entries[index.row()]
        page = entry.page
        if role == Qt.ItemDataRole.DisplayRole:
            return self._caption(page)
        if role == PageRole:
            return page
        if role == IsCurrentRole:
            return self._current is not None and page == self._row_page(self._current)
        if role == StatusRole:
            return entry.status
        if role == DeviantRole:
            return entry.deviant
        if role in (
            Qt.ItemDataRole.ToolTipRole,
            Qt.ItemDataRole.AccessibleDescriptionRole,
        ):
            return status_advice(entry.status)
        if role == Qt.ItemDataRole.AccessibleTextRole:
            told = (self._caption(page), status_name(entry.status))
            return ", ".join(text for text in told if text)
        if role == Qt.ItemDataRole.DecorationRole:
            return self._thumbnail(page)
        return None

    def _caption(self, page: PageId) -> str:
        return image_label(page) if self._lists_images else page_label(page)

    def _thumbnail(self, page: PageId) -> QImage | None:
        key = self._key_for(page)
        kept = self._cache.get(key)
        up_to_date = kept is not None and self.picture_size.is_served_by(kept)
        failed = self._failed.get(key) == self.picture_size
        if not up_to_date and key not in self._in_flight and not failed:
            self._in_flight.add(key)
            self._pool.start(
                _RenderTask(
                    key,
                    self._renderer,
                    self._cache,
                    self.picture_size,
                    self._signals,
                    self._is_wanted,
                    self._file_digest,
                )
            )
        return kept

    def _key_for(self, page: PageId) -> ThumbnailKey:
        digest = self._params_hash(page, self._stage) if self._params_hash else 0
        return ThumbnailKey(page, self._stage, digest)

    def _is_wanted(self, key: ThumbnailKey) -> bool:
        """Tell a queued task whether its stage is still the one being shown."""
        return key.stage == self._stage

    def _is_in_view(self, key: ThumbnailKey) -> bool:
        """Tell whether a thumbnail is the one a cell on screen shows."""
        row = self._rows.get(key.page)
        return (
            row is not None
            and row in self.rows_in_view()
            and key == self._key_for(key.page)
        )

    def _on_render_skipped(self, key: ThumbnailKey) -> None:
        self._in_flight.discard(key)

    def _on_render_finished(
        self, key: ThumbnailKey, image: QImage | None, size: PictureSize
    ) -> None:
        self._in_flight.discard(key)
        if image is None:
            self._failed[key] = size
        else:
            self._cache.put(key, image, self._is_in_view)
        self._emit_changed(key.page, [Qt.ItemDataRole.DecorationRole])
        # The render has stored what it found on the page.
        self.refresh(key.page, in_place=True)

    def _emit_changed(self, page: PageId | None, roles: list[int]) -> None:
        row = self.row_of(page) if page is not None else -1
        if row >= 0:
            self.dataChanged.emit(self.index(row), self.index(row), roles)

    def _update_deviant_pages(self) -> None:
        provider = self._find_deviant
        deviant = provider(self._entries, self._stage) if provider else frozenset()
        for row, entry in enumerate(self._entries):
            flagged = entry.page in deviant
            if flagged != entry.deviant:
                self._entries[row] = replace(entry, deviant=flagged)
                self._emit_changed(entry.page, [DeviantRole])

    def _ordered(self) -> list[PageEntry]:
        """Return the entries in the chosen order; ties keep natural order."""
        ordered = sorted(self._entries, key=lambda entry: entry.position)
        if self._order.prepare is not None:
            self._order.prepare(ordered)
        ordered.sort(key=self._order.key, reverse=self._reversed)
        return ordered

    def _sort_entries(self) -> None:
        self._entries = self._ordered()
        self._rows = {entry.page: row for row, entry in enumerate(self._entries)}

    def _resort(self) -> None:
        """Move rows to where the chosen order puts them, keeping selections."""
        ordered = self._ordered()
        if [entry.page for entry in ordered] == [e.page for e in self._entries]:
            self._entries = ordered
            return
        self.layoutAboutToBeChanged.emit()
        old_pages = [
            (index, self._entries[index.row()].page)
            for index in self.persistentIndexList()
        ]
        self._entries = ordered
        self._rows = {entry.page: row for row, entry in enumerate(self._entries)}
        self.changePersistentIndexList(
            [index for index, _page in old_pages],
            [self.index(self._rows[page]) for _index, page in old_pages],
        )
        self.layoutChanged.emit()


def status_name(status: PageStatus) -> str | None:
    """Return in a few words what the mark of a page says.

    Args:
        status (PageStatus): The page's status at the shown stage.

    Returns:
        str | None: The text, or None for a page without a mark.
    """
    match status:
        case PageStatus.MISSING:
            return QCoreApplication.translate("MainWindow", "not processed yet")
        case PageStatus.OUT_OF_DATE:
            return QCoreApplication.translate("MainWindow", "out of date")
    return None


def status_advice(status: PageStatus) -> str | None:
    """Return what the mark of a page says and what to do about it.

    Args:
        status (PageStatus): The page's status at the shown stage.

    Returns:
        str | None: The text, or None for a page without a mark.
    """
    match status:
        case PageStatus.MISSING:
            return QCoreApplication.translate(
                "MainWindow",
                "Not processed yet. Launch batch processing at this stage to process "
                "the page.",
            )
        case PageStatus.OUT_OF_DATE:
            return QCoreApplication.translate(
                "MainWindow",
                "Out of date. Something this result depends on has changed. Launch "
                "batch processing at this stage to process the page again.",
            )
    return None


def image_label(page: PageId) -> str:
    """Return the caption shown under the thumbnail of the image a page is on."""
    name = page.image_id.file_path.name
    if page.image_id.page > 0:
        name = f"{name} [{page.image_id.page}]"
    return name


def page_label(page: PageId) -> str:
    """Return the caption shown under a thumbnail."""
    name = image_label(page)
    if page.sub_page == SubPage.LEFT_PAGE:
        return f"{name} (L)"
    if page.sub_page == SubPage.RIGHT_PAGE:
        return f"{name} (R)"
    return name


def _entries_for(project: Project, lists_images: bool) -> list[PageEntry]:
    sizes: dict[PageId, tuple[int, int]] = {}
    for info in project.images:
        width, height = info.metadata.width, info.metadata.height
        if not lists_images and len(project.pages_of_image(info)) == 2:
            width //= 2
        for sub_page in SubPage:
            sizes[PageId(image_id=info.id, sub_page=sub_page)] = (width, height)
    pages = project.get_image_pages() if lists_images else project.get_pages()
    return [
        PageEntry(page, *sizes.get(page, (0, 0)), position)
        for position, page in enumerate(pages)
    ]
