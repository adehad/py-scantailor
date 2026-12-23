"""Thumbnail cache: thread-safe in-memory LRU with an optional on-disk layer."""

import hashlib
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from pathlib import Path

from loguru import logger
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage

from scantailor.core.models import PageId

# PNG text chunk holding the digest a persisted thumbnail was rendered from.
_DIGEST_TEXT_KEY = "scantailor-digest"
# Image text holding the longer side, in logical pixels, of the page its overlay
# lines were drawn for. Only a picture with an overlay has it.
_OVERLAY_SIDE_KEY = "scantailor-overlay-side"
# Overlay lines may look this many times wider or thinner than intended.
_LINE_TOLERANCE = 1.5

_MEMORY_BUDGET = 64 << 20


def device_size(size: QSize, ratio: float) -> QSize:
    """Return a logical size in whole device pixels, rounded up.

    Args:
        size (QSize): Size in logical pixels.
        ratio (float): Device pixels per logical pixel.

    Returns:
        QSize: Size in device pixels.
    """
    return QSize(math.ceil(size.width() * ratio), math.ceil(size.height() * ratio))


@dataclass(frozen=True)
class PictureSize:
    """How large a thumbnail is made and how large it is drawn.

    Args:
        box (tuple[int, int]): Width and height, in image pixels, that the
            picture is made to fit.
        drawn (tuple[int, int]): Width and height of the cell it is drawn in,
            in logical pixels. The overlay's line widths depend on it.
    """

    box: tuple[int, int]
    drawn: tuple[int, int]

    @classmethod
    def on_screen(cls, cell: QSize, ratio: float, minimum: QSize) -> PictureSize:
        """Return the size that is sharp in a cell on a screen.

        Args:
            cell (QSize): The cell, in logical pixels.
            ratio (float): Device pixels per logical pixel of the screen.
            minimum (QSize): Smallest box, in image pixels.

        Returns:
            PictureSize: The size to make thumbnails at.
        """
        box = device_size(cell, ratio).expandedTo(minimum)
        return cls((box.width(), box.height()), (cell.width(), cell.height()))

    def is_served_by(self, picture: QImage) -> bool:
        """Tell whether a picture is as good as one made at this size.

        Args:
            picture (QImage): A thumbnail that filled the box it was made for.

        Returns:
            bool: True when it has the pixels the page needs, to a pixel, and
                its overlay lines are not much wider or thinner than intended.
        """
        overlay_side = picture.text(_OVERLAY_SIDE_KEY)
        if overlay_side:
            fitted = picture.size().scaled(
                QSize(*self.drawn), Qt.AspectRatioMode.KeepAspectRatio
            )
            try:
                stretch = max(fitted.toTuple()) / float(overlay_side)
            except ValueError, ZeroDivisionError:  # a damaged file
                return False
            if not 1 / _LINE_TOLERANCE <= stretch <= _LINE_TOLERANCE:
                return False
        width, height = self.box
        return picture.width() + 1 >= width or picture.height() + 1 >= height


def record_overlay_side(picture: QImage, side: float) -> None:
    """Note in a picture the page size its overlay lines were drawn for.

    Args:
        picture (QImage): The picture; its text is changed.
        side (float): Longer side of the page on screen, in logical pixels.
    """
    picture.setText(_OVERLAY_SIDE_KEY, str(side))


@dataclass(frozen=True)
class ThumbnailKey:
    """Identity of one rendered thumbnail.

    Args:
        page (PageId): The page shown.
        stage (str): Filter stage the preview belongs to.
        params_hash (Hashable): Digest of the stage parameters that affect the
            preview; a change produces a new key and therefore a re-render.
    """

    page: PageId
    stage: str
    params_hash: Hashable = 0

    def file_stem(self) -> str:
        """Return a filesystem-safe name for this page and stage.

        ``params_hash`` is left out: it only lives as long as the session, and
        one file per page and stage means a new render replaces the
        thumbnail it supersedes. The name starts with ``page_file_prefix``, so
        every file of a page can be found without knowing its stages.
        """
        return page_file_prefix(self.page) + _sha1(self.stage)[:16]


def page_file_prefix(page: PageId) -> str:
    """Return how the name of every thumbnail file of a page starts.

    Args:
        page (PageId): The page.

    Returns:
        str: A filesystem-safe prefix, unique to the page.
    """
    image_id = page.image_id
    return f"{_sha1(f'{image_id.file_path}|{image_id.page}|{int(page.sub_page)}')}_"


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class ThumbnailCache:
    """Least-recently-used cache of thumbnail images.

    It holds one picture per key, at the size it was last made.

    Args:
        capacity (int): Maximum number of images kept in memory.
        disk_directory (Path | None): Directory for persisted PNG thumbnails, or
            None to keep thumbnails in memory only. Created on first write.
            Each file holds the digest it was rendered with and is overwritten
            by the next render of the same page and stage.
        memory_budget (int): Maximum bytes of images kept in memory.
    """

    def __init__(
        self,
        capacity: int = 256,
        disk_directory: Path | None = None,
        memory_budget: int = _MEMORY_BUDGET,
    ) -> None:
        """Initialise; arguments are described on the class."""
        if capacity < 1:
            msg = "capacity must be at least 1"
            raise ValueError(msg)
        self._capacity = capacity
        self._disk_directory = disk_directory
        self._items: OrderedDict[ThumbnailKey, QImage] = OrderedDict()
        self._memory_budget = memory_budget
        self._used = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        """Return the number of images held in memory."""
        with self._lock:
            return len(self._items)

    def __contains__(self, key: object) -> bool:
        """Return True if the key is in memory, without refreshing its recency."""
        with self._lock:
            return key in self._items

    def get(self, key: ThumbnailKey) -> QImage | None:
        """Return the in-memory image and mark it most recently used.

        Args:
            key (ThumbnailKey): The thumbnail identity.

        Returns:
            QImage | None: The cached image, or None on a miss.
        """
        with self._lock:
            image = self._items.get(key)
            if image is not None:
                self._items.move_to_end(key)
            return image

    def put(
        self,
        key: ThumbnailKey,
        image: QImage,
        in_view: Callable[[ThumbnailKey], bool] = lambda _key: False,
    ) -> None:
        """Store an image in memory, evicting the least recently used on overflow.

        Args:
            key (ThumbnailKey): The thumbnail identity.
            image (QImage): The thumbnail; shared, not copied.
            in_view (Callable[[ThumbnailKey], bool]): Tells which images are on
                screen. They and the new image stay whatever they take, as an
                evicted one would be rendered again at the next repaint. Must
                not use the cache.
        """
        with self._lock:
            replaced = self._items.pop(key, None)
            if replaced is not None:
                self._used -= replaced.sizeInBytes()
            for old in list(self._items):
                if (
                    len(self._items) < self._capacity
                    and self._used + image.sizeInBytes() <= self._memory_budget
                ):
                    break
                if not in_view(old):
                    self._used -= self._items.pop(old).sizeInBytes()
            self._items[key] = image
            self._used += image.sizeInBytes()

    def clear(self) -> None:
        """Drop all in-memory images. Disk files are kept."""
        with self._lock:
            self._items.clear()
            self._used = 0

    @property
    def disk_directory(self) -> Path | None:
        """Directory of the persisted thumbnails, or None when kept in memory only."""
        with self._lock:
            return self._disk_directory

    def set_disk_directory(self, directory: Path | None) -> None:
        """Persist thumbnails to another directory from now on.

        Args:
            directory (Path | None): The new directory, or None to stop
                persisting. Files in the old one are left where they are.
        """
        with self._lock:
            self._disk_directory = directory

    def load_from_disk(
        self, key: ThumbnailKey, digest: str, wanted: PictureSize
    ) -> QImage | None:
        """Read a persisted thumbnail rendered with ``digest``.

        Safe to call from worker threads.

        Args:
            key (ThumbnailKey): The thumbnail identity.
            digest (str): What the thumbnail must have been rendered from; a
                file stored with another digest is stale and counts as a miss.
            wanted (PictureSize): Size the thumbnail must serve.

        Returns:
            QImage | None: The image, or None if disk caching is off, or the
                file is missing, unreadable, stale or does not serve ``wanted``.
        """
        path = self._disk_path(key)
        if path is None or not path.is_file():
            return None
        image = QImage(str(path))
        if image.isNull() or image.text(_DIGEST_TEXT_KEY) != digest:
            return None
        return image if wanted.is_served_by(image) else None

    def store_to_disk(self, key: ThumbnailKey, digest: str, image: QImage) -> None:
        """Persist a thumbnail, replacing the file of the same page and stage.

        Safe to call from worker threads.

        Args:
            key (ThumbnailKey): The thumbnail identity.
            digest (str): What the thumbnail was rendered from, written into
                the PNG for ``load_from_disk`` to compare.
            image (QImage): The image to write; not modified.
        """
        path = self._disk_path(key)
        if path is None:
            return
        image = QImage(image)
        image.setText(_DIGEST_TEXT_KEY, digest)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.warning("Cannot create thumbnail cache directory {}", path.parent)
            return
        # Write-then-rename so a reader never sees a partial file.
        temporary = path.with_name(f"{path.stem}.{threading.get_ident()}.tmp.png")
        if not image.save(str(temporary)):
            logger.warning("Cannot write thumbnail {}", temporary)
            return
        # Windows refuses the rename while another process, such as a virus
        # scanner or a second window, has the old file open.
        try:
            temporary.replace(path)
        except OSError as error:
            logger.warning("Cannot replace thumbnail {}: {}", path, error)
            temporary.unlink(missing_ok=True)

    def remove_from_disk(self, pages: Iterable[PageId]) -> None:
        """Delete every persisted thumbnail of some pages, at all stages.

        Args:
            pages (Iterable[PageId]): Pages that left the project.
        """
        directory = self.disk_directory
        if directory is None or not directory.is_dir():
            return
        for page in pages:
            for path in directory.glob(f"{page_file_prefix(page)}*.png"):
                try:
                    path.unlink()
                except OSError as error:
                    logger.warning("Cannot delete thumbnail {}: {}", path, error)

    def _disk_path(self, key: ThumbnailKey) -> Path | None:
        directory = self.disk_directory
        if directory is None:
            return None
        return directory / f"{key.file_stem()}.png"
