"""Gray scans a batch keeps in temporary files between its passes.

The first pass writes the gray of each scan it decodes in full, and the second
reads it back in place of another decode. A scan that was not kept is decoded
again.

A batch owns one folder, and holds a lock file beside it from before the folder
exists until after it is gone. A folder whose lock file is missing or not held
was left by a killed process.
"""

import hashlib
import os
import shutil
import stat
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import IO, Final

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from scantailor.core.models import ImageId
from scantailor.core.project import FileStamp
from scantailor.core.system_memory import total_ram_bytes

if sys.platform != "win32":
    import fcntl

FREE_DISK_BYTES: Final = 10 << 30
"""Least the kept scans leave free on the disk of the temporary folder."""

RAM_SHARE: Final = 0.25
"""Most the kept scans take together, as a share of physical memory.

The system can then hold them in its file cache, and a slow disk does not hold up the
second pass.
"""

_PREFIX: Final = "scantailor-scans-"
_SUFFIX: Final = ".gray"


def scan_path(folder: Path, image_id: ImageId) -> Path:
    """Name an image's scan after its file as it is now, so an edited one has none.

    Args:
        folder (pathlib.Path): The folder :func:`scan_folder` gave.
        image_id (ImageId): File and page.

    Returns:
        pathlib.Path: Where the scan is, or would be.
    """
    key = f"{image_id!r} {FileStamp.of(image_id.file_path)!r}"
    return folder / (hashlib.sha256(key.encode()).hexdigest() + _SUFFIX)


def write_scan(path: Path, gray: NDArray[np.uint8]) -> None:
    """Keep a scan, if there is room for it and no other worker has kept it.

    A scan is only safe to read once every worker is done writing.

    Args:
        path (pathlib.Path): From :func:`scan_path`, before the image was decoded.
        gray (numpy.ndarray of numpy.uint8): ``(H, W)`` gray at full size.
    """
    try:
        held = sum(entry.stat().st_size for entry in os.scandir(path.parent))
        ram = total_ram_bytes()
        if shutil.disk_usage(path.parent).free - gray.nbytes < FREE_DISK_BYTES:
            logger.debug("decoded scan not kept, the disk is too full")
        elif ram is not None and held + gray.nbytes > RAM_SHARE * ram:
            logger.debug("decoded scan not kept, those held fill their share of memory")
        else:
            with path.open("xb") as file:
                gray.tofile(file)
    except FileExistsError:
        pass
    except OSError as error:
        logger.debug("decoded scan not kept: {}", error)
        with suppress(OSError):
            path.unlink()


def read_scan(path: Path, size: tuple[int, int]) -> NDArray[np.uint8] | None:
    """Read a scan back.

    Args:
        path (pathlib.Path): From :func:`scan_path`.
        size (tuple[int, int]): Width and height of the image.

    Returns:
        numpy.ndarray of numpy.uint8 | None: ``(H, W)`` gray, or None when the
            scan was not kept whole.
    """
    width, height = size
    try:
        pixels = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return pixels.reshape(height, width) if pixels.size == width * height else None


@contextmanager
def scan_folder() -> Iterator[Path | None]:
    """Give a batch a folder for its scans, closed to other users.

    The folder is deleted with its scans on leaving. What a worker still has
    open then is left to :func:`delete_abandoned_scans`.

    Yields:
        pathlib.Path | None: The folder in the temporary folder, or None when
            it cannot be made or would be held in memory.
    """
    lock = folder = None
    try:
        lock = tempfile.NamedTemporaryFile(prefix=_PREFIX, suffix=".lock")
        _hold(lock)
        if _is_held_in_memory(Path(lock.name)):
            logger.info("keeping no decoded scans, {} is in memory", lock.name)
        else:
            folder = Path(lock.name).with_suffix("")
            folder.mkdir(0o700)
    except OSError as error:
        logger.info("keeping no decoded scans: {}", error)
        folder = None
    try:
        yield folder
    finally:
        if folder is not None:
            _delete_scans(folder)
        if lock is not None:
            with suppress(OSError):
                lock.close()


def delete_abandoned_scans() -> None:
    """Delete the scans of batches whose process ended without doing so."""
    try:
        temporary = Path(tempfile.gettempdir())
    except OSError as error:
        logger.debug("looking for no abandoned scans: {}", error)
        return
    for folder in temporary.glob(f"{_PREFIX}*"):
        if not _is_own_folder(folder):
            continue
        lock_path = folder.with_name(f"{folder.name}.lock")
        try:
            with lock_path.open("r+b") as lock:
                _hold(lock)
                _delete_scans(folder)
            lock_path.unlink()
        except FileNotFoundError:
            _delete_scans(folder)
        except OSError:
            continue


def _is_own_folder(path: Path) -> bool:
    """Whether this is a folder of this user, and no link to one.

    In a temporary folder that users share, the others can neither rename nor
    replace it, so it is safe to delete from by its path.
    """
    try:
        status = path.lstat()
    except OSError:
        return False
    if not stat.S_ISDIR(status.st_mode) or path.is_junction():
        return False
    if sys.platform != "win32":
        return status.st_uid == os.getuid()
    return True


def _hold(lock: IO[bytes]) -> None:
    """Lock an open file until it is closed; an OSError when it is locked already.

    Windows needs no lock: there nobody else can open a ``NamedTemporaryFile``,
    and it goes with the process that made it.
    """
    if sys.platform != "win32":
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _delete_scans(folder: Path) -> None:
    """Delete a folder's scans, and the folder once nothing else is in it."""
    for scan in folder.glob(f"*{_SUFFIX}"):
        with suppress(OSError):
            scan.unlink()
    with suppress(OSError):
        folder.rmdir()


def _is_held_in_memory(path: Path) -> bool:
    """Whether a file is on a Linux file system that keeps files in memory."""
    if sys.platform == "linux":
        device = path.stat().st_dev
        number = f"{os.major(device)}:{os.minor(device)}"
        return any(
            line.split()[2] == number and (" - tmpfs " in line or " - ramfs " in line)
            for line in Path("/proc/self/mountinfo").read_text().splitlines()
        )
    return False
