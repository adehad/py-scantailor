"""Finds files about to be written or deleted that are still needed."""

import functools
import os
from collections.abc import Iterable
from pathlib import Path


def in_the_place_of(targets: Iterable[Path], needed: Iterable[Path]) -> set[Path]:
    """Find the targets that name the same folder entry as a needed file.

    Enough where a target is renamed over or deleted, because that leaves the
    other links to a file alone. It resolves each folder once. File ids are read
    only for names that differ in letter case alone, on a system where that can be
    another file.

    Args:
        targets (Iterable[pathlib.Path]): The files about to go.
        needed (Iterable[pathlib.Path]): The files that must stay. One that is
            missing still keeps its place.

    Returns:
        set[pathlib.Path]: Such targets.
    """
    folder = functools.cache(Path.resolve)

    def entry(path: Path) -> Path:
        return folder(path.parent) / path.name

    kept: dict[str, set[Path]] = {}
    for path in map(entry, needed):
        kept.setdefault(str(path).casefold(), set()).add(path)
    return {
        target
        for target in targets
        for path in kept.get(str(entry(target)).casefold(), ())
        if os.path.normcase(entry(target)) == os.path.normcase(path)
        or _is_one_file(target, path)
    }


def find_overwritten(targets: Iterable[Path], needed: Iterable[Path]) -> Path | None:
    """Find a target that is a needed file, also through a link to that file.

    For writers that open the target in place, which reaches every link.

    Args:
        targets (Iterable[pathlib.Path]): The files about to be written.
        needed (Iterable[pathlib.Path]): The files that must stay.

    Returns:
        pathlib.Path | None: The first such target, or None.
    """
    needed = set(needed)
    # Some network drives give a file another id at every call, so ids alone
    # would miss a file there.
    paths = {_real_path(path) for path in needed}
    ids = {_file_id(path) for path in needed} - {None}
    return next(
        (t for t in targets if _real_path(t) in paths or _file_id(t) in ids), None
    )


def _real_path(path: Path) -> str:
    return os.path.normcase(path.resolve())


def _is_one_file(first: Path, second: Path) -> bool:
    file_id = _file_id(first)
    return file_id is not None and file_id == _file_id(second)


def _file_id(path: Path) -> tuple[int, int] | None:
    try:
        status = path.stat()
    except OSError:
        return None
    return status.st_dev, status.st_ino
