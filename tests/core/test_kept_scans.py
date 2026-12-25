"""Gray scans in temporary files, and the clean-up of those left behind."""

import os
import shutil
import subprocess
import sys
import tempfile
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

from scantailor.core import kept_scans
from scantailor.core.kept_scans import (
    delete_abandoned_scans,
    read_scan,
    scan_folder,
    scan_path,
    write_scan,
)
from scantailor.core.models import ImageId

GRAY = np.arange(60, dtype=np.uint8).reshape(6, 10)


@pytest.fixture(autouse=True)
def temporary_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty temporary folder with room for scans, whatever the computer has."""
    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    monkeypatch.setattr(kept_scans, "FREE_DISK_BYTES", 0)
    monkeypatch.setattr(kept_scans, "_is_held_in_memory", lambda _path: False)
    return folder


@pytest.fixture
def image(tmp_path: Path) -> ImageId:
    """A stand-in for an image file; its scan is only named after it."""
    path = tmp_path / "scan.tif"
    path.write_bytes(b"as scanned")
    return ImageId(file_path=path, page=1)


@pytest.mark.parametrize("change", ["none", "image edited", "cut short", "deleted"])
def test_a_scan_reads_back_only_while_its_file_and_its_image_are_as_they_were(
    tmp_path, image, change
):
    path = scan_path(tmp_path, image)
    write_scan(path, GRAY)
    if change == "image edited":
        image.file_path.write_bytes(b"as scanned again")
    elif change == "cut short":
        path.write_bytes(path.read_bytes()[:-1])
    elif change == "deleted":
        path.unlink()

    read = read_scan(scan_path(tmp_path, image), (10, 6))

    if change == "none":
        np.testing.assert_array_equal(read, GRAY)
    else:
        assert read is None


def test_each_page_of_a_file_has_a_scan_of_its_own(tmp_path, image):
    other = image.model_copy(update={"page": 2})

    assert scan_path(tmp_path, image) != scan_path(tmp_path, other)


def test_the_second_worker_leaves_the_scan_of_the_first_alone(tmp_path, image):
    path = scan_path(tmp_path, image)
    write_scan(path, GRAY)

    write_scan(path, np.zeros_like(GRAY))

    np.testing.assert_array_equal(read_scan(path, (10, 6)), GRAY)


@pytest.mark.parametrize("short_of", ["disk", "memory", "write"])
def test_a_scan_without_room_is_not_kept_and_leaves_no_file(
    tmp_path, temporary_folder, image, monkeypatch, short_of
):
    first = temporary_folder / "first.gray"
    write_scan(first, GRAY)
    scan = GRAY
    if short_of == "disk":
        usage = namedtuple("usage", "free")
        monkeypatch.setattr(kept_scans, "FREE_DISK_BYTES", 100)
        monkeypatch.setattr(shutil, "disk_usage", lambda _folder: usage(159))
    elif short_of == "memory":
        monkeypatch.setattr(kept_scans, "total_ram_bytes", lambda: 4 * 119)
    else:

        class Full(np.ndarray):
            def tofile(self, file):
                file.write(b"part")
                raise OSError("disk full")

        scan = GRAY.view(Full)

    write_scan(scan_path(temporary_folder, image), scan)

    assert list(temporary_folder.iterdir()) == [first]


def test_the_folder_goes_with_its_scans_when_the_batch_fails(temporary_folder):
    with pytest.raises(RuntimeError), scan_folder() as folder:
        assert folder is not None
        write_scan(folder / "a.gray", GRAY)
        raise RuntimeError

    assert list(temporary_folder.iterdir()) == []


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux says")
def test_a_folder_held_in_memory_is_not_used(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(tempfile, "tempdir", "/dev/shm")

    with scan_folder() as folder:
        assert folder is None


def test_a_batch_without_a_temporary_folder_runs_without_scans(monkeypatch):
    def none_is_writable():
        raise FileNotFoundError("no usable temporary directory")

    monkeypatch.setattr(tempfile, "gettempdir", none_is_writable)

    delete_abandoned_scans()
    with scan_folder() as folder:
        assert folder is None


def test_scans_of_a_killed_process_are_deleted_and_those_of_a_running_one_are_not(
    temporary_folder,
):
    # The process kills itself, since on Windows a virtual environment's Python
    # is a launcher, and killing that lets the real one end in good order.
    code = (
        "import os, signal, sys\n"
        "from scantailor.core import kept_scans\n"
        "kept_scans._is_held_in_memory = lambda _path: False\n"
        "with kept_scans.scan_folder() as folder:\n"
        "    (folder / 'a.gray').write_bytes(b'gray')\n"
        "    print(folder, flush=True)\n"
        "    sys.stdin.read()\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
    )
    names = ("TMPDIR", "TEMP", "TMP")
    with subprocess.Popen(
        [sys.executable, "-c", code],
        env=os.environ | dict.fromkeys(names, str(temporary_folder)),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as batch:
        assert batch.stdout is not None
        folder = Path(batch.stdout.readline().strip())
        delete_abandoned_scans()
        assert (folder / "a.gray").read_bytes() == b"gray"

    assert folder.exists()
    delete_abandoned_scans()
    assert list(temporary_folder.iterdir()) == []


def _link(link: Path, target: Path) -> None:
    """Make a link to a folder that needs no special rights.

    Args:
        link (pathlib.Path): Where to make it.
        target (pathlib.Path): The folder it leads to.
    """
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize("lock", [True, False])
def test_the_clean_up_does_not_follow_a_link(tmp_path, temporary_folder, lock):
    target = tmp_path / "target"
    target.mkdir()
    (target / "a.gray").touch()
    _link(temporary_folder / "scantailor-scans-link", target)
    if lock:
        (temporary_folder / "scantailor-scans-link.lock").touch()

    delete_abandoned_scans()

    assert (target / "a.gray").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="no permission bits")
def test_other_users_cannot_open_the_folder():
    with scan_folder() as folder:
        assert folder is not None
        assert folder.stat().st_mode & 0o077 == 0


@pytest.mark.skipif(sys.platform == "win32", reason="no user ids")
def test_the_clean_up_leaves_the_folders_of_other_users(temporary_folder, monkeypatch):
    folder = temporary_folder / "scantailor-scans-of-another"
    folder.mkdir()
    monkeypatch.setattr(os, "getuid", lambda: folder.stat().st_uid + 1)

    delete_abandoned_scans()

    assert folder.exists()


def test_the_clean_up_deletes_nothing_but_scans(temporary_folder):
    folder = temporary_folder / "scantailor-scans-of-mine"
    folder.mkdir()
    (folder / "a.gray").touch()
    (folder / "photo.jpg").touch()

    delete_abandoned_scans()

    assert list(folder.iterdir()) == [folder / "photo.jpg"]


@pytest.mark.skipif(sys.platform != "win32", reason="open files can be deleted")
def test_a_scan_that_is_still_open_is_deleted_at_a_later_start(temporary_folder):
    with scan_folder() as folder:
        assert folder is not None
        held = (folder / "a.gray").open("xb")
        (folder / "b.gray").touch()

    with held:
        assert list(folder.iterdir()) == [folder / "a.gray"]

    delete_abandoned_scans()
    assert list(temporary_folder.iterdir()) == []
