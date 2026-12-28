"""Finding a needed file among the files about to be written or deleted."""

import os
from pathlib import Path

import pytest

from scantailor.core import replaced_files
from scantailor.core.replaced_files import find_overwritten, in_the_place_of


@pytest.fixture
def scan(tmp_path: Path) -> Path:
    """An empty file in a folder of its own."""
    path = tmp_path / "scans" / "scan.tif"
    path.parent.mkdir()
    path.touch()
    return path


def test_only_a_target_in_the_place_of_a_needed_file_is_found(scan):
    same = scan.parent / ".." / "scans" / "scan.tif"
    others = [scan.with_name("new.tif"), scan.parent.parent / "scan.tif"]

    assert in_the_place_of([same, *others], [scan]) == {same}


def test_the_place_of_a_missing_file_is_kept(tmp_path):
    missing = tmp_path / "scan.tif"

    assert in_the_place_of([missing], [missing]) == {missing}


@pytest.mark.parametrize("spelling", ["scans/SCAN.TIF", "SCANS/scan.tif"])
def test_another_letter_case_counts_only_where_it_is_the_same_file(scan, spelling):
    upper = scan.parent.parent / spelling

    assert in_the_place_of([upper], [scan]) == ({upper} if upper.exists() else set())


def test_a_hard_link_is_overwritten_with_its_file(scan, tmp_path):
    link = tmp_path / "link.tif"
    os.link(scan, link)

    assert find_overwritten([link], [scan]) == link


def test_a_drive_that_gives_a_file_a_new_id_at_every_call_is_covered(scan, monkeypatch):
    ids = iter(range(100))
    monkeypatch.setattr(replaced_files, "_file_id", lambda _path: (0, next(ids)))

    assert find_overwritten([scan], [scan]) == scan
    if os.name == "nt":
        upper = scan.with_name("SCAN.TIF")
        assert find_overwritten([upper], [scan]) == upper


@pytest.mark.skipif(os.name == "nt", reason="a link to a file needs special rights")
def test_a_linked_file_is_found_where_ids_change(scan, tmp_path, monkeypatch):
    ids = iter(range(100))
    monkeypatch.setattr(replaced_files, "_file_id", lambda _path: (0, next(ids)))
    link = tmp_path / "link.tif"
    link.symlink_to(scan)

    assert find_overwritten([scan], [link]) == scan


def test_no_scan_is_looked_up_when_the_output_folder_is_another(scan, monkeypatch):
    looked_up = []
    monkeypatch.setattr(replaced_files, "_file_id", looked_up.append)
    scans = [scan.with_name(f"{number}.tif") for number in range(50)]
    out = scan.parent / "out"

    assert not in_the_place_of([out / path.name for path in scans], scans)
    assert not looked_up
