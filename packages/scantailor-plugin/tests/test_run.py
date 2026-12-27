import shutil
import struct
from pathlib import Path

import pytest

import scantailor_plugin
from scantailor_plugin import Page, PluginError
from scantailor_plugin.image_file import read_page

SAMPLE = Path(scantailor_plugin.__file__).parent / "samples" / "words.tif"


@pytest.fixture
def folder(tmp_path, copy_plugin):
    """Return the folder of a plugin that finds one word on images called words."""
    return copy_plugin("reader", tmp_path / "plugin")


def test_run_prints_the_words_and_writes_debug_images_and_book_files(
    run_command, folder, tmp_path
):
    pages = [shutil.copy(SAMPLE, tmp_path / name) for name in ("no.tif", "words.tif")]
    book, debug = tmp_path / "book", tmp_path / "debug"

    for _ in range(2):
        done = run_command("run", folder, *pages, "--book", book, "--debug", debug)

    assert done.returncode == 0, done.stderr
    assert "no.tif: 0 words" in done.stdout
    assert "words.tif: 1 words in 1 lines\n  The (0.46)\n" in done.stdout
    written = (book / "book.txt").read_text(encoding="utf-8").splitlines()
    assert [Path(line).as_posix() for line in written] == [
        "1 ../no.tif",
        "2 ../words.tif",
    ]
    assert done.stdout.count("debug image 'threshold'") == 2
    assert sorted(
        file.relative_to(debug).as_posix() for file in debug.rglob("*.png")
    ) == [
        "1-no/000.png",
        "2-words/000.png",
    ]


def test_a_failed_page_shows_its_traceback_and_the_next_page_runs(
    run_command, folder, tmp_path
):
    far = shutil.copy(SAMPLE, tmp_path / "words-1.tif")
    fine = shutil.copy(SAMPLE, tmp_path / "blank.tif")

    done = run_command("run", folder, far, fine, "--set", "shift=5000")

    assert done.returncode == 1
    assert "Traceback" in done.stderr
    assert "is outside the page" in done.stderr
    assert "blank.tif: 0 words" in done.stdout


def test_a_debugger_can_stop_in_the_plugin_and_go_on(run_command, folder):
    done = run_command(
        *("run", folder, SAMPLE, "--set", "stop_here=true"),
        text="p settings.shift\nc\n",
    )

    assert "(Pdb) 0" in done.stdout
    assert "The (0.46)" in done.stdout


def png(*chunks):
    """Return the start of a PNG file with these chunks before its pixels."""
    parts = [
        struct.pack(">I4s", len(data), kind) + data + b"crc." for kind, data in chunks
    ]
    return b"\x89PNG\r\n\x1a\n" + b"".join(parts) + struct.pack(">I4s", 0, b"IDAT")


def test_the_size_and_resolution_of_a_png_are_read(tmp_path):
    header = (b"IHDR", struct.pack(">II5B", 1240, 620, 1, 0, 0, 0, 0))
    resolution = (b"pHYs", struct.pack(">IIB", 11811, 5906, 1))
    image = tmp_path / "page.png"

    image.write_bytes(png(header, resolution))
    page = read_page(image, 3)
    image.write_bytes(png(header))
    without = read_page(image, 1)

    assert (page.width, page.height, page.number) == (1240, 620, 3)
    assert (round(page.dpi_x), round(page.dpi_y)) == (300, 150)
    assert without == Page(image=image, width=1240, height=620, dpi_x=300, dpi_y=300)


@pytest.mark.parametrize("content", [b"\xff\xd8\xff\xe0 JPEG", b"II*\0\x08\0\0\0", b""])
def test_a_file_that_is_no_tiff_or_png_is_named(tmp_path, content):
    image = tmp_path / "scan.jpg"
    image.write_bytes(content)

    with pytest.raises(PluginError, match=r"scan\.jpg"):
        read_page(image, 1)
