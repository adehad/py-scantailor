"""Write recognised words as invisible text over the page they were found on.

PDF readers rebuild the reading order of a line from where its text sits. For
right-to-left text they reverse the characters and mirror the brackets, so those words
go into the page reversed and mirrored. Each word is one run of text: readers put
spaces between separately placed letters of an Arabic word.
"""

import struct
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import groupby
from typing import Final

import pikepdf
from scantailor_plugin import Box, Line

from scantailor.core.text_layer import TextLayer

_POINTS_PER_INCH: Final = 72.0
_FONT_NAME: Final = "/STO"
_FONT_UNITS: Final = 1000
# Share of a line's height below the baseline.
_DESCENT: Final = 0.2
_CMAP_BLOCK: Final = 100
_RIGHT_TO_LEFT: Final = frozenset({"R", "AL"})
# Letters and digits that run left to right inside a right-to-left word, and the
# signs that join them, as in 12.5 or 24/12.
_LEFT_TO_RIGHT: Final = frozenset({"L", "EN", "AN"})
_NUMBER_SIGNS: Final = frozenset({"ES", "CS", "ET"})
_JOINERS: Final = "\u200c\u200d"
_MIRRORED: Final = str.maketrans("()[]{}<>«»\u2039\u203a", ")(][}{><»«\u203a\u2039")
# Readers join two words that are closer than this share of the line's height, even
# with a space written between them.
_WORD_GAP: Final = 0.15


@dataclass(frozen=True)
class RecognisedPage:
    """The words of one output page.

    Attributes:
        lines (Sequence[Line]): Lines with boxes in page pixels.
        height (int): Height of the page in pixels.
        dpi (tuple[float, float]): Horizontal and vertical resolution of the page.
    """

    lines: Sequence[Line]
    height: int
    dpi: tuple[float, float]


def build_ocr_text_layers(
    pages: Sequence[RecognisedPage | None],
) -> list[TextLayer | None]:
    """Build the invisible text of a document's pages, which share one font.

    Args:
        pages (Sequence[RecognisedPage | None]): One per output page; None where a
            page has no recognised words.

    Returns:
        list[TextLayer | None]: One per page, None where there is nothing to write.
    """
    codes: dict[str, int] = {}
    contents = [None if page is None else _content(page, codes) for page in pages]
    if not codes:
        return [None] * len(pages)
    owner = pikepdf.Pdf.new()
    fonts = {"/Font": pikepdf.Dictionary({_FONT_NAME: _blank_font(owner, codes)})}
    return [
        TextLayer(content=content, resources=dict(fonts), _owner=owner)
        if content
        else None
        for content in contents
    ]


def _content(page: RecognisedPage, codes: dict[str, int]) -> bytes:
    runs = [
        _run(text, box, page, codes)
        for line in page.lines
        for text, box in _spaced(line)
    ]
    if not runs:
        return b""
    return "\n".join(["BT 3 Tr", f"{_FONT_NAME} 1 Tf", *runs, "ET"]).encode("ascii")


def _spaced(line: Line) -> Iterator[tuple[str, Box]]:
    """Yield a line's words with a space in every gap, narrowing words to make one."""
    following = [*line.words[1:], None]
    for word, after in zip(line.words, following, strict=True):
        box = word.box
        left, right = box.left, box.right
        wanted = min(_WORD_GAP * (box.bottom - box.top), (right - left) / 2)
        space = None
        if after is not None and after.box.left >= box.left:
            right = min(right, max(after.box.left - wanted, (left + right) / 2))
            space = (right, max(after.box.left, right + wanted))
        elif after is not None:
            left = max(left, min(after.box.right + wanted, (left + right) / 2))
            space = (min(after.box.right, left - wanted), left)
        yield word.text, box.model_copy(update={"left": left, "right": right})
        if space is not None:
            yield " ", box.model_copy(update={"left": space[0], "right": space[1]})


def _run(text: str, box: Box, page: RecognisedPage, codes: dict[str, int]) -> str:
    glyphs = _as_written(_letters(text))
    encoded = "".join(f"{codes.setdefault(g, len(codes) + 1):04X}" for g in glyphs)
    across, down = (_POINTS_PER_INCH / dpi for dpi in page.dpi)
    width = (box.right - box.left) * across / len(glyphs)
    height = (box.bottom - box.top) * down
    baseline = (page.height - box.bottom) * down + _DESCENT * height
    left = box.left * across
    return f"{width:.4f} 0 0 {height:.4f} {left:.4f} {baseline:.4f} Tm <{encoded}> Tj"


def _letters(text: str) -> list[str]:
    """Split text into letters, each with the marks and joiners that follow it."""
    letters: list[str] = []
    for character in text:
        attaches = unicodedata.category(character).startswith("M")
        if letters and (attaches or character in _JOINERS):
            letters[-1] += character
        else:
            letters.append(character)
    return letters


def _as_written(letters: list[str]) -> list[str]:
    """Arrange a word's letters so that readers return them in typing order."""
    directions = [unicodedata.bidirectional(letter[0]) for letter in letters]
    if _RIGHT_TO_LEFT.isdisjoint(directions):
        return letters
    runs_forward = [
        direction in _LEFT_TO_RIGHT
        or (
            direction in _NUMBER_SIGNS
            and 0 < i < len(letters) - 1
            and {directions[i - 1], directions[i + 1]} <= {"EN", "AN"}
        )
        for i, direction in enumerate(directions)
    ]
    written: list[str] = []
    for forward, group in groupby(
        reversed(list(zip(letters, runs_forward, strict=True))),
        key=lambda pair: pair[1],
    ):
        run = [letter for letter, _ in group]
        if forward:
            written += reversed(run)
        else:
            written += [letter[::-1].translate(_MIRRORED) for letter in run]
    return written


def _blank_font(owner: pikepdf.Pdf, codes: dict[str, int]) -> pikepdf.Object:
    """Build a font whose codes draw nothing and read back as the given letters."""
    name = pikepdf.Name("/ScanTailorBlank")
    descriptor = pikepdf.Dictionary(
        Type=pikepdf.Name.FontDescriptor,
        FontName=name,
        Flags=4,
        FontBBox=[
            0,
            -_DESCENT * _FONT_UNITS,
            _FONT_UNITS,
            (1 - _DESCENT) * _FONT_UNITS,
        ],
        ItalicAngle=0,
        Ascent=(1 - _DESCENT) * _FONT_UNITS,
        Descent=-_DESCENT * _FONT_UNITS,
        CapHeight=(1 - _DESCENT) * _FONT_UNITS,
        StemV=80,
        FontFile2=owner.make_stream(_blank_truetype()),
    )
    glyphs = pikepdf.Dictionary(
        Type=pikepdf.Name.Font,
        Subtype=pikepdf.Name.CIDFontType2,
        BaseFont=name,
        CIDSystemInfo=pikepdf.Dictionary(
            Registry=pikepdf.String("Adobe"),
            Ordering=pikepdf.String("Identity"),
            Supplement=0,
        ),
        FontDescriptor=owner.make_indirect(descriptor),
        DW=_FONT_UNITS,
        CIDToGIDMap=owner.make_stream(bytes(2 * (len(codes) + 1))),
    )
    return owner.make_indirect(
        pikepdf.Dictionary(
            Type=pikepdf.Name.Font,
            Subtype=pikepdf.Name.Type0,
            BaseFont=name,
            Encoding=pikepdf.Name("/Identity-H"),
            DescendantFonts=pikepdf.Array([owner.make_indirect(glyphs)]),
            ToUnicode=owner.make_stream(_to_unicode(codes)),
        )
    )


def _to_unicode(codes: dict[str, int]) -> bytes:
    entries = [
        f"<{code:04X}> <{letter.encode('utf-16-be').hex().upper()}>"
        for letter, code in codes.items()
    ]
    blocks = (entries[i : i + _CMAP_BLOCK] for i in range(0, len(entries), _CMAP_BLOCK))
    return "\n".join(
        [
            "/CIDInit /ProcSet findresource begin 12 dict begin begincmap",
            "/CMapName /Adobe-Identity-UCS def /CMapType 2 def",
            "1 begincodespacerange <0000> <FFFF> endcodespacerange",
            *(
                "\n".join([f"{len(block)} beginbfchar", *block, "endbfchar"])
                for block in blocks
            ),
            "endcmap CMapName currentdict /CMap defineresource pop end end",
        ]
    ).encode("ascii")


def _blank_truetype() -> bytes:
    """Build the smallest TrueType file a PDF can embed.

    Its one glyph is a line across the letter's box and back, which has a size but no
    area to paint. PDFium leaves out one-letter words when the glyph has no size.
    """
    ascent = round((1 - _DESCENT) * _FONT_UNITS)
    descent = -round(_DESCENT * _FONT_UNITS)
    outline = struct.pack(
        ">5h2H2B4h",
        *(1, 0, descent, _FONT_UNITS, ascent),
        *(1, 0),
        *(1, 1),
        *(0, _FONT_UNITS, descent, ascent - descent),
    )
    tables = {
        b"glyf": outline,
        b"head": struct.pack(
            ">4I2H2q4h2H3h",
            *(0x00010000, 0x00010000, 0, 0x5F0F3CF5),
            *(0, _FONT_UNITS),
            *(0, 0),
            *(0, descent, _FONT_UNITS, ascent),
            *(0, 8),
            *(2, 0, 0),
        ),
        b"hhea": struct.pack(
            ">I3hH11hH",
            0x00010000,
            *(ascent, descent, 0),
            _FONT_UNITS,
            *(0, 0, _FONT_UNITS, 1, 0, 0, 0, 0, 0, 0, 0),
            1,
        ),
        b"hmtx": struct.pack(">Hh", _FONT_UNITS, 0),
        b"loca": struct.pack(">2H", 0, len(outline) // 2),
        b"maxp": struct.pack(">I14H", 0x00010000, 1, 2, 1, 0, 0, 1, *(0,) * 8),
    }
    return _sfnt(tables.items())


def _sfnt(tables: Iterable[tuple[bytes, bytes]]) -> bytes:
    """Join TrueType tables, given in tag order, behind their directory."""
    tables = list(tables)
    count = len(tables)
    power = count.bit_length() - 1
    span = 16 << power
    directory = struct.pack(">I4H", 0x00010000, count, span, power, 16 * count - span)
    offset = len(directory) + 16 * count
    body = b""
    for tag, data in tables:
        padded = data + bytes(-len(data) % 4)
        total = sum(struct.unpack(f">{len(padded) // 4}I", padded)) & 0xFFFFFFFF
        directory += struct.pack(">4s3I", tag, total, offset + len(body), len(data))
        body += padded
    return directory + body
