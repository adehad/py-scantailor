"""Carry a source PDF page's text layer onto the processed output page.

The text-showing content of a source page (every BT..ET block, including those
drawn by form XObjects, and the fonts it references) is re-wrapped so that,
placed on an output page, each glyph lands over the same part of the picture it
sat over in the source. Rendering mode 3 makes it invisible: selectable and
searchable, never painted. Type 3 fonts ignore the rendering mode, so they are
replaced by stand-ins with the same metrics whose glyphs draw nothing.

Only characters that the output page shows are carried. When it shows them all
and the source-to-output mapping is affine, the original text operators move as
one block. Otherwise the text is read back through pdfium and re-placed character
by character, in a plain font whose codes are mapped to the characters by a
ToUnicode table.
"""

import math
import unicodedata
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Final

import numpy as np
import pikepdf
import pypdfium2 as pdfium
from loguru import logger
from numpy.typing import ArrayLike, NDArray

from scantailor.core.dewarp_spec import DewarpSpec
from scantailor.core.models import Dpi, OrthogonalRotation
from scantailor.core.pdf_pool import map_pool_progress
from scantailor.core.text_geometry import SourceArea, TextGeometry, TextLayerJob
from scantailor.core.transformation import (
    ImageTransformation,
    orthogonal_rotation_matrix,
)
from scantailor.dewarping.point_mapper import DewarpingPointMapper

_POINTS_PER_INCH: Final = 72.0
_INVISIBLE_RENDER_MODE: Final = 3
# Text state operators that persist in the graphics state outside BT..ET.
_TEXT_STATE_OPERATORS: Final = frozenset({"Tc", "Tw", "Tz", "TL", "Tf", "Ts"})
_MIN_DETERMINANT: Final = 1e-12
_DIRECT_OBJECT: Final = (0, 0)
_MAX_FORM_DEPTH: Final = 12
_SHOWS_TEXT: Final = frozenset({"Tj", "TJ", "'", '"'})
# pdfium extracts no text from codes below 0x21, so the codes of a generated
# font start there.
_FIRST_CODE: Final = 0x21
_CODES_PER_FONT: Final = 256 - _FIRST_CODE
_GENERATED_FONT_PREFIX: Final = "/STU"
# What pdfium reports for a hyphen that ends a line.
_LINE_END_HYPHEN: Final = 0x02
# Greatest height of the characters beside a line break, as a part of the distance
# between the two lines.
_LINE_BREAK_HEIGHT: Final = 0.9
# Width of a plain glyph of a generated font, which the font's matrix makes one em.
# Poppler takes the size of a Type 3 font to be twice the width of its first glyph
# times the vertical scale of its matrix, and joins words that are closer than a tenth
# of that size. Every generated font starts with a plain glyph, so the size is right.
# Poppler prefers a glyph named "m", or else any with a one-letter name, to the first
# one, so glyph names must have more than one letter.
_GLYPH_WIDTH: Final = 500
# Other widths are rounded to this, so that few glyphs of a page need their own code.
_GLYPH_WIDTH_STEP: Final = 50

_PointMapper = Callable[[NDArray[np.float64]], NDArray[np.float64]]

ObjectGen = tuple[int, int]
# A Unicode code point and the width of its glyph.
GeneratedGlyph = tuple[int, int]
# An object number, and where to find the object from the page's resources when
# it is written directly in a resource dictionary and has no number.
FontRef = tuple[ObjectGen, tuple[str, ...]]


@dataclass
class TextLayer:
    """Invisible text for one output page.

    Attributes:
        content (bytes): Content stream operators to append to the output page,
            in output PDF user space (points, origin bottom-left).
        resources (dict[str, pikepdf.Object]): Page resources the content needs,
            fonts under ``"/Font"``. The objects live in a private PDF kept alive
            by this layer; a writer must ``copy_foreign`` them into its document.
    """

    content: bytes
    resources: dict[str, Any] = field(default_factory=dict)
    _owner: pikepdf.Pdf | None = field(default=None, repr=False, compare=False)


def _inherited(node: pikepdf.Object | None, key: str) -> pikepdf.Object | None:
    while node is not None:
        if key in node:
            return node[key]
        node = node.get("/Parent")
    return None


def _matrix_of(operands: Sequence[pikepdf.Object | float]) -> NDArray[np.float64]:
    a, b, c, d, e, f = (float(v) for v in operands)
    return np.array([[a, c, e], [b, d, f], [0, 0, 1]], dtype=np.float64)


def _cm_operands(matrix: NDArray[np.float64]) -> list[pikepdf.Object]:
    values = (
        matrix[0, 0],
        matrix[1, 0],
        matrix[0, 1],
        matrix[1, 1],
        matrix[0, 2],
        matrix[1, 2],
    )
    return [pikepdf.Object.parse(f"{v:.6f}".encode()) for v in values]


def _instruction(
    operator: str, *operands: pikepdf.Object | float
) -> pikepdf.ContentStreamInstruction:
    return pikepdf.ContentStreamInstruction(list(operands), pikepdf.Operator(operator))


_Instruction = pikepdf.ContentStreamInstruction
_Resources = pikepdf.Object | None


class _TextCollector:
    """Collects the text blocks of a page, descending into form XObjects.

    Each BT..ET block is wrapped in q/cm/Q with the CTM and the text state in
    force at its start, and its render mode forced to invisible. Fonts are
    renamed on collection, so two resource dictionaries that use one name for
    different fonts do not clash on the output page.
    """

    def __init__(self) -> None:
        self.output: list[_Instruction] = []
        self.fonts: dict[str, FontRef] = {}
        self._aliases: dict[ObjectGen | tuple[str, ...], str] = {}

    def collect(self, page: pikepdf.Page) -> None:
        resources = _inherited(page.obj, "/Resources")
        self._run(
            pikepdf.parse_content_stream(page), resources, (), np.eye(3), {}, 0, ()
        )
        used = {str(i.operands[0]) for i in self.output if str(i.operator) == "Tf"}
        self.fonts = {name: ref for name, ref in self.fonts.items() if name in used}

    def _font_alias(
        self, resources: _Resources, path: tuple[str, ...], name: str
    ) -> str | None:
        fonts = None if resources is None else resources.get("/Font")
        if fonts is None or name not in fonts:
            logger.warning("Font {} not in resources", name)
            return None
        objgen = fonts[name].objgen
        key = objgen if objgen != _DIRECT_OBJECT else (*path, "/Font", name)
        alias = self._aliases.get(key)
        if alias is None:
            alias, number = name, 1
            while alias in self.fonts:
                number += 1
                alias = f"{name}_{number}"
            self._aliases[key] = alias
            self.fonts[alias] = (objgen, (*path, "/Font", name))
        return alias

    def _with_font_alias(
        self, item: _Instruction, resources: _Resources, path: tuple[str, ...]
    ) -> _Instruction:
        operands = list(item.operands)
        alias = self._font_alias(resources, path, str(operands[0]))
        if alias is None or alias == str(operands[0]):
            return item
        return _instruction("Tf", pikepdf.Name(alias), operands[1])

    def _run(
        self,
        items: Sequence[Any],
        resources: _Resources,
        path: tuple[str, ...],
        ctm: NDArray[np.float64],
        state: dict[str, _Instruction],
        depth: int,
        active_forms: tuple[ObjectGen, ...],
    ) -> None:
        ctm_stack: list[NDArray[np.float64]] = []
        state_stack: list[dict[str, _Instruction]] = []
        state = dict(state)
        in_text = False

        for item in items:
            if isinstance(item, pikepdf.ContentStreamInlineImage):
                continue
            operator = str(item.operator)
            operands = list(item.operands)

            if in_text:
                if operator == "Tr":
                    continue
                if operator == "Tf":
                    item = self._with_font_alias(item, resources, path)
                if operator in _TEXT_STATE_OPERATORS:
                    state[operator] = item
                self.output.append(item)
                if operator == "ET":
                    self.output.append(_instruction("Q"))
                    in_text = False
                continue

            if operator == "q":
                ctm_stack.append(ctm)
                state_stack.append(dict(state))
            elif operator == "Q" and ctm_stack:
                ctm = ctm_stack.pop()
                state = state_stack.pop()
            elif operator == "cm":
                ctm = ctm @ _matrix_of(operands)
            elif operator == "Tf":
                state["Tf"] = self._with_font_alias(item, resources, path)
            elif operator in _TEXT_STATE_OPERATORS:
                state[operator] = item
            elif operator == "Do":
                self._enter_form(
                    str(operands[0]), resources, path, ctm, state, depth, active_forms
                )
            elif operator == "BT":
                in_text = True
                self.output.append(_instruction("q"))
                self.output.append(_instruction("cm", *_cm_operands(ctm)))
                self.output.extend(state.values())
                self.output.append(item)
                self.output.append(_instruction("Tr", _INVISIBLE_RENDER_MODE))

    def _enter_form(
        self,
        name: str,
        resources: _Resources,
        path: tuple[str, ...],
        ctm: NDArray[np.float64],
        state: dict[str, _Instruction],
        depth: int,
        active_forms: tuple[ObjectGen, ...],
    ) -> None:
        xobjects = None if resources is None else resources.get("/XObject")
        form = None if xobjects is None else xobjects.get(name)
        if (
            form is None
            or form.get("/Subtype") != "/Form"
            or depth >= _MAX_FORM_DEPTH
            or (form.objgen != _DIRECT_OBJECT and form.objgen in active_forms)
        ):
            return
        matrix = form.get("/Matrix")
        form_ctm = ctm if matrix is None else ctm @ _matrix_of(list(matrix))
        own = form.get("/Resources")
        form_resources = resources if own is None else own
        form_path = path if own is None else (*path, "/XObject", name, "/Resources")
        self._run(
            pikepdf.parse_content_stream(form),
            form_resources,
            form_path,
            form_ctm,
            state,
            depth + 1,
            (*active_forms, form.objgen),
        )


def _page_orientation_matrix(page: pikepdf.Page) -> NDArray[np.float64]:
    """Map PDF user space (points, y up) to the rendered page (points, y down)."""
    left, bottom, right, top = (float(v) for v in page.cropbox)
    x0, y0 = min(left, right), min(bottom, top)
    width, height = abs(right - left), abs(top - bottom)
    unrotated = np.array([[1, 0, -x0], [0, -1, y0 + height], [0, 0, 1]], dtype=float)
    rotation = int(_inherited(page.obj, "/Rotate") or 0) % 360
    if rotation == 90:
        turn = np.array([[0, -1, height], [1, 0, 0], [0, 0, 1]], dtype=float)
    elif rotation == 180:
        turn = np.array([[-1, 0, width], [0, -1, height], [0, 0, 1]], dtype=float)
    elif rotation == 270:
        turn = np.array([[0, 1, 0], [-1, 0, width], [0, 0, 1]], dtype=float)
    else:
        turn = np.eye(3)
    return turn @ unrotated


def _source_pixels_matrix(source_dpi: Dpi) -> NDArray[np.float64]:
    return np.diag(
        np.array(
            [
                source_dpi.horizontal / _POINTS_PER_INCH,
                source_dpi.vertical / _POINTS_PER_INCH,
                1.0,
            ],
            dtype=np.float64,
        )
    )


def _output_points_matrix(
    output_dpi: Dpi, output_height_px: float
) -> NDArray[np.float64]:
    return np.array(
        [
            [_POINTS_PER_INCH / output_dpi.horizontal, 0, 0],
            [
                0,
                -_POINTS_PER_INCH / output_dpi.vertical,
                output_height_px * _POINTS_PER_INCH / output_dpi.vertical,
            ],
            [0, 0, 1],
        ]
    )


def _source_points_matrix(page: pikepdf.Page, job: TextLayerJob) -> NDArray[np.float64]:
    """Map PDF user space to the source pixels of ``job``, turned as it says."""
    dpi = Dpi(horizontal=job.source_dpi[0], vertical=job.source_dpi[1])
    to_pixels = _source_pixels_matrix(dpi) @ _page_orientation_matrix(page)
    left, bottom, right, top = (float(v) for v in page.cropbox)
    corners = np.array([[left, right], [bottom, top], [1, 1]], dtype=np.float64)
    width, height = (to_pixels @ corners).max(axis=1)[:2]
    turn = orthogonal_rotation_matrix(
        OrthogonalRotation(degrees=job.rotation), width, height
    )
    return turn @ to_pixels


@dataclass(frozen=True)
class TextLayerData:
    """What a worker returns for one text layer.

    Attributes:
        content (bytes): Content stream of the layer.
        fonts (dict[str, tuple[tuple[int, int], tuple[str, ...]]]):
            Object number and generation, in the source
            PDF, of each font the content selects, and the path to it from the
            page's resources for a font written directly in a dictionary.
        generated_fonts (dict[str, tuple[tuple[int, int], ...]]): Fonts the layer
            defines itself, by name: the Unicode code point and the glyph width of
            each code, from the first.
    """

    content: bytes
    fonts: dict[str, FontRef]
    generated_fonts: dict[str, tuple[GeneratedGlyph, ...]] = field(default_factory=dict)


def _font_at(source: pikepdf.Pdf, page_index: int, reference: FontRef) -> Any:
    """Find a font by object number, or by its path through the page's resources."""
    objgen, path = reference
    if objgen != _DIRECT_OBJECT:
        return source.get_object(objgen)
    node: Any = _inherited(source.pages[page_index].obj, "/Resources")
    try:
        for key in path:
            node = node[key]
    except KeyError, TypeError, AttributeError:
        return None
    return node


def _affine_checks(job: TextLayerJob) -> NDArray[np.float64] | None:
    matrix = np.array(job.matrix, dtype=np.float64).reshape(3, 3)
    if not np.allclose(matrix[2], [0, 0, 1], atol=1e-9):
        logger.info(
            "Page {}: no text layer, transformation is projective", job.page_index
        )
        return None
    if abs(np.linalg.det(matrix[:2, :2])) < _MIN_DETERMINANT:
        logger.info(
            "Page {}: no text layer, transformation is singular", job.page_index
        )
        return None
    return matrix


def _extract_layer(source: pikepdf.Pdf, job: TextLayerJob) -> TextLayerData | None:
    matrix = _affine_checks(job)
    if matrix is None:
        return None
    to_view = (
        np.array(
            [[1, 0, -job.rect_x], [0, 1, -job.rect_y], [0, 0, 1]], dtype=np.float64
        )
        @ matrix
    )
    page = source.pages[job.page_index]
    if job.dewarped:
        if job.dewarp is None:
            logger.info("Page {}: no text layer for a dewarped page", job.page_index)
            return None
        mapper = _dewarp_mapper(job, to_view, job.dewarp)
        if mapper is None:
            logger.info("Page {}: no text layer, dewarp model unusable", job.page_index)
            return None
        return _placed_layer(page, job, _shown_characters(page, job, mapper)[0], mapper)

    whole = _source_operators_layer(page, job, to_view)
    if whole is None:
        return None
    mapper = _affine_mapper(to_view)
    shown, all_shown = _shown_characters(page, job, mapper)
    return whole if all_shown else _placed_layer(page, job, shown, mapper)


def _source_operators_layer(
    page: pikepdf.Page, job: TextLayerJob, to_view: NDArray[np.float64]
) -> TextLayerData | None:
    """Move the page's own text operators, all of them, onto the output page."""
    collector = _TextCollector()
    collector.collect(page)
    if not any(str(i.operator) in _SHOWS_TEXT for i in collector.output):
        logger.info("Page {}: no text to carry over", job.page_index)
        return None

    output_dpi = Dpi(horizontal=job.output_dpi[0], vertical=job.output_dpi[1])
    cm = (
        _output_points_matrix(output_dpi, job.rect_height)
        @ to_view
        @ _source_points_matrix(page, job)
    )
    content = pikepdf.unparse_content_stream(
        [
            _instruction("q"),
            _instruction("cm", *_cm_operands(cm)),
            *collector.output,
            _instruction("Q"),
        ]
    )
    return TextLayerData(content, collector.fonts)


def _affine_mapper(matrix: NDArray[np.float64]) -> _PointMapper:
    def map_points(points: NDArray[np.float64]) -> NDArray[np.float64]:
        homogeneous = np.column_stack([points, np.ones(len(points))])
        return (homogeneous @ matrix.T)[:, :2]

    return map_points


def _dewarp_mapper(
    job: TextLayerJob, to_view: NDArray[np.float64], spec: DewarpSpec
) -> _PointMapper | None:
    """Return a function taking source pixels to dewarped output pixels, or None.

    The output generator dewarps the page in its view, the source image after
    the page's transformation, so source pixels are carried into the view first
    and then through the same model the generator built.
    """
    width, height = round(job.rect_width), round(job.rect_height)
    if width <= 0 or height <= 0:
        return None

    in_view = _affine_mapper(to_view)

    def edge_in_view(
        polyline: tuple[tuple[float, float], ...],
    ) -> list[tuple[float, float]]:
        mapped = in_view(np.asarray(polyline, dtype=np.float64))
        return [(float(x), float(y)) for x, y in mapped]

    try:
        mapper = DewarpingPointMapper(
            edge_in_view(spec.top),
            edge_in_view(spec.bottom),
            spec.depth_perception,
            (width, height),
            spec.post_deskew_angle,
        )
    except ValueError, ArithmeticError, np.linalg.LinAlgError, IndexError:
        return None

    def map_points(source_px: NDArray[np.float64]) -> NDArray[np.float64]:
        return mapper.to_dewarped(in_view(source_px))

    return map_points


@dataclass(frozen=True)
class _SourceChar:
    """A character in PDF user space.

    Attributes:
        codepoint: Its Unicode code point.
        left: Left edge of its box, which spans the font's ascent and descent.
        bottom: Bottom edge of that box.
        right: Right edge of that box.
        top: Top edge of that box.
        quarter_turns: Clockwise from upright.
        line: Number of the text line it is on.
        ink: Centre of its outline; None when pdfium gives it none.
    """

    codepoint: int
    left: float
    bottom: float
    right: float
    top: float
    quarter_turns: int = 0
    line: int = 0
    ink: tuple[float, float] | None = None

    def draws_nothing(self) -> bool:
        character = chr(self.codepoint)
        return character.isspace() or unicodedata.category(character) == "Cf"

    def centre(self) -> tuple[float, float]:
        return (self.left + self.right) / 2, (self.bottom + self.top) / 2

    def frame(self) -> tuple[tuple[float, float], ...]:
        """Return the origin, the end of the baseline and the top above the origin."""
        corners = (
            (self.left, self.bottom),
            (self.left, self.top),
            (self.right, self.top),
            (self.right, self.bottom),
        )
        turns = self.quarter_turns
        return corners[turns], corners[turns - 1], corners[(turns + 1) % 4]


def _source_characters(pdf_path: str, page_index: int) -> list[_SourceChar]:
    """Read every positioned character of a page, in reading order, via pdfium."""
    document = pdfium.PdfDocument(pdf_path)
    try:
        textpage = document[page_index].get_textpage()
        count = textpage.count_chars()
        characters: list[_SourceChar] = []
        high = line = 0
        for index in range(count):
            # pdfium counts UTF-16 code units, two for a character beyond U+FFFF.
            unit = pdfium.raw.FPDFText_GetUnicode(textpage, index)
            if 0xD800 <= unit < 0xDC00:
                high = unit
                continue
            if 0xDC00 <= unit < 0xE000:
                unit = 0x10000 + ((high - 0xD800) << 10) + unit - 0xDC00 if high else 0
            high = 0
            this_line = line
            if unit in (0x0A, 0x0D, _LINE_END_HYPHEN):
                line += 1
            if unit == _LINE_END_HYPHEN:
                unit = ord("-")
            if unit in (0x00, 0x0A, 0x0D):
                continue
            left, bottom, right, top = textpage.get_charbox(index, loose=True)
            if right <= left or top <= bottom:
                continue
            angle = pdfium.raw.FPDFText_GetCharAngle(textpage, index)
            turns = round(angle / (math.pi / 2)) % 4
            ink = _box_centre(textpage.get_charbox(index))
            characters.append(
                _SourceChar(unit, left, bottom, right, top, turns, this_line, ink)
            )
        return characters
    finally:
        document.close()


def _box_centre(
    box: tuple[float, float, float, float],
) -> tuple[float, float] | None:
    left, bottom, right, top = box
    if right <= left or top <= bottom:
        return None
    return (left + right) / 2, (bottom + top) / 2


def _inside(polygon: ArrayLike, points: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Tell which points a polygon encloses, by the even-odd rule."""
    start = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    end = np.roll(start, -1, axis=0)
    x, y = points[:, :1], points[:, 1:]
    crosses = (start[:, 1] > y) != (end[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (end[:, 0] - start[:, 0]) / (end[:, 1] - start[:, 1])
        to_the_right = x < start[:, 0] + (y - start[:, 1]) * slope
    return np.count_nonzero(crosses & to_the_right, axis=1) % 2 == 1


def _shown_characters(
    page: pikepdf.Page, job: TextLayerJob, mapper: _PointMapper
) -> tuple[list[_SourceChar], bool]:
    """Read the characters that lie where the output shows the source.

    A character is shown when the centre of its outline or of its box is. The two
    differ for a character that is low or high on its line, such as an asterisk,
    and an outline is a guess for a font that is not in the file.

    Args:
        page (pikepdf.Page): Source page.
        job (TextLayerJob): The output page.
        mapper (_PointMapper): Source pixels to output pixels.

    Returns:
        tuple[list[_SourceChar], bool]: The characters in reading order, and
            whether they are all the page has. Those that draw nothing do not
            count: the space that ends a line lies outside a tight content box.
    """
    characters = _source_characters(job.pdf_path, job.page_index)
    if not characters:
        return [], True
    boxes = np.array([c.centre() for c in characters], dtype=np.float64)
    inks = np.array([c.ink or c.centre() for c in characters], dtype=np.float64)
    shown = _shown_points(page, job, mapper, boxes) | _shown_points(
        page, job, mapper, inks
    )
    _keep_spaces_between(characters, shown)
    pairs = list(zip(characters, shown, strict=True))
    return (
        [character for character, keep in pairs if keep],
        all(keep or character.draws_nothing() for character, keep in pairs),
    )


def _keep_spaces_between(
    characters: list[_SourceChar], shown: NDArray[np.bool_]
) -> None:
    """Show what draws nothing between two shown characters of one line."""
    drawn = [i for i, c in enumerate(characters) if not c.draws_nothing()]
    for before, after in pairwise(drawn):
        same_line = characters[before].line == characters[after].line
        if same_line and shown[before] and shown[after]:
            shown[before:after] = True


def _shown_points(
    page: pikepdf.Page,
    job: TextLayerJob,
    mapper: _PointMapper,
    points: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Tell which points of the source page, in user space, the output shows."""
    left, bottom, right, top = (float(v) for v in page.cropbox)
    on_scan = _inside(
        [(left, bottom), (right, bottom), (right, top), (left, top)], points
    )
    pixels = _affine_mapper(_source_points_matrix(page, job))(points)
    placed = mapper(pixels)
    size = (job.rect_width, job.rect_height)
    shown = on_scan & ((placed >= 0) & (placed <= size)).all(axis=1)
    for area in job.kept_areas:
        shown &= _inside(area, pixels)
    return shown


def _separate_lines(corners: NDArray[np.float64], lines: NDArray[np.int64]) -> None:
    """Lower the characters at both sides of a line break so that pdfium sees it.

    pdfium starts a new line when the next character is at least one height of the
    last one above or below it, and in sideways text when their boxes do not
    overlap. Boxes that span the font's ascent and descent can be taller than the
    distance between two lines.

    Args:
        corners (numpy.ndarray of numpy.float64): The ``frame`` of each character
            in output points, shape (n, 3, 2). Changed in place.
        lines (numpy.ndarray of numpy.int64): The line of each character.
    """
    last = np.flatnonzero(np.diff(lines))
    up = corners[last, 2] - corners[last, 0]
    height = np.linalg.norm(up, axis=1)
    between = corners[last + 1, 0] - corners[last, 0]
    step = np.abs((between * up).sum(axis=1)) / height
    # A step this small is between two texts on one line, not between lines.
    is_break = step > 0.1 * height
    for side in (last[is_break], last[is_break] + 1):
        up = corners[side, 2] - corners[side, 0]
        limit = _LINE_BREAK_HEIGHT * step[is_break] / np.linalg.norm(up, axis=1)
        corners[side, 2] = corners[side, 0] + up * np.minimum(limit, 1.0)[:, None]


def _shown_code(code: int) -> str:
    return f"<{code % _CODES_PER_FONT + _FIRST_CODE:02x}>"


def _pair(
    first: NDArray[np.float64], second: NDArray[np.float64]
) -> tuple[NDArray[np.float64], int, float] | None:
    """Fit the first two characters of a line into one text object.

    pdfium takes the direction of writing from an object that has two characters.
    For a single one it guesses from the whole page, and it guesses vertical when
    narrow columns leave more of the page's width empty than of its height.

    Args:
        first (numpy.ndarray of numpy.float64): ``frame`` of the first one, in
            output points.
        second (numpy.ndarray of numpy.float64): ``frame`` of the second one.

    Returns:
        tuple[numpy.ndarray, int, float] | None: The height both share, the glyph
            width of the second one, and how far it moves back from the end of the
            first one, in thousandths of the first one's width. None when they are
            not side by side.
    """
    along, up = first[1] - first[0], first[2] - first[0]
    width, height = np.linalg.norm(along), np.linalg.norm(up)
    second_up = second[2] - second[0]
    step = second[0] - first[0]
    forward = float(step @ along) / width
    if not 0 < forward < 1.5 * width or abs(float(step @ up)) > 0.1 * height**2:
        return None
    steps = np.linalg.norm(second[1] - second[0]) / width * _GLYPH_WIDTH
    glyph_width = max(round(steps / _GLYPH_WIDTH_STEP), 1) * _GLYPH_WIDTH_STEP
    shorter = min(up, second_up, key=np.linalg.norm)
    return shorter, glyph_width, 1000 * (1 - forward / width)


def _placed_layer(
    page: pikepdf.Page,
    job: TextLayerJob,
    characters: list[_SourceChar],
    mapper: _PointMapper,
) -> TextLayerData | None:
    """Write each character at its place on the output page, in a generated font."""
    if not characters:
        logger.info("Page {}: no text to carry over", job.page_index)
        return None
    output_dpi = Dpi(horizontal=job.output_dpi[0], vertical=job.output_dpi[1])
    to_points = _affine_mapper(_output_points_matrix(output_dpi, job.rect_height))
    user = np.array([c.frame() for c in characters], dtype=np.float64).reshape(-1, 2)
    placed = mapper(_affine_mapper(_source_points_matrix(page, job))(user))
    corners = to_points(placed).reshape(-1, 3, 2)
    _separate_lines(corners, np.array([c.line for c in characters], dtype=np.int64))

    placeable = np.isfinite(corners).all(axis=(1, 2))
    codes: dict[GeneratedGlyph, int] = {}
    lines = [f"BT {_INVISIBLE_RENDER_MODE} Tr"]
    current_font = line = paired = -1
    for index in np.flatnonzero(placeable).tolist():
        starts_line = characters[index].line != line
        line = characters[index].line
        if index == paired:
            continue
        glyph = characters[index].codepoint, _GLYPH_WIDTH
        code = codes.setdefault(glyph, len(codes))
        font = code // _CODES_PER_FONT
        if font != current_font:
            lines.append(f"{_GENERATED_FONT_PREFIX}{font} 1 Tf")
            current_font = font
        (origin, end, top), shown = corners[index], _shown_code(code)
        along, up = end - origin, top - origin
        after = index + 1
        if (
            starts_line
            and after < len(characters)
            and placeable[after]
            and characters[after].line == line
        ):
            pair = _pair(corners[index], corners[after])
            if pair is not None:
                shared_up, glyph_width, back = pair
                glyph = characters[after].codepoint, glyph_width
                next_code = codes.get(glyph, len(codes))
                # In the same font, so it is never the first glyph of a new one.
                if next_code // _CODES_PER_FONT == font:
                    codes[glyph] = next_code
                    up = shared_up
                    shown = f"{shown} {back:.1f} {_shown_code(next_code)}"
                    paired = after
        lines.append(
            f"{along[0]:.4f} {along[1]:.4f} {up[0]:.4f} {up[1]:.4f} "
            f"{origin[0]:.4f} {origin[1]:.4f} Tm [{shown}] TJ"
        )
    lines.append("ET")
    if not codes:
        return None
    glyphs = tuple(codes)
    generated = {
        f"{_GENERATED_FONT_PREFIX}{start // _CODES_PER_FONT}": glyphs[
            start : start + _CODES_PER_FONT
        ]
        for start in range(0, len(glyphs), _CODES_PER_FONT)
    }
    return TextLayerData("\n".join(lines).encode("ascii"), {}, generated)


def _copy_object(owner: pikepdf.Pdf, source: pikepdf.Pdf, value: Any) -> Any:
    """Copy an object, direct or not, from ``source`` into ``owner``."""
    if not value.is_indirect:
        value = source.make_indirect(value)
    return owner.copy_foreign(value)


def _generated_font(
    owner: pikepdf.Pdf, glyphs: tuple[GeneratedGlyph, ...]
) -> pikepdf.Object:
    """Build a font whose glyphs have the given widths and extract as given.

    The glyphs draw nothing, but their box fills the width and a little more. pdfium
    finds the lines of text by these boxes. It takes boxes narrower than their
    advance for vertical writing, and starts a new line between two letters of
    sideways text whose boxes do not overlap.
    """
    entries = "\n".join(
        f"<{code:02X}> <{_utf16_hex(codepoint)}>"
        for code, (codepoint, _) in enumerate(glyphs, start=_FIRST_CODE)
    )
    cmap = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        "/CMapName /Adobe-Identity-UCS def /CMapType 2 def\n"
        "1 begincodespacerange <00> <FF> endcodespacerange\n"
        f"{len(glyphs)} beginbfchar\n{entries}\nendbfchar\n"
        "endcmap CMapName currentdict /CMap defineresource pop end end"
    )
    to_unicode = owner.make_stream(cmap.encode("ascii"))
    widths = [width for _, width in glyphs]
    boxes = {
        f"/w{width}": owner.make_stream(
            f"{width} 0 -10 0 {width + 10} 1000 d1".encode("ascii")
        )
        for width in set(widths)
    }
    names = [pikepdf.Name(f"/w{width}") for width in widths]
    return owner.make_indirect(
        pikepdf.Dictionary(
            Type=pikepdf.Name.Font,
            Subtype=pikepdf.Name.Type3,
            FontBBox=pikepdf.Array([0, 0, max(widths), 1000]),
            FontMatrix=pikepdf.Object.parse(b"[0.002 0 0 0.001 0 0]"),
            CharProcs=pikepdf.Dictionary(boxes),
            Encoding=pikepdf.Dictionary(
                Type=pikepdf.Name.Encoding,
                Differences=pikepdf.Array([_FIRST_CODE, *names]),
            ),
            Resources=pikepdf.Dictionary(),
            FirstChar=_FIRST_CODE,
            LastChar=_FIRST_CODE + len(glyphs) - 1,
            Widths=pikepdf.Array(widths),
            ToUnicode=to_unicode,
        )
    )


def _utf16_hex(codepoint: int) -> str:
    return chr(codepoint).encode("utf-16-be").hex().upper()


def _is_type3(font: Any) -> bool:
    return font.get("/Subtype") == "/Type3"


def _invisible_type3(owner: pikepdf.Pdf, source: pikepdf.Pdf, font: Any) -> Any:
    """Copy a Type 3 font with glyph procedures that paint nothing.

    Widths, encoding and ToUnicode are kept, so the text still advances and
    extracts as it did.
    """
    widths = [float(w) for w in font.get("/Widths", [])]
    first = int(font.get("/FirstChar", 0))
    code_of: dict[str, int] = {}
    encoding = font.get("/Encoding")
    if isinstance(encoding, pikepdf.Dictionary) and "/Differences" in encoding:
        code = 0
        for entry in encoding["/Differences"]:
            if isinstance(entry, pikepdf.Name):
                code_of[str(entry)] = code
                code += 1
            else:
                code = int(entry)
    procs = pikepdf.Dictionary()
    char_procs = font.get("/CharProcs")
    for name in () if char_procs is None else char_procs.keys():
        index = code_of.get(name, -1) - first
        width = widths[index] if 0 <= index < len(widths) else 0.0
        procs[name] = owner.make_stream(f"{width:g} 0 d0".encode("ascii"))
    stand_in = pikepdf.Dictionary(
        Type=pikepdf.Name.Font,
        Subtype=pikepdf.Name.Type3,
        FontBBox=pikepdf.Array([float(v) for v in font.get("/FontBBox", [0, 0, 0, 0])]),
        FontMatrix=pikepdf.Array(
            [float(v) for v in font.get("/FontMatrix", [0.001, 0, 0, 0.001, 0, 0])]
        ),
        CharProcs=owner.make_indirect(procs),
        FirstChar=first,
        LastChar=int(font.get("/LastChar", first + len(widths) - 1)),
        Widths=pikepdf.Array(widths),
    )
    if encoding is not None:
        stand_in["/Encoding"] = _copy_object(owner, source, encoding)
    if "/ToUnicode" in font:
        stand_in["/ToUnicode"] = _copy_object(owner, source, font["/ToUnicode"])
    return owner.make_indirect(stand_in)


def _attach_layer(
    data: TextLayerData, source: pikepdf.Pdf, job: TextLayerJob, owner: pikepdf.Pdf
) -> TextLayer:
    """Make a layer whose fonts are objects of ``owner``, copied from ``source``."""
    fonts = pikepdf.Dictionary()
    for name, reference in data.fonts.items():
        font = _font_at(source, job.page_index, reference)
        if font is None:
            continue
        if _is_type3(font):
            fonts[name] = _invisible_type3(owner, source, font)
        else:
            fonts[name] = _copy_object(owner, source, font)
    for name, glyphs in data.generated_fonts.items():
        fonts[name] = _generated_font(owner, glyphs)
    return TextLayer(content=data.content, resources={"/Font": fonts}, _owner=owner)


def build_text_layer(
    pdf_path: Path,
    page_index: int,
    transformation: ImageTransformation,
    source_dpi: Dpi,
    output_dpi: Dpi,
    *,
    dewarped: bool = False,
    dewarp: DewarpSpec | None = None,
    kept_areas: tuple[SourceArea, ...] = (),
) -> TextLayer | None:
    """Build the invisible text layer of one output page.

    Text drawn by form XObjects is carried like the page's own. Type 3 fonts are
    replaced by invisible stand-ins with the same metrics.

    Args:
        pdf_path (pathlib.Path): The source PDF.
        page_index (int): Zero-based page in that PDF the output was made from.
        transformation (ImageTransformation): Final transformation of the page;
            maps source pixels to output pixels relative to its resulting rect.
        source_dpi (Dpi): Resolution the source page was imported at.
        output_dpi (Dpi): Resolution of the output image.
        dewarped (bool): True when output was dewarped, which no affine matrix
            describes.
        dewarp (DewarpSpec | None): How the page was dewarped. A dewarped page
            has a text layer only when this is given.
        kept_areas (tuple[tuple[tuple[float, float], ...], ...]): As in
            ``TextGeometry``.

    Returns:
        scantailor.core.text_layer.TextLayer | None:
            The layer, or None when the page has no text or the
        mapping cannot be inverted.
    """
    geometry = TextGeometry.of(
        transformation,
        output_dpi,
        dewarped=dewarped,
        dewarp=dewarp,
        kept_areas=kept_areas,
    )
    return build_text_layers([geometry.job(pdf_path, page_index, source_dpi)])[0]


_worker_source: tuple[str, pikepdf.Pdf] | None = None


def _extract_in_worker(job: TextLayerJob) -> TextLayerData | None:
    """Extract one layer in a worker, keeping the source open between pages."""
    global _worker_source
    if _worker_source is None or _worker_source[0] != job.pdf_path:
        if _worker_source is not None:
            _worker_source[1].close()
        _worker_source = (job.pdf_path, pikepdf.open(job.pdf_path))
    return _extract_layer(_worker_source[1], job)


def build_text_layers(
    jobs: Sequence[TextLayerJob],
    *,
    executor: ProcessPoolExecutor | None = None,
    max_workers: int | None = None,
) -> list[TextLayer | None]:
    """Build the text layers of many pages, on a pool when one is given.

    Workers return the content and font references as plain data. The fonts are
    then copied from one open copy of each source PDF into one private PDF, so a
    font shared by many pages is one object rather than one per page.

    Args:
        jobs (Sequence[TextLayerJob]): One per output page.
        executor (concurrent.futures.ProcessPoolExecutor | None):
            A pool from ``spawn_pool``; the
            layers are built in this process when None.
        max_workers (int | None): Size of ``executor``.

    Returns:
        list[scantailor.core.text_layer.TextLayer | None]:
            One entry per job, None where a page has no layer.
    """
    sources: dict[str, pikepdf.Pdf] = {}

    def source_of(path: str) -> pikepdf.Pdf:
        if path not in sources:
            sources[path] = pikepdf.open(path)
        return sources[path]

    try:
        if executor is None:
            extracted = [_extract_layer(source_of(job.pdf_path), job) for job in jobs]
        else:
            extracted = map_pool_progress(
                _extract_in_worker, jobs, executor, max_workers
            )

        owner = pikepdf.Pdf.new()
        layers: list[TextLayer | None] = []
        for job, data in zip(jobs, extracted, strict=True):
            if data is None:
                layers.append(None)
            else:
                layers.append(_attach_layer(data, source_of(job.pdf_path), job, owner))
        return layers
    finally:
        for source in sources.values():
            source.close()
