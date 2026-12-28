"""Text carried over from a source PDF lands where the picture moved it to."""

from pathlib import Path

import numpy as np
import pikepdf
import pymupdf
import pypdfium2 as pdfium
import pytest

from scantailor.core.models import Dpi, OrthogonalRotation
from scantailor.core.text_geometry import TextGeometry
from scantailor.core.text_layer import TextLayer, build_text_layer, build_text_layers
from scantailor.core.transformation import ImageTransformation

PAGE_WIDTH_PT = 200
PAGE_HEIGHT_PT = 300
SOURCE_DPI = Dpi.uniform(144)
OUTPUT_DPI = Dpi.uniform(300)
TEXT = "HELLO"


def _write_source_pdf(
    path: Path,
    *,
    rotate: int = 0,
    preamble: str = "",
    cropbox: tuple[float, float, float, float] | None = None,
) -> None:
    pdf = pikepdf.Pdf.new()
    font = pdf.make_indirect(
        pikepdf.Dictionary(
            Type=pikepdf.Name.Font,
            Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica,
        )
    )
    page = pdf.add_blank_page(page_size=(PAGE_WIDTH_PT, PAGE_HEIGHT_PT))
    page.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
    stream = (
        f"{preamble} BT /F1 24 Tf 1 Tr 40 200 Td ({TEXT}) Tj ET "
        "0 0 1 rg 10 10 30 30 re f"
    )
    page.Contents = pdf.make_stream(stream.encode())
    if rotate:
        page.Rotate = rotate
    if cropbox is not None:
        page.CropBox = list(cropbox)
    pdf.save(path)


def _first_char_box(pdf_path: Path) -> tuple[float, float, float, float]:
    """Return (left, bottom, right, top) in points of the first glyph on page 0."""
    document = pdfium.PdfDocument(str(pdf_path))
    try:
        textpage = document[0].get_textpage()
        assert textpage.get_text_range().startswith(TEXT)
        return textpage.get_charbox(0)
    finally:
        document.close()


def _output_pdf(path: Path, layer: TextLayer, width_pt: float, height_pt: float):
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(width_pt, height_pt))
    fonts = pikepdf.Dictionary()
    for name, font in layer.resources["/Font"].items():
        fonts[name] = pdf.copy_foreign(font)
    page.Resources = pikepdf.Dictionary(Font=fonts)
    page.Contents = pdf.make_stream(layer.content)
    pdf.save(path)


def _transformation(width_px: int = 400, height_px: int = 600) -> ImageTransformation:
    """Rotate 90 degrees, crop, deskew by 7 degrees and scale to 300 dpi."""
    xform = ImageTransformation.from_size(width_px, height_px, SOURCE_DPI)
    xform.set_pre_rotation(OrthogonalRotation(degrees=90))
    right, bottom = height_px - 20, width_px - 20
    xform.set_pre_crop_area(
        np.array(
            [[20, 10], [right, 10], [right, bottom], [20, bottom]], dtype=np.float64
        )
    )
    xform.set_post_rotation(7.0)
    xform.post_scale_to_dpi(OUTPUT_DPI)
    return xform


def _box_centre(box: tuple[float, float, float, float]) -> np.ndarray:
    left, bottom, right, top = box
    return np.array([(left + right) / 2, (bottom + top) / 2])


@pytest.mark.parametrize("rotate", [0, 90])
def test_text_lands_where_the_transformation_moves_the_picture(tmp_path, rotate):
    source = tmp_path / "source.pdf"
    _write_source_pdf(source, rotate=rotate)
    xform = _transformation(*((600, 400) if rotate == 90 else (400, 600)))

    layer = build_text_layer(source, 0, xform, SOURCE_DPI, OUTPUT_DPI)
    assert layer is not None

    rect = xform.resulting_rect
    width_pt = rect.width * 72 / OUTPUT_DPI.horizontal
    height_pt = rect.height * 72 / OUTPUT_DPI.vertical
    output = tmp_path / "output.pdf"
    _output_pdf(output, layer, width_pt, height_pt)

    source_centre = _box_centre(_first_char_box(source))
    if rotate == 90:
        # pdfium reports boxes in unrotated user space; a clockwise page turn
        # puts user y on the horizontal axis of the rendered pixels.
        px_x, px_y = source_centre[1] * 2, source_centre[0] * 2
    else:
        px_x, px_y = source_centre[0] * 2, (PAGE_HEIGHT_PT - source_centre[1]) * 2
    out_x, out_y = xform.transform_point(px_x, px_y)
    expected_px = np.array([out_x - rect.x, out_y - rect.y])

    centre_pt = _box_centre(_first_char_box(output))
    actual_px = np.array(
        [
            centre_pt[0] * OUTPUT_DPI.horizontal / 72,
            (height_pt - centre_pt[1]) * OUTPUT_DPI.vertical / 72,
        ]
    )
    # The glyph box of a rotated string is its axis-aligned bound, so allow a
    # few output pixels (about 0.3 mm at 300 dpi) of slack.
    assert actual_px == pytest.approx(expected_px, abs=8)


def test_identity_mapping_at_equal_dpi_keeps_the_source_glyph_box(tmp_path):
    source = tmp_path / "source.pdf"
    _write_source_pdf(source)
    xform = ImageTransformation.from_size(400, 600, SOURCE_DPI)

    layer = build_text_layer(source, 0, xform, SOURCE_DPI, SOURCE_DPI)
    assert layer is not None
    output = tmp_path / "output.pdf"
    _output_pdf(output, layer, PAGE_WIDTH_PT, PAGE_HEIGHT_PT)

    assert _first_char_box(output) == pytest.approx(_first_char_box(source), abs=0.05)


def test_text_inside_a_scaled_graphics_state_is_mapped_through_it(tmp_path):
    source = tmp_path / "source.pdf"
    _write_source_pdf(source, preamble="q 0.5 0 0 0.5 20 30 cm")
    xform = ImageTransformation.from_size(400, 600, SOURCE_DPI)

    layer = build_text_layer(source, 0, xform, SOURCE_DPI, SOURCE_DPI)
    assert layer is not None
    output = tmp_path / "output.pdf"
    _output_pdf(output, layer, PAGE_WIDTH_PT, PAGE_HEIGHT_PT)

    assert _first_char_box(output) == pytest.approx(_first_char_box(source), abs=0.05)


def test_a_tiny_graphics_state_scale_keeps_its_precision(tmp_path):
    source = tmp_path / "source.pdf"
    _write_source_pdf(source)
    scaled = pikepdf.open(source, allow_overwriting_input=True)
    scaled.pages[0].Contents = scaled.make_stream(
        b"q 0.0001 0 0 0.0001 0 0 cm BT /F1 240000 Tf 400000 2000000 Td (HELLO) Tj ET Q"
    )
    scaled.save(source)
    scaled.close()
    xform = ImageTransformation.from_size(400, 600, SOURCE_DPI)

    layer = build_text_layer(source, 0, xform, SOURCE_DPI, SOURCE_DPI)
    assert layer is not None
    output = tmp_path / "output.pdf"
    _output_pdf(output, layer, PAGE_WIDTH_PT, PAGE_HEIGHT_PT)

    assert _first_char_box(output) == pytest.approx(_first_char_box(source), abs=0.05)


def test_a_text_block_that_shows_nothing_gives_no_text_layer(tmp_path):
    source = tmp_path / "source.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(PAGE_WIDTH_PT, PAGE_HEIGHT_PT))
    page.Contents = pdf.make_stream(b"BT 40 200 Td ET")
    pdf.save(source)
    xform = ImageTransformation.from_size(400, 600, SOURCE_DPI)

    assert build_text_layer(source, 0, xform, SOURCE_DPI, SOURCE_DPI) is None


def test_a_cropbox_offsets_the_text_like_the_rendered_page(tmp_path):
    source = tmp_path / "source.pdf"
    _write_source_pdf(source, cropbox=(20, 30, 180, 270))
    xform = ImageTransformation.from_size(320, 480, SOURCE_DPI)

    layer = build_text_layer(source, 0, xform, SOURCE_DPI, SOURCE_DPI)
    assert layer is not None
    output = tmp_path / "output.pdf"
    _output_pdf(output, layer, 160, 240)

    left, bottom, right, top = _first_char_box(source)
    assert _first_char_box(output) == pytest.approx(
        (left - 20, bottom - 30, right - 20, top - 30), abs=0.05
    )


def test_every_text_block_is_forced_to_the_invisible_render_mode(tmp_path):
    source = tmp_path / "source.pdf"
    _write_source_pdf(source)
    xform = ImageTransformation.from_size(400, 600, SOURCE_DPI)

    layer = build_text_layer(source, 0, xform, SOURCE_DPI, SOURCE_DPI)

    assert layer is not None
    modes = [
        str(item.operands[0])
        for item in _instructions(layer)
        if str(item.operator) == "Tr"
    ]
    assert modes == ["3"]


def _instructions(layer: TextLayer) -> list:
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(PAGE_WIDTH_PT, PAGE_HEIGHT_PT))
    page.Contents = pdf.make_stream(layer.content)
    return [
        item
        for item in pikepdf.parse_content_stream(page)
        if not isinstance(item, pikepdf.ContentStreamInlineImage)
    ]


def test_the_non_text_drawing_of_the_source_is_not_carried_over(tmp_path):
    source = tmp_path / "source.pdf"
    _write_source_pdf(source)
    xform = ImageTransformation.from_size(400, 600, SOURCE_DPI)

    layer = build_text_layer(source, 0, xform, SOURCE_DPI, SOURCE_DPI)

    assert layer is not None
    operators = {str(item.operator) for item in _instructions(layer)}
    assert {"re", "f", "rg"}.isdisjoint(operators)


def test_the_referenced_fonts_are_copied(tmp_path):
    source = tmp_path / "source.pdf"
    _write_source_pdf(source)
    xform = ImageTransformation.from_size(400, 600, SOURCE_DPI)

    layer = build_text_layer(source, 0, xform, SOURCE_DPI, SOURCE_DPI)

    assert layer is not None
    fonts = layer.resources["/Font"]
    assert list(fonts.keys()) == ["/F1"]
    assert str(fonts["/F1"].BaseFont) == "/Helvetica"


def test_a_dewarped_page_has_no_text_layer(tmp_path):
    source = tmp_path / "source.pdf"
    _write_source_pdf(source)
    xform = ImageTransformation.from_size(400, 600, SOURCE_DPI)

    assert (
        build_text_layer(source, 0, xform, SOURCE_DPI, OUTPUT_DPI, dewarped=True)
        is None
    )


def test_a_page_without_text_has_no_text_layer(tmp_path):
    source = tmp_path / "blank.pdf"
    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page(page_size=(PAGE_WIDTH_PT, PAGE_HEIGHT_PT))
    pdf.save(source)
    xform = ImageTransformation.from_size(400, 600, SOURCE_DPI)

    assert build_text_layer(source, 0, xform, SOURCE_DPI, OUTPUT_DPI) is None


def test_a_cropped_source_page_maps_text_relative_to_its_crop_box(tmp_path):
    source = tmp_path / "cropped.pdf"
    _write_source_pdf(source)
    with pikepdf.open(source, allow_overwriting_input=True) as pdf:
        pdf.pages[0].CropBox = [30, 100, 190, 290]
        pdf.save(source)
    document = pdfium.PdfDocument(str(source))
    try:
        crop_width_pt, crop_height_pt = document[0].get_size()
    finally:
        document.close()
    xform = ImageTransformation.from_size(
        round(crop_width_pt * 2), round(crop_height_pt * 2), SOURCE_DPI
    )

    layer = build_text_layer(source, 0, xform, SOURCE_DPI, SOURCE_DPI)

    assert layer is not None
    output = tmp_path / "output.pdf"
    _output_pdf(output, layer, crop_width_pt, crop_height_pt)
    left, bottom, _, _ = _first_char_box(source)
    out_left, out_bottom, _, _ = _first_char_box(output)
    assert (out_left, out_bottom) == pytest.approx((left - 30, bottom - 100), abs=0.5)


WHOLE_PAGE = ImageTransformation.from_size(400, 600, SOURCE_DPI)
# In source pixels, the part of the page above y = 200 points.
TOP_THIRD = ((0.0, 0.0), (400.0, 0.0), (400.0, 200.0), (0.0, 200.0))


def _draw(path: Path, content: bytes, to_unicode: bytes | None = None) -> Path:
    """Replace what the page written by ``_write_source_pdf`` draws.

    Args:
        path (pathlib.Path): Where to write the PDF.
        content (bytes): The page's operators; its font is F1.
        to_unicode (bytes | None): ToUnicode table of a second font, F2.

    Returns:
        pathlib.Path: The file.
    """
    _write_source_pdf(path)
    with pikepdf.open(path, allow_overwriting_input=True) as pdf:
        page = pdf.pages[0]
        page.Contents = pdf.make_stream(content)
        if to_unicode is not None:
            font = pikepdf.Dictionary(page.Resources.Font.F1)
            font.ToUnicode = pdf.make_stream(to_unicode)
            page.Resources.Font.F2 = font
        pdf.save(path)
    return path


def _ink_box(path: Path) -> tuple[tuple[float, float], ...]:
    with pdfium.PdfDocument(path) as document:
        gray = document[0].render(scale=SOURCE_DPI.horizontal / 72).to_numpy()[..., 0]
    ys, xs = np.nonzero(gray < 128)
    left, top, right, bottom = xs.min(), ys.min(), xs.max() + 1.0, ys.max() + 1.0
    return ((left, top), (right, top), (right, bottom), (left, bottom))


def _text(path: Path) -> str:
    with pdfium.PdfDocument(path) as document:
        return document[0].get_textpage().get_text_range()


def test_geometry_stored_without_kept_areas_drops_a_cropped_word_and_keeps_the_rest(
    tmp_path,
):
    source = _draw(
        tmp_path / "source.pdf",
        b"BT /F1 24 Tf 40 250 Td (HELLO) Tj 0 -150 Td (GONE) Tj ET",
    )
    cropped = ImageTransformation.from_size(400, 600, SOURCE_DPI)
    cropped.set_post_crop_area(np.array(TOP_THIRD))
    output = tmp_path / "output.pdf"

    # As stored by a version that did not say what Output painted over.
    stored = TextGeometry.of(cropped, SOURCE_DPI).model_dump(mode="json")
    del stored["kept_areas"]
    job = TextGeometry.model_validate(stored).job(source, 0, SOURCE_DPI)
    (layer,) = build_text_layers([job])

    assert layer is not None
    _output_pdf(output, layer, PAGE_WIDTH_PT, 100)
    assert _text(output) == TEXT
    left, _, right, _ = _first_char_box(source)
    out_left, out_bottom, out_right, out_top = _first_char_box(output)
    assert out_left - 3 < left < right < out_right + 3
    assert out_bottom < 250 - 200 < out_top


@pytest.mark.parametrize(
    ("shown", "text"),
    [
        (b"BT /F1 12 Tf 0 1 -1 0 100 220 Tm (up the side) Tj ET", "up the side"),
        (b"BT /F2 12 Tf 40 250 Td (xay) Tj ET", "x\U0001d400y"),
        # A narrow page of equal lines, which pdfium can take for vertical writing.
        (
            b"BT /F1 12 Tf 14 TL 40 270 Td (Same words) Tj T* (Same words) Tj ET",
            "Same words\r\nSame words",
        ),
        (
            b"BT /F1 8 Tf 8.8 TL 20 280 Td (one two) Tj T* (three) Tj T* (four) Tj ET "
            b"BT /F1 8 Tf 8.8 TL 110 280 Td (five six) Tj T* (seven) Tj T* (ate) Tj ET",
            "one two\r\nthree\r\nfour\r\nfive six\r\nseven\r\nate",
        ),
        (
            b"BT /F1 12 Tf 40 280 Td (We) Tj 21 0 Td (are) Tj ET "
            b"BT /F1 12 Tf 40 260 Td (A) Tj 11.5 0 Td (bird) Tj ET",
            "We are\r\nA bird",
        ),
    ],
    ids=[
        "sideways",
        "beyond the basic plane",
        "equal lines",
        "tight columns",
        "gaps without a space character",
    ],
)
def test_text_that_stays_on_a_cropped_page_still_reads_as_the_source(
    tmp_path, shown, text
):
    to_unicode = (
        b"1 begincodespacerange <00> <FF> endcodespacerange 3 beginbfchar "
        b"<61> <D835DC00> <78> <0078> <79> <0079> endbfchar"
    )
    gone = b" BT /F1 12 Tf 40 50 Td (GONE) Tj ET"
    source = _draw(tmp_path / "source.pdf", shown + gone, to_unicode)

    layer = build_text_layer(
        source, 0, WHOLE_PAGE, SOURCE_DPI, SOURCE_DPI, kept_areas=(TOP_THIRD,)
    )

    assert layer is not None
    _output_pdf(tmp_path / "output.pdf", layer, PAGE_WIDTH_PT, PAGE_HEIGHT_PT)
    assert _text(tmp_path / "output.pdf") == text
    with pymupdf.open(tmp_path / "output.pdf") as document:
        assert document[0].get_text().split() == text.split()


def test_poppler_finds_the_real_size_of_a_generated_font(tmp_path):
    source = _draw(
        tmp_path / "source.pdf",
        b"BT /F1 12 Tf 40 250 Td (iW) Tj 0 -200 Td (GONE) Tj ET",
    )

    layer = build_text_layer(
        source, 0, WHOLE_PAGE, SOURCE_DPI, SOURCE_DPI, kept_areas=(TOP_THIRD,)
    )

    assert layer is not None
    (font,) = layer.resources["/Font"].values()
    width, vertical_scale = float(font.Widths[0]), float(font.FontMatrix[3])
    assert width * float(font.FontMatrix[0]) == pytest.approx(1)
    # TextPage::updateFont in Poppler: half an em is its generic glyph width.
    assert width * vertical_scale / 0.5 == pytest.approx(1)


def test_a_page_that_output_left_blank_has_no_text_layer(tmp_path):
    source = _draw(tmp_path / "source.pdf", b"BT /F1 12 Tf 40 250 Td (GONE) Tj ET")

    assert (
        build_text_layer(
            source, 0, WHOLE_PAGE, SOURCE_DPI, SOURCE_DPI, kept_areas=((),)
        )
        is None
    )


def test_low_and_high_marks_on_the_edge_of_the_content_are_kept(tmp_path):
    shown = b"BT /F1 24 Tf 40 270 Td (_____) Tj 0 -30 Td (* * *) Tj ET"
    content = _ink_box(_draw(tmp_path / "shown.pdf", shown))
    gone = b" BT /F1 24 Tf 40 50 Td (GONE) Tj ET"
    source = _draw(tmp_path / "source.pdf", shown + gone)

    layer = build_text_layer(
        source, 0, WHOLE_PAGE, SOURCE_DPI, SOURCE_DPI, kept_areas=(content,)
    )

    assert layer is not None
    _output_pdf(tmp_path / "output.pdf", layer, PAGE_WIDTH_PT, PAGE_HEIGHT_PT)
    assert _text(tmp_path / "output.pdf") == "_____\r\n* * *"


def test_kept_areas_match_a_rotated_source_page_with_an_offset_crop_box(tmp_path):
    kept = b"BT /F1 20 Tf 50 230 Td (KEEP) Tj ET"
    gone = b" BT /F1 20 Tf 90 90 Td (GONE) Tj ET"
    paths = tmp_path / "kept.pdf", tmp_path / "source.pdf"
    for path, content in zip(paths, (kept, kept + gone), strict=True):
        _draw(path, content)
        with pikepdf.open(path, allow_overwriting_input=True) as pdf:
            pdf.pages[0].Rotate = 90
            pdf.pages[0].CropBox = [30, 50, 180, 290]
            pdf.save(path)
    turned = ImageTransformation.from_size(480, 300, SOURCE_DPI)

    layer = build_text_layer(
        paths[1], 0, turned, SOURCE_DPI, SOURCE_DPI, kept_areas=(_ink_box(paths[0]),)
    )

    assert layer is not None
    _output_pdf(tmp_path / "output.pdf", layer, 240, 150)
    assert _text(tmp_path / "output.pdf") == "KEEP"


@pytest.mark.parametrize("unseen", [b"( ) Tj", b"/F2 24 Tf (z) Tj"])
def test_an_unseen_character_outside_the_content_does_not_replace_the_source_fonts(
    tmp_path, unseen
):
    zero_width_space = (
        b"1 begincodespacerange <00> <FF> endcodespacerange "
        b"1 beginbfchar <7A> <200B> endbfchar"
    )
    shown = b"BT /F1 24 Tf 40 250 Td (HELLO) Tj " + unseen + b" ET"
    source = _draw(tmp_path / "source.pdf", shown, zero_width_space)
    end_of_word = 2 * _word_end(source)
    content = ((0.0, 0.0), (end_of_word, 0.0), (end_of_word, 200.0), (0.0, 200.0))

    layer = build_text_layer(
        source, 0, WHOLE_PAGE, SOURCE_DPI, SOURCE_DPI, kept_areas=(content,)
    )

    assert layer is not None
    assert "/F1" in layer.resources["/Font"]


def _word_end(path: Path) -> float:
    with pdfium.PdfDocument(path) as document:
        return document[0].get_textpage().get_charbox(len(TEXT) - 1)[2]


def test_text_outside_the_source_crop_box_is_not_carried(tmp_path):
    source = tmp_path / "source.pdf"
    _write_source_pdf(source, cropbox=(0, 0, 200, 190))
    # The output page reaches above the scan, to where the word would be.
    xform = ImageTransformation.from_size(400, 380, SOURCE_DPI)
    xform.set_post_crop_area(
        np.array([[0, -200], [400, -200], [400, 380], [0, 380]], dtype=np.float64)
    )

    assert build_text_layer(source, 0, xform, SOURCE_DPI, SOURCE_DPI) is None
