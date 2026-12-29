"""Image loading, page enumeration and writing.

Ports ImageLoader, ImageMetadataLoader and TiffWriter.

Pixel conventions shared with the rest of the port:

* Grayscale and bilevel images are 2-D ``uint8`` arrays. Bilevel files load as
  0 (black) / 255 (white).
* Colour images are ``(H, W, 3)`` ``uint8`` arrays in BGR order, as cv2 expects.
* Deeper samples (16-bit) are scaled to 8-bit. Alpha channels are discarded
  on load; :func:`write_image` stores a ``(H, W, 4)`` BGRA array with its alpha.

A missing or unusable DPI is reported as the null :class:`~scantailor.core.models.Dpi`
(0, 0), exactly as the C++ metadata loaders do; callers decide how to prompt for a
fallback using :meth:`~scantailor.core.project.ImageMetadata.is_dpi_ok`.
"""

import io
import math
import os
import struct
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, BinaryIO, Final, NamedTuple

import cv2
import numpy as np
from loguru import logger
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from scantailor.core.g4_tiff import save_g4_tiff
from scantailor.core.models import Dpi, ImageId
from scantailor.core.project import ImageMetadata
from scantailor.core.settings import TiffCompression, TiffCompressions
from scantailor.imageproc.posterizer import to_indexed

MAX_IMAGE_PIXELS: Final = 500_000_000
"""Pixels of an image above which Pillow warns; above twice as many it refuses.

Scans routinely exceed Pillow's default decompression-bomb threshold of about 89
megapixels.
"""

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

_MAX_SAMPLE_16: Final = 65535
_TIFF_SUFFIXES: Final = frozenset({".tif", ".tiff"})
_MAX_PALETTE_COLOURS: Final = 256
_TAG_X_RESOLUTION: Final = 282
_TAG_Y_RESOLUTION: Final = 283
_TAG_RESOLUTION_UNIT: Final = 296
_TAG_ORIENTATION: Final = 274
_TIFF_MAGIC: Final = 42
_BIGTIFF_MAGIC: Final = 43
_TIFF_TYPE_SHORT: Final = 3
_RESUNIT_INCH: Final = 2
_RESUNIT_CENTIMETER: Final = 3
_CM_PER_INCH: Final = 2.54
_JFIF_UNIT_INCH: Final = 1
_JFIF_UNIT_CENTIMETER: Final = 2
_PILLOW_COMPRESSION: Final = {
    TiffCompression.NONE: "raw",
    TiffCompression.LZW: "tiff_lzw",
    TiffCompression.DEFLATE: "tiff_adobe_deflate",
    TiffCompression.JPEG: "jpeg",
    TiffCompression.CCITT_FAX4: "group4",
}
"""Pillow's names for the libtiff methods.

Adobe deflate is libtiff's COMPRESSION_DEFLATE (8); the older zip variant has another
tag value.
"""

_default_compressions: ContextVar[TiffCompressions] = ContextVar(
    "tiff_compressions", default=TiffCompressions()
)


class ImageLoadError(Exception):
    """The file exists but cannot be decoded (corrupt, truncated or bad page)."""


class UnsupportedImageFormatError(ImageLoadError):
    """The file is not in a format the loader recognises."""


def _round_half_up(value: float) -> int:
    return int(value + 0.5)


def _dpi_value(raw: Any, scale: float = 1.0) -> int:
    """Round a resolution to whole dots per inch; 0 when it is not a usable number.

    TIFF stores resolutions as rationals, and a zero denominator converts to
    nan or infinity.
    """
    try:
        value = float(raw) * scale
    except TypeError, ValueError, ZeroDivisionError:
        return 0
    if not math.isfinite(value) or value <= 0:
        return 0
    return _round_half_up(value)


def _dpi_from_pair(horizontal: int, vertical: int) -> Dpi:
    """Return the resolution, or the null one if either direction is unknown."""
    if horizontal <= 0 or vertical <= 0:
        return Dpi()
    return Dpi(horizontal=horizontal, vertical=vertical)


def _dpi_from_tiff_tags(image: Image.Image) -> Dpi:
    tags = getattr(image, "tag_v2", None)
    if tags is None:
        return Dpi()
    x_res = tags.get(_TAG_X_RESOLUTION)
    y_res = tags.get(_TAG_Y_RESOLUTION)
    if x_res is None or y_res is None:
        return Dpi()
    unit = tags.get(_TAG_RESOLUTION_UNIT, _RESUNIT_INCH)
    if unit == _RESUNIT_INCH:
        scale = 1.0
    elif unit == _RESUNIT_CENTIMETER:
        scale = _CM_PER_INCH
    else:
        return Dpi()
    return _dpi_from_pair(_dpi_value(x_res, scale), _dpi_value(y_res, scale))


def _dpi_from_jfif(image: Image.Image) -> Dpi:
    # Pillow also reports EXIF resolution as "dpi"; only the JFIF density counts.
    density = image.info.get("jfif_density")
    unit = image.info.get("jfif_unit", 0)
    if not density or unit not in (_JFIF_UNIT_INCH, _JFIF_UNIT_CENTIMETER):
        return Dpi()
    scale = _CM_PER_INCH if unit == _JFIF_UNIT_CENTIMETER else 1.0
    return _dpi_from_pair(_dpi_value(density[0], scale), _dpi_value(density[1], scale))


def _dpi_of(image: Image.Image) -> Dpi:
    if image.format == "TIFF":
        return _dpi_from_tiff_tags(image)
    if image.format == "JPEG":
        return _dpi_from_jfif(image)
    dpi = image.info.get("dpi")
    if not dpi:
        return Dpi()
    return _dpi_from_pair(*(_dpi_value(v) for v in dpi[:2]))


def _transverse(pixels: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Mirror pixels across their anti-diagonal, holding one new copy."""
    turned = cv2.transpose(pixels)
    return np.asarray(cv2.flip(turned, -1, dst=turned), dtype=np.uint8)


_ORIENTATION_TURN: Final[dict[int, Callable[[NDArray[np.uint8]], NDArray]]] = {
    2: lambda pixels: cv2.flip(pixels, 1),
    3: lambda pixels: cv2.rotate(pixels, cv2.ROTATE_180),
    4: lambda pixels: cv2.flip(pixels, 0),
    5: cv2.transpose,
    6: lambda pixels: cv2.rotate(pixels, cv2.ROTATE_90_CLOCKWISE),
    7: _transverse,
    8: lambda pixels: cv2.rotate(pixels, cv2.ROTATE_90_COUNTERCLOCKWISE),
}
"""The turn that makes the stored pixels upright, by EXIF orientation value."""

_AXIS_SWAPPING_ORIENTATIONS: Final = frozenset({5, 6, 7, 8})


_ORIENTATIONS_ATTRIBUTE: Final = "_scantailor_orientations"
"""Name of the attribute that holds the orientation of each frame.

It is set on an opened image when the scan of its file found them.
"""

_PILLOW_BYTES_PER_PIXEL: Final = 4
"""Most bytes Pillow holds a pixel in, which is what it takes for RGB."""

_CONVERTED_STRIP_BYTES: Final = 1 << 20
"""Bytes of Pillow's pixels in one strip, which is converted at a time."""

_TIFF_MAX_IFDS: Final = 1_000_000
_PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"
_PNG_TEXT_CHUNKS: Final = frozenset({b"tEXt", b"zTXt", b"iTXt"})
_PNG_CRC_SIZE: Final = 4
_PNG_ORIENTATION_KEYWORDS: Final = frozenset(
    {b"exif", b"Raw profile type exif", b"XML:com.adobe.xmp", b"xmp"}
)
"""Keywords of the PNG texts Pillow looks for an orientation in."""


class _OrientationMaskedFile(io.RawIOBase):
    """Read-only view of a TIFF that shows every orientation tag as 1.

    Pillow applies TIFF orientation itself, but inconsistently: compressed
    files come out upright, uncompressed ones with a 90 degree orientation come
    out scrambled, and the reported size depends on the code path. Masking the
    tag makes every path return the stored pixels so that one transpose here
    covers every format. Wrap it in ``io.BufferedReader`` to hand to Pillow.
    """

    def __init__(self, file: BinaryIO, patches: dict[int, bytes]) -> None:
        super().__init__()
        self._file = file
        self._patches = patches

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        start = self._file.tell()
        count = self._file.readinto(buffer)  # pyrefly: ignore[missing-attribute]
        for offset, replacement in self._patches.items():
            for index, value in enumerate(replacement):
                position = offset + index - start
                if 0 <= position < count:
                    buffer[position] = value
        return count

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._file.seek(offset, whence)

    def tell(self) -> int:
        return self._file.tell()


def _scan_tiff_orientations(file: BinaryIO) -> tuple[list[int], dict[int, bytes]]:
    """Find the orientation of every IFD of a TIFF without decoding it.

    Returns:
        tuple[list[int], dict[int, bytes]]: The orientation of each IFD in file
            order (1 where the tag is absent or unusable), and the byte
            replacements that turn every orientation other than 1 into 1.
            Both are empty for a file that is not a well-formed TIFF.
    """
    header = file.read(16)
    endian = {b"II": "<", b"MM": ">"}.get(header[:2])
    if endian is None:
        return [], {}
    magic = struct.unpack(endian + "H", header[2:4])[0]
    if magic == _TIFF_MAGIC:
        first_ifd = struct.unpack(endian + "I", header[4:8])[0]
        count_format, entry_size, value_offset, link_format = "H", 12, 8, "I"
    elif magic == _BIGTIFF_MAGIC and len(header) == 16:
        first_ifd = struct.unpack(endian + "Q", header[8:16])[0]
        count_format, entry_size, value_offset, link_format = "Q", 20, 12, "Q"
    else:
        return [], {}
    count_size = struct.calcsize(count_format)
    link_size = struct.calcsize(link_format)
    orientations: list[int] = []
    patches: dict[int, bytes] = {}
    visited: set[int] = set()
    ifd = first_ifd
    try:
        while ifd and ifd not in visited and len(visited) < _TIFF_MAX_IFDS:
            visited.add(ifd)
            file.seek(ifd)
            (count,) = struct.unpack(endian + count_format, file.read(count_size))
            table = file.read(entry_size * count)
            (ifd,) = struct.unpack(endian + link_format, file.read(link_size))
            orientation = 1
            for index in range(count):
                entry = table[index * entry_size : (index + 1) * entry_size]
                tag, kind = struct.unpack(endian + "HH", entry[:4])
                if tag != _TAG_ORIENTATION or kind != _TIFF_TYPE_SHORT:
                    continue
                (value,) = struct.unpack(
                    endian + "H", entry[value_offset : value_offset + 2]
                )
                if 1 < value <= 8:
                    orientation = value
                    entry_start = (
                        file.tell() - link_size - len(table) + index * entry_size
                    )
                    patches[entry_start + value_offset] = struct.pack(endian + "H", 1)
            orientations.append(orientation)
    except struct.error, OSError, ValueError:
        return [], {}
    return orientations, patches


def _is_png_without_orientation(file: BinaryIO) -> bool:
    """Tell whether a file is a PNG with no chunk that can hold an orientation.

    Such a chunk may follow the pixels, so Pillow decodes a PNG before it
    answers that there is no EXIF. Only chunk headers and text keywords are
    read here.
    """
    if file.read(len(_PNG_SIGNATURE)) != _PNG_SIGNATURE:
        return False
    longest_keyword = max(map(len, _PNG_ORIENTATION_KEYWORDS))
    while len(header := file.read(8)) == 8:
        length, kind = struct.unpack(">I4s", header)
        if kind == b"eXIf":
            return False
        data_start = file.tell()
        if kind in _PNG_TEXT_CHUNKS:
            keyword = file.read(min(length, longest_keyword + 1)).split(b"\0")[0]
            if keyword in _PNG_ORIENTATION_KEYWORDS:
                return False
        file.seek(data_start + length + _PNG_CRC_SIZE)
    return True


def _exif_orientation(image: Image.Image) -> int:
    """Return the EXIF orientation (1 to 8) of the current frame; 1 if unusable."""
    orientations = getattr(image, _ORIENTATIONS_ATTRIBUTE, None)
    if orientations is not None:
        frame = getattr(image, "tell", lambda: 0)()
        return orientations[frame] if frame < len(orientations) else 1
    try:
        value = image.getexif().get(_TAG_ORIENTATION, 1)
    except OSError, SyntaxError, ValueError, TypeError:
        return 1
    return value if isinstance(value, int) and 1 <= value <= 8 else 1


def _upright(pixels: NDArray[np.uint8], orientation: int) -> NDArray[np.uint8]:
    """Return decoded pixels with an EXIF orientation applied to them.

    Args:
        pixels (NDArray[np.uint8]): The page as stored, ``(H, W)`` or
            ``(H, W, 3)``. Only read.
        orientation (int): EXIF orientation, 1 to 8.

    Returns:
        NDArray[np.uint8]: ``pixels`` itself for orientation 1, else a new
            array with the page upright.
    """
    turn = _ORIENTATION_TURN.get(orientation)
    return pixels if turn is None else np.asarray(turn(pixels), dtype=np.uint8)


def _metadata_of(image: Image.Image) -> ImageMetadata:
    width, height = image.size
    dpi = _dpi_of(image)
    if _exif_orientation(image) in _AXIS_SWAPPING_ORIENTATIONS:
        width, height = height, width
        dpi = Dpi(horizontal=dpi.vertical, vertical=dpi.horizontal)
    return ImageMetadata(width=width, height=height, dpi=dpi)


@contextmanager
def _open(path: Path) -> Iterator[Image.Image]:
    """Open an image with its pixels as stored, leaving EXIF orientation alone.

    Yields:
        Image.Image: The image, which closes on leaving the context.
    """
    try:
        file = path.open("rb")
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ImageLoadError(f"Cannot read image {path}: {exc}") from exc
    with file:
        orientations, patches = _scan_tiff_orientations(file)
        file.seek(0)
        if _is_png_without_orientation(file):
            orientations = [1]
        file.seek(0)
        source: BinaryIO = file
        if patches:
            source = io.BufferedReader(_OrientationMaskedFile(file, patches))
        try:
            image = Image.open(source)
        except UnidentifiedImageError as exc:
            raise UnsupportedImageFormatError(
                f"Unrecognised image format: {path}"
            ) from exc
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            raise ImageLoadError(f"Cannot read image {path}: {exc}") from exc
        if image.format in ("TIFF", "PNG") and orientations:
            setattr(image, _ORIENTATIONS_ATTRIBUTE, orientations)
        with image:
            yield image


_DAMAGED_FILE_ERRORS: Final = (OSError, SyntaxError, EOFError, ValueError, TypeError)
"""What Pillow raises on a damaged file, besides ``DecompressionBombError``.

A truncated TIFF directory surfaces as a :class:`TypeError`.
"""


def _frame_count(image: Image.Image, path: Path) -> int:
    """Count the frames of an opened image.

    Raises:
        ImageLoadError: If a frame's header is damaged.
    """
    try:
        return getattr(image, "n_frames", 1)
    except _DAMAGED_FILE_ERRORS as exc:
        raise ImageLoadError(f"Cannot read the pages of {path}: {exc}") from exc


def _seek_frame(image: Image.Image, frame: int) -> None:
    """Make ``frame`` the current one, in its own mode.

    Pillow walks every frame to count them and keeps the palette of the last
    one that had any, which it would then put on a frame without one.
    """
    image.seek(frame)
    if image.mode not in ("P", "PA"):
        image.palette = None


def _select_page(image: Image.Image, path: Path, zero_based_page: int) -> None:
    frames = _frame_count(image, path)
    if image.format != "TIFF" and zero_based_page != 0:
        raise ImageLoadError(f"{path}: only TIFF files support multiple pages")
    if not 0 <= zero_based_page < frames:
        raise ImageLoadError(
            f"{path}: page {zero_based_page + 1} out of range (1..{frames})"
        )
    _seek_frame(image, zero_based_page)


class PageSource(NamedTuple):
    """One page of an image file, as its headers describe it."""

    image_id: ImageId
    """File and page; multi-page TIFFs have 1-based page numbers and any other file is
    page 0.
    """
    metadata: ImageMetadata
    """Size and resolution of the page, upright."""
    decoding_bytes: float
    """Most a process takes while :func:`load_image` decodes the page at full size,
    besides what it held before.
    """


def list_page_sources(path: Path) -> list[PageSource]:
    """List the pages of an image file from one reading of its headers.

    Args:
        path (Path): Image file to inspect.

    Returns:
        list[PageSource]: One entry per page, in file order.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        UnsupportedImageFormatError: If the format is not recognised.
        ImageLoadError: If the headers are damaged.
    """
    path = Path(path)
    with _open(path) as image:
        frames = _frame_count(image, path)
        pages: list[PageSource] = []
        for index in range(max(frames, 1)):
            try:
                image.seek(index)
                metadata = _metadata_of(image)
                decoding = _decoding_bytes(image, path)
            except _DAMAGED_FILE_ERRORS as exc:
                raise ImageLoadError(
                    f"Cannot read page {index + 1} of {path}: {exc}"
                ) from exc
            page = index + 1 if frames > 1 else 0
            pages.append(
                PageSource(ImageId(file_path=path, page=page), metadata, decoding)
            )
        return pages


def list_image_pages(path: Path) -> list[tuple[ImageId, ImageMetadata]]:
    """List the pages of an image file with metadata, without decoding pixels.

    Multi-page TIFFs yield 1-based page numbers; every other file yields a
    single entry with page 0 (the :class:`~scantailor.core.models.ImageId` convention
    for single-page files).

    Args:
        path (Path): Image file to inspect.

    Returns:
        list[tuple[ImageId, ImageMetadata]]: One entry per page, in file order.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        UnsupportedImageFormatError: If the format is not recognised.
        ImageLoadError: If the headers are damaged.
    """
    return [(page.image_id, page.metadata) for page in list_page_sources(path)]


_DECODING_BYTES_PER_PIXEL: Final = 9.25
"""Most a process takes while :func:`load_image` decodes a page, per pixel of the page.

Read off resident memory on Windows and Linux for colour pages: Pillow's own four bytes
and the three of the pixels made from them. On top comes what the decoder holds of the
file; see :func:`_compressed_bytes_held`.
"""

_PROGRESSIVE_JPEG_BYTES_PER_SAMPLE: Final = 1.25
"""Bytes per sample that decoding a progressive JPEG takes.

libjpeg holds the coefficients until the last scan of the file.
"""

_JPEG_2000_BYTES_PER_SAMPLE: Final = 4.5
"""Bytes per sample that decoding a JPEG 2000 page takes.

OpenJPEG decodes every sample into a 32-bit number.
"""

_WEBP_DECODING_BYTES_PER_PIXEL: Final = 18.5
"""Bytes per pixel that decoding a WebP page takes.

libwebp decodes a lossless page into 32-bit pixels and hands Pillow a copy.
"""

_JPEG_FORMATS: Final = frozenset({"JPEG", "MPO"})
_FORMATS_READ_WHOLE: Final = frozenset({"WEBP", "JPEG2000"})
"""Formats whose decoders are handed the whole file."""

_TAG_STRIP_BYTE_COUNTS: Final = 279
_TAG_TILE_BYTE_COUNTS: Final = 325


def _decoding_bytes(image: Image.Image, path: Path) -> float:
    """Most a process takes to decode the current page of an opened image."""
    width, height = image.size
    samples = len(image.getbands())
    per_pixel = _DECODING_BYTES_PER_PIXEL
    if image.format == "JPEG2000":
        per_pixel += _JPEG_2000_BYTES_PER_SAMPLE * samples
    elif image.format == "WEBP":
        per_pixel = _WEBP_DECODING_BYTES_PER_PIXEL
    elif image.format in _JPEG_FORMATS and image.info.get("progression"):
        per_pixel += _PROGRESSIVE_JPEG_BYTES_PER_SAMPLE * samples
    return per_pixel * width * height + _compressed_bytes_held(image, path)


def _compressed_bytes_held(image: Image.Image, path: Path) -> int:
    """Bytes of the file its decoder holds at once for the current page.

    libwebp and OpenJPEG are handed the whole file. libtiff holds one strip or
    tile of a compressed TIFF as it is stored; Pillow reads an uncompressed
    one itself, a row at a time. A file cannot hold more than its size.
    """
    file_size = path.stat().st_size
    if image.format in _FORMATS_READ_WHOLE:
        return file_size
    tags = getattr(image, "tag_v2", None)
    if image.format != "TIFF" or tags is None or image.info.get("compression") == "raw":
        return 0
    counts = [
        count
        for tag in (_TAG_STRIP_BYTE_COUNTS, _TAG_TILE_BYTE_COUNTS)
        if isinstance(listed := tags.get(tag), tuple)
        for count in listed
        if isinstance(count, int)
    ]
    return min(max(counts, default=0), file_size)


def _has_gray_palette(image: Image.Image) -> bool:
    palette = image.getpalette()
    if palette is None:
        return False
    entries = np.asarray(palette, dtype=np.uint8)
    entries = entries[: len(entries) // 3 * 3].reshape(-1, 3)
    return bool(
        np.all(entries[:, 0] == entries[:, 1])
        and np.all(entries[:, 1] == entries[:, 2])
    )


def _strips(image: Image.Image) -> Iterator[tuple[int, Image.Image]]:
    """Yield a decoded image as strips of rows, each with its top row.

    Pillow keeps its own copy of the pixels, four bytes each in colour, and
    hands them out as a second one. Asking for a strip at a time leaves that
    second copy a strip tall.
    """
    width, height = image.size
    rows = max(1, _CONVERTED_STRIP_BYTES // (_PILLOW_BYTES_PER_PIXEL * width))
    for top in range(0, height, rows):
        yield top, image.crop((0, top, width, min(height, top + rows)))


def _float_range(image: Image.Image) -> tuple[float, float]:
    """Return the samples that a floating-point page maps to black and to white.

    Samples within 0 to 1 map 0 to black and 1 to white, as they do on a page
    with no finite sample. Any other range is stretched from its lowest to its
    highest finite sample, since such a file carries no scale of its own.
    """
    low, high = np.inf, -np.inf
    for _, strip in _strips(image):
        samples = np.asarray(strip, dtype=np.float32)
        finite = np.isfinite(samples)
        low = min(low, float(samples.min(where=finite, initial=np.inf)))
        high = max(high, float(samples.max(where=finite, initial=-np.inf)))
    if not low <= high or (0.0 <= low and high <= 1.0):
        return 0.0, 1.0
    return low, high


def _float_to_gray(
    samples: NDArray[np.float32], low: float, high: float
) -> NDArray[np.uint8]:
    """Scale floating-point grey samples to 8 bits.

    NaN counts as the lowest sample, infinities as the ends of the range.

    Args:
        samples (NDArray[np.float32]): 2-D grey samples, overwritten.
        low (float): Sample that becomes black; see :func:`_float_range`.
        high (float): Sample that becomes white.

    Returns:
        NDArray[np.uint8]: The samples, 2-D.
    """
    np.nan_to_num(samples, copy=False, nan=low, posinf=high, neginf=low)
    if high <= low:
        return np.zeros(samples.shape, dtype=np.uint8)
    # Scaling before the shift keeps a range near the float32 limits finite.
    scale = 255.0 / (high - low)
    samples *= scale
    samples -= low * scale
    np.rint(samples, out=samples)
    np.clip(samples, 0, 255, out=samples)
    return samples.astype(np.uint8)


def _to_array(image: Image.Image) -> NDArray[np.uint8]:
    """Convert a decoded image to gray or BGR pixels, a strip of rows at a time.

    Besides Pillow's copy of the page, only the result and one strip are held.
    """
    float_range = _float_range(image) if image.mode == "F" else None
    gray_palette = image.mode in ("P", "PA") and _has_gray_palette(image)
    pixels: NDArray[np.uint8] | None = None
    for top, strip in _strips(image):
        if float_range is None:
            converted = _strip_to_array(strip, gray_palette)
        else:
            samples = np.array(strip, dtype=np.float32)
            converted = _float_to_gray(samples, *float_range)
        if pixels is None:
            pixels = np.empty((image.height, *converted.shape[1:]), dtype=np.uint8)
        pixels[top : top + len(converted)] = converted
    assert pixels is not None
    return pixels


def _strip_to_array(image: Image.Image, gray_palette: bool) -> NDArray[np.uint8]:
    """Convert a few rows of an image to gray or BGR pixels.

    Args:
        image (Image.Image): Rows of the page, in any mode but ``F``.
        gray_palette (bool): Whether the page has a palette of grays only.

    Returns:
        NDArray[np.uint8]: ``(rows, W)`` gray or ``(rows, W, 3)`` BGR.
    """
    mode = image.mode
    if mode in ("I;16", "I;16L", "I;16B", "I"):
        # Mode I is signed 32-bit; negative samples would wrap as unsigned.
        samples = np.clip(np.asarray(image), 0, _MAX_SAMPLE_16).astype(np.uint32)
        samples *= 255
        samples += 32767
        samples //= _MAX_SAMPLE_16
        return samples.astype(np.uint8)  # npd: ok 65535 * 255 needs 32 bits
    if mode in ("1", "L", "LA") or gray_palette:
        return np.asarray(image.convert("L"), dtype=np.uint8)
    rgb = image if mode == "RGB" else image.convert("RGB")
    # Pillow copies whole rows of RGBX but packs BGR a pixel at a time.
    rgbx = np.frombuffer(rgb.tobytes("raw", "RGBX"), dtype=np.uint8)
    return np.asarray(
        cv2.cvtColor(rgbx.reshape(rgb.height, rgb.width, 4), cv2.COLOR_RGBA2BGR),
        dtype=np.uint8,
    )


def _select_and_describe(
    image: Image.Image, path: Path, image_id: ImageId, dpi: Dpi | None
) -> ImageMetadata:
    """Go to a page of an opened file and return its metadata, at ``dpi`` if given."""
    _select_page(image, path, image_id.zero_based_page())
    metadata = _metadata_of(image)
    if dpi is not None and not dpi.is_null():
        metadata = metadata.model_copy(update={"dpi": dpi})
    return metadata


def read_image_metadata(image_id: ImageId, dpi: Dpi | None = None) -> ImageMetadata:
    """Read the metadata :func:`load_image` returns, without decoding pixels.

    Damage past the header goes unnoticed.

    Args:
        image_id (ImageId): File and page, as for :func:`load_image`.
        dpi (Dpi | None): As for :func:`load_image`.

    Returns:
        ImageMetadata: Size and DPI of the full-size upright image.

    Raises:
        FileNotFoundError: If the file does not exist.
        UnsupportedImageFormatError: If the format is not recognised.
        ImageLoadError: If the file cannot be opened or the page does not exist.
    """
    path = Path(image_id.file_path)
    with _open(path) as image:
        return _select_and_describe(image, path, image_id, dpi)


def load_image(
    image_id: ImageId,
    dpi: Dpi | None = None,
    min_dpi: float | None = None,
    unknown_dpi: float = 300.0,
) -> tuple[NDArray[np.uint8], ImageMetadata]:
    """Decode one page of an image file, upright according to its EXIF orientation.

    A 90 or 270 degree orientation swaps the width and height, and the
    horizontal and vertical DPI, of the stored image.

    With ``min_dpi`` the pixels come shrunk by the largest whole factor that
    keeps at least ``min_dpi`` on both axes. A JPEG is decoded straight at a
    half, a quarter or an eighth of its size, the largest such step within
    the factor, which spares decoding the rest; any other image is decoded in
    full and then averaged down by the factor.

    Args:
        image_id (ImageId): File and page; ``page`` is 1-based for multi-page
            TIFFs and 0 (or 1) for single-page files.
        dpi (Dpi | None): Resolution that replaces the one in the file; ignored
            when None or null. Given for the upright image.
        min_dpi (float | None): Least resolution the pixels must keep; None
            decodes in full.
        unknown_dpi (float): Resolution ``min_dpi`` is measured against when
            neither ``dpi`` nor the file gives one.

    Returns:
        tuple[NDArray[np.uint8], ImageMetadata]: Pixels as ``(H, W)`` gray
            (including bilevel as 0/255) or ``(H, W, 3)`` BGR ``uint8``, and the
            size and DPI of the full-size image. DPI is null when the file
            carries none.

    Raises:
        FileNotFoundError: If the file does not exist.
        UnsupportedImageFormatError: If the format is not recognised.
        ImageLoadError: If the file is corrupt or the page does not exist.
    """
    path = Path(image_id.file_path)
    with _open(path) as image:
        try:
            metadata = _select_and_describe(image, path, image_id, dpi)
            factor = shrink_factor(metadata.dpi, min_dpi, unknown_dpi)
            drafted = _draft(image, factor)
            image.load()
            orientation = _exif_orientation(image)
            pixels = _to_array(image)
        except (*_DAMAGED_FILE_ERRORS, Image.DecompressionBombError) as exc:
            raise ImageLoadError(f"Cannot decode {path}: {exc}") from exc
    # Pillow's copy lives as long as the image does, and turning the page makes
    # another.
    del image
    pixels = shrink_decoded(_upright(pixels, orientation), factor // drafted)
    logger.debug(
        "Loaded {} page {}: {}x{} as {}x{}",
        path,
        image_id.page,
        metadata.width,
        metadata.height,
        pixels.shape[1],
        pixels.shape[0],
    )
    return pixels, metadata


def decode_written_page(data: bytes) -> NDArray[np.uint8] | None:
    """Decode a TIFF from :func:`write_image` that holds the exact pixels written.

    The decoder overlooks some damage, above all in CCITT G4 and uncompressed
    files, so the caller must know by other means that the file is as it was
    written.

    Args:
        data (bytes): The file's contents.

    Returns:
        NDArray[np.uint8] | None: ``(H, W)`` gray or ``(H, W, 3)`` BGR pixels, or
            None when they cannot be decoded or JPEG has altered its pixels.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.info.get("compression") == "jpeg":
                return None
            return _to_array(image)
    except (*_DAMAGED_FILE_ERRORS, Image.DecompressionBombError):
        return None


def shrink_factor(dpi: Dpi, min_dpi: float | None, unknown_dpi: float) -> int:
    """Return the largest whole factor that leaves at least ``min_dpi`` on both axes.

    Args:
        dpi (Dpi): Resolution of the image; null when unknown.
        min_dpi (float | None): Least resolution to keep; None keeps the size.
        unknown_dpi (float): Resolution assumed when ``dpi`` is null.

    Returns:
        int: The factor :func:`load_image` shrinks by, 1 for none.
    """
    if min_dpi is None:
        return 1
    finest = unknown_dpi if dpi.is_null() else min(dpi.horizontal, dpi.vertical)
    return max(1, math.floor(finest / min_dpi))


def _draft(image: Image.Image, factor: int) -> int:
    """Have a JPEG decode at the largest of 1/2, 1/4 and 1/8 within ``factor``.

    Returns:
        int: The factor the decoder shrinks by; 1 for other formats.
    """
    if image.format != "JPEG" or factor < 2:
        return 1
    step = 1 << min(3, factor.bit_length() - 1)
    width, height = image.size
    # Pillow takes the largest of 8, 4, 2 and 1 that is at most the requested
    # size divided into the image's with floor division, so a rounded-up size
    # would lose a step on an odd width or height.
    image.draft(image.mode, (max(1, width // step), max(1, height // step)))
    return round(width / image.size[0])


def decodes_shrunk(image_id: ImageId) -> bool:
    """Tell whether :func:`load_image` shrinks this file in the decoder, not after it.

    Only the header is read. A JPEG decodes straight at a power-of-two
    fraction of its size; every other format is decoded in full first, so its
    shrunk pixels are :func:`shrink_decoded` of the full decode.

    Args:
        image_id (ImageId): File and page.

    Returns:
        bool: True for a JPEG.

    Raises:
        FileNotFoundError: If the file does not exist.
        UnsupportedImageFormatError: If the format is not recognised.
    """
    with _open(Path(image_id.file_path)) as image:
        return image.format == "JPEG"


def shrink_decoded(pixels: NDArray[np.uint8], factor: int) -> NDArray[np.uint8]:
    """Average decoded pixels down by a whole factor, as :func:`load_image` does.

    Every pixel of the result averages a whole ``factor`` by ``factor`` block.
    A side that does not divide by the factor rounds up, as a JPEG decoder
    rounds it, and its last block repeats the last row or column. Taking the
    result to cover exactly the full-size image is then off by less than one
    shrunk pixel, at the right and bottom edge of ``pixels``.

    Args:
        pixels (NDArray[np.uint8]): ``(H, W)`` or ``(H, W, 3)`` pixels; only read.
        factor (int): Whole factor to shrink by. One beyond the shorter side is
            cut to that side, or a file with an absurd DPI would have its last
            block padded to gigabytes.

    Returns:
        NDArray[np.uint8]: New pixels, or ``pixels`` itself for a factor of 1.
    """
    height, width = pixels.shape[:2]
    factor = min(factor, height, width)
    if factor <= 1:
        return pixels
    rows, columns = height // factor, width // factor
    whole = pixels[: rows * factor, : columns * factor]
    if whole.shape == pixels.shape:
        return _average_blocks(pixels, factor)
    shrunk = np.empty(
        (-(-height // factor), -(-width // factor), *pixels.shape[2:]), dtype=np.uint8
    )
    shrunk[:rows, :columns] = _average_blocks(whole, factor)
    if columns < shrunk.shape[1]:
        right = _pad_to_blocks(pixels[:, columns * factor :], factor)
        shrunk[:, columns:] = _average_blocks(right, factor)
    if rows < shrunk.shape[0]:
        bottom = _pad_to_blocks(pixels[rows * factor :], factor)
        shrunk[rows:] = _average_blocks(bottom, factor)
    return shrunk


def _pad_to_blocks(strip: NDArray[np.uint8], factor: int) -> NDArray[np.uint8]:
    """Repeat the last row and column until both sides divide by ``factor``."""
    height, width = strip.shape[:2]
    return np.asarray(
        cv2.copyMakeBorder(
            strip, 0, -height % factor, 0, -width % factor, cv2.BORDER_REPLICATE
        ),
        dtype=np.uint8,
    )


def _average_blocks(pixels: NDArray[np.uint8], factor: int) -> NDArray[np.uint8]:
    """Average each ``factor`` by ``factor`` block; both sides must divide by it."""
    height, width = pixels.shape[:2]
    size = (width // factor, height // factor)
    # OpenCV sums whole blocks only when both sides divide evenly. Any other
    # size weighs every pixel, at 15 times the instructions or more.
    averaged = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
    return np.asarray(averaged, dtype=np.uint8).reshape(
        size[1], size[0], *pixels.shape[2:]
    )


@contextmanager
def tiff_compressions_in_use(compressions: TiffCompressions) -> Iterator[None]:
    """Make :func:`write_image` calls inside the block default to these methods.

    For callers that write through helpers which do not take a compression
    argument. The choice is local to the current thread or task.

    Args:
        compressions (TiffCompressions): The methods to use.

    Yields:
        None: Control, with the choice in effect.
    """
    token = _default_compressions.set(compressions)
    try:
        yield
    finally:
        _default_compressions.reset(token)


def _colour_image(bgr: NDArray[np.uint8], *, palette: bool) -> Image.Image:
    """Make the Pillow image a BGR page is written from.

    With ``palette``, a page of at most 256 colours, such as posterized output,
    becomes a palette image, and one whose colours are all grey becomes a grey
    image, as C++ writes an indexed QImage. Otherwise it stays 24-bit RGB.

    Args:
        bgr (NDArray[np.uint8]): (H, W, 3) BGR page. Not modified.
        palette (bool): Whether a palette image may be written; libtiff's JPEG
            codec takes no palette images.

    Returns:
        Image.Image: A mode ``P``, ``L`` or ``RGB`` image of the same pixels.
    """
    indexed = to_indexed(bgr, _MAX_PALETTE_COLOURS) if palette else None
    if indexed is None:
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mode="RGB")
    colours, indices = indexed
    if np.all(colours == colours[:, :1]):
        return Image.fromarray(np.ascontiguousarray(bgr[..., 0]), mode="L")
    image = Image.fromarray(indices, mode="P")
    image.putpalette(colours.tobytes())
    return image


@contextmanager
def _replacing(path: Path) -> Iterator[Path]:
    """Yield a temporary name beside ``path``, renamed to ``path`` on success."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_packed_page(
    path: Path, packed: NDArray[np.uint8], width: int, dpi: Dpi | None = None
) -> None:
    """Write a black and white page held as bits to a CCITT G4 TIFF.

    An earlier file at ``path`` survives a failure, as with :func:`write_image`.
    :func:`~scantailor.core.g4_tiff.save_g4_tiff` defines the rows it takes and the
    errors it raises.

    Args:
        path (Path): Destination.
        packed (NDArray[np.uint8]): Packed rows, a set bit being black.
        width (int): Page width in pixels.
        dpi (Dpi | None): Resolution tags to store.
    """
    with _replacing(Path(path)) as temporary, temporary.open("w+b") as file:
        save_g4_tiff(file, packed, width, dpi)


def write_image(
    path: Path,
    pixels: NDArray,
    dpi: Dpi | None = None,
    compressions: TiffCompressions | None = None,
) -> None:
    """Write an image as TIFF or PNG, chosen by file suffix.

    ``bool`` arrays are bilevel with ``True`` meaning black (the C++ BinaryImage
    convention); TIFF output uses the black-and-white method, CCITT G4 unless
    chosen otherwise. ``uint8`` arrays are gray ``(H, W)`` or BGR ``(H, W, 3)``
    and use the colour method, LZW unless chosen otherwise. Like C++, grey images
    follow the colour method. A BGR TIFF of at most 256 colours is written as a
    palette image, or as grey when every colour is grey, unless the colour method
    is JPEG. ``(H, W, 4)`` ``uint8`` arrays are BGRA and keep
    their alpha as an extra sample, as C++ does for images with an alpha channel.
    16-bit RGB is not written, since C++ writes none either; reduce it to 8 bits.

    The file is written under a temporary name beside ``path`` and renamed into
    place, so a failure leaves any earlier file at ``path`` untouched.

    Args:
        path (Path): Destination; suffix must be .tif, .tiff or .png.
        pixels (NDArray): ``bool`` or ``uint8`` array as described above. Not
            modified.
        dpi (Dpi | None): Resolution tags to store; omitted when None or null.
        compressions (TiffCompressions | None): TIFF methods; the ones set by
            :func:`tiff_compressions_in_use`, else the defaults, when None. PNG ignores
            them.

    Raises:
        ValueError: On unsupported suffix, dtype or shape.
        OSError: If the file cannot be written.
        RuntimeError: If libtiff cannot write a G4 page, on a full disk for example.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    is_tiff = suffix in _TIFF_SUFFIXES
    if not is_tiff and suffix != ".png":
        raise ValueError(f"Unsupported output format: {suffix!r}")

    if pixels.size == 0:
        raise ValueError("Cannot write an empty image")

    chosen = compressions or _default_compressions.get()
    if pixels.dtype == np.bool_ and pixels.ndim == 2:
        if is_tiff and chosen.bw == TiffCompression.CCITT_FAX4:
            packed = np.packbits(pixels, axis=1)
            write_packed_page(path, packed, pixels.shape[1], dpi)
            return
        image = Image.fromarray(~pixels)
        compression = _PILLOW_COMPRESSION[chosen.bw]
    elif pixels.dtype == np.uint8 and pixels.ndim == 2:
        image = Image.fromarray(pixels, mode="L")
        compression = _PILLOW_COMPRESSION[chosen.color]
    elif pixels.dtype == np.uint8 and pixels.ndim == 3 and pixels.shape[2] == 3:
        image = _colour_image(
            pixels, palette=is_tiff and chosen.color != TiffCompression.JPEG
        )
        compression = _PILLOW_COMPRESSION[chosen.color]
    elif pixels.dtype == np.uint8 and pixels.ndim == 3 and pixels.shape[2] == 4:
        rgba = cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGBA)
        image = Image.fromarray(rgba, mode="RGBA")
        compression = _PILLOW_COMPRESSION[chosen.color]
        if compression == _PILLOW_COMPRESSION[TiffCompression.JPEG]:
            # libtiff's JPEG codec has no place for an alpha sample.
            compression = _PILLOW_COMPRESSION[TiffCompression.DEFLATE]
    elif pixels.dtype == np.uint16 and pixels.ndim == 3:
        raise ValueError(
            "16-bit colour images cannot be written; convert them to 8 bits first"
        )
    else:
        raise ValueError(f"Unsupported array dtype={pixels.dtype} shape={pixels.shape}")

    options: dict = {}
    if dpi is not None and not dpi.is_null():
        options["dpi"] = (dpi.horizontal, dpi.vertical)
    if is_tiff:
        options["compression"] = compression
    with _replacing(path) as temporary:
        image.save(temporary, format="TIFF" if is_tiff else "PNG", **options)
