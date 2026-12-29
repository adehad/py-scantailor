"""Picture masks and layer composition for mixed output.

Mixed output keeps the gray levels or colours of pictures and binarises the
rest. This module finds the picture regions, applies manual picture zones and
combines the two parts. It also holds the steps for colouring the ink and for
keeping the original background, which the generator applies in binary and
mixed output.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import reduce

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.core.debug_images import DebugImages
from scantailor.core.zones import (
    PictureLayer,
    PictureZoneProperties,
    Zone,
    ZoneCategory,
    ZoneSpline,
)
from scantailor.imageproc.color_segmenter import segment_colors
from scantailor.imageproc.filters import shift_levels, wiener_color_filter
from scantailor.imageproc.pictures import (
    estimate_picture_mask,
    find_picture_rectangles,
)
from scantailor.imageproc.posterizer import posterize
from scantailor.imageproc.row_bands import RowBand, map_row_strips

from .binarization import ColorSegmenterOptions
from .color_options import ColorCommonOptions, PosterizationOptions
from .picture_shape import PictureShape, PictureShapeOptions
from .raster import polygon_mask
from .render_params import RenderParams

_PURE_WHITE = 255
_COLOR_CHANNELS = 3
_RESERVE_BYTES_PER_PIXEL = 8
"""Bytes per pixel of a strip while pure black and white are sought.

They are the split channels, their extremes and the masks.
"""

_LAYERS_BYTES_PER_PIXEL = 6
"""Bytes per pixel of the masks a strip holds while the picture zones are applied."""


def detect_picture_mask(
    gray: NDArray[np.uint8],
    dpi: tuple[int, int],
    options: PictureShapeOptions,
    dbg: DebugImages | None = None,
) -> NDArray[np.bool_]:
    """Find free-form picture regions.

    Rectangular pictures are not part of the mask: they become auto picture
    zones (see :func:`find_auto_picture_zones`), which the user can edit.

    Args:
        gray (numpy.ndarray of numpy.uint8): 2-D gray page. Not modified.
        dpi (tuple[int, int]): Horizontal and vertical resolution of ``gray``.
        options (PictureShapeOptions): Detection mode and sensitivity.
        dbg (DebugImages | None): Receives the picture detector's steps.

    Returns:
        numpy.ndarray of numpy.bool: True where there is a picture; all False
            unless the shape is free.
    """
    if options.shape != PictureShape.FREE:
        return np.zeros(gray.shape, dtype=bool)
    return estimate_picture_mask(
        gray,
        dpi,
        higher_search_sensitivity=options.higher_search_sensitivity,
        dbg=dbg,
    )


def find_auto_picture_zones(
    gray: NDArray[np.uint8],
    dpi: tuple[int, int],
    options: PictureShapeOptions,
    dbg: DebugImages | None = None,
) -> list[Zone]:
    """Find rectangular pictures and return them as auto picture zones.

    Each zone adds its rectangle to the pictures, as a zone on the painter
    layer does.

    Args:
        gray (numpy.ndarray of numpy.uint8): 2-D gray page. Not modified.
        dpi (tuple[int, int]): Horizontal and vertical resolution of ``gray``.
        options (PictureShapeOptions): Sensitivity and search options; the
            shape is taken to be rectangular.
        dbg (DebugImages | None): Receives the picture detector's steps.

    Returns:
        list[Zone]: One zone per picture, in the pixel coordinates of ``gray``.
            The corners lie on the outermost picture pixels, which is what
            :func:`~scantailor.filters.output.raster.polygon_mask` fills.
    """
    mask = estimate_picture_mask(
        gray,
        dpi,
        higher_search_sensitivity=options.higher_search_sensitivity,
        dbg=dbg,
    )
    properties = PictureZoneProperties(
        layer=PictureLayer.PAINTER2, category=ZoneCategory.AUTO
    )
    return [
        Zone(
            spline=ZoneSpline(
                points=np.array(
                    [(left, top), (right, top), (right, bottom), (left, bottom)],
                    dtype=np.float64,
                )
            ),
            properties=properties,
        )
        for left, top, right, bottom in find_picture_rectangles(
            mask, options.sensitivity
        )
    ]


@dataclass(frozen=True)
class PictureLayers:
    """Union of the zones of each picture layer, as masks."""

    eraser1: NDArray[np.bool_]
    """Zones that return pixels to the binarised part first."""
    foreground: NDArray[np.bool_]
    """Zones that keep original colours only where there is ink."""
    background: NDArray[np.bool_]
    """Zones that keep original colours only where there is no ink."""
    painter: NDArray[np.bool_]
    """Zones that make pixels part of a picture."""
    eraser3: NDArray[np.bool_]
    """Zones that return pixels to the binarised part last."""

    def each_mask_through(
        self, change: Callable[[NDArray[np.bool_]], NDArray[np.bool_]]
    ) -> PictureLayers:
        """Return the layers with every mask changed.

        Args:
            change (Callable[[numpy.ndarray], numpy.ndarray]): Makes a new mask
                from one; called once for a mask that layers share.

        Returns:
            PictureLayers: The changed layers, sharing masks as these do.
        """
        masks = (
            self.eraser1,
            self.foreground,
            self.background,
            self.painter,
            self.eraser3,
        )
        changed: dict[int, NDArray[np.bool_]] = {}
        for mask in masks:
            if id(mask) not in changed:
                changed[id(mask)] = change(mask)
        return PictureLayers(*(changed[id(mask)] for mask in masks))


def rasterize_picture_zones(
    zones: Sequence[Zone],
    shape: tuple[int, int],
) -> PictureLayers:
    """Rasterise picture zones into one mask per layer.

    Args:
        zones (Sequence[Zone]): Zones in image coordinates. Fill zones, zones
            with fewer than three vertices and zones on the no-op layer do nothing.
        shape (tuple[int, int]): (height, width) of the image.

    Returns:
        PictureLayers: The layer masks.
    """
    # Most pages have a zone on no layer or on one, so the layers without one
    # share a mask instead of taking a byte per pixel each.
    no_zone = np.zeros(shape, dtype=bool)
    no_zone.flags.writeable = False
    masks = dict.fromkeys(
        (
            PictureLayer.ERASER1,
            PictureLayer.FOREGROUND,
            PictureLayer.BACKGROUND,
            PictureLayer.PAINTER2,
            PictureLayer.ERASER3,
        ),
        no_zone,
    )
    for zone in zones:
        properties = zone.properties
        if not isinstance(properties, PictureZoneProperties) or not zone.is_valid():
            continue
        if properties.layer in masks:
            in_zone = polygon_mask(shape, zone.spline.to_polygon())
            masks[properties.layer] = masks[properties.layer] | in_zone
    return PictureLayers(
        eraser1=masks[PictureLayer.ERASER1],
        foreground=masks[PictureLayer.FOREGROUND],
        background=masks[PictureLayer.BACKGROUND],
        painter=masks[PictureLayer.PAINTER2],
        eraser3=masks[PictureLayer.ERASER3],
    )


def apply_picture_layers(
    text_region: NDArray[np.bool_],
    ink: NDArray[np.bool_],
    layers: PictureLayers,
) -> NDArray[np.bool_]:
    """Apply manual picture zones to the text mask.

    The passes run in a fixed order. The foreground and background passes
    compare the mask with the ink (xnor and xor) so that inside such a zone the
    text region follows the ink or its complement.

    Args:
        text_region (numpy.ndarray of numpy.bool): True where output is binarised.
        ink (numpy.ndarray of numpy.bool): True where binarisation found ink.
        layers (PictureLayers): The zones by layer.

    Returns:
        numpy.ndarray of numpy.bool: New text region. No input is modified.
    """
    applied = np.empty_like(text_region)

    def apply(strip: RowBand) -> None:
        rows = strip.rows
        black = ink[rows]
        not_foreground = ~layers.foreground[rows]
        region = text_region[rows] | layers.eraser1[rows]

        region = ~(region ^ black) & not_foreground
        ink_without_foreground = black & not_foreground
        region = ~(region ^ black)

        region = (region ^ ink_without_foreground) & ~layers.background[rows]
        region = region ^ ink_without_foreground

        applied[rows] = (region & ~layers.painter[rows]) | layers.eraser3[rows]

    map_row_strips(applied.shape, _LAYERS_BYTES_PER_PIXEL, apply)
    return applied


def compose_mixed(
    layer: NDArray[np.uint8],
    text_region: NDArray[np.bool_],
    ink: NDArray[np.bool_],
) -> NDArray[np.uint8]:
    """Draw the binarised text over the picture layer.

    Args:
        layer (numpy.ndarray of numpy.uint8): 2-D gray or (H, W, 3|4) BGR(A) original
            content. Not modified.
        text_region (numpy.ndarray of numpy.bool): True where the output is binarised.
        ink (numpy.ndarray of numpy.bool): True where binarised pixels are black.

    Returns:
        numpy.ndarray of numpy.uint8:
            New image. Pixels in the text region are 0 or 255 in
            every colour channel; the rest keep ``layer`` except that pure black
            and white become 1 and 254.
    """
    result = _reserve_black_and_white(layer, ~text_region)
    _shift_colors(result, _PURE_WHITE, text_region & ~ink)
    _shift_colors(result, -_PURE_WHITE, text_region & ink)
    return result


def _reserve_black_and_white(
    image: NDArray[np.uint8],
    region: NDArray[np.bool_],
) -> NDArray[np.uint8]:
    """Copy an image, moving pure black and white inside a region to 1 and 254.

    That keeps pictures free of the two levels the text part uses.
    """
    result = image.copy()

    def reserve(strip: RowBand) -> None:
        # Alpha does not count.
        colors = cv2.split(image[strip.rows])[:_COLOR_CHANNELS]
        black = reduce(cv2.max, colors) == 0
        white = reduce(cv2.min, colors) == _PURE_WHITE
        for levels, found in ((1, black), (-1, white)):
            found &= region[strip.rows]
            if found.any():
                _shift_colors(result[strip.rows], levels, found)

    map_row_strips(image.shape, _RESERVE_BYTES_PER_PIXEL, reserve)
    return result


def _shift_colors(
    image: NDArray[np.uint8], levels: int, region: NDArray[np.bool_]
) -> None:
    """Add to the gray or colour levels inside a region, in place; alpha stays."""
    shift = levels if image.ndim == 2 else (levels, levels, levels, 0)
    shift_levels(image, shift, region)


def build_mixed_layer(
    original: NDArray[np.uint8],
    brightness: NDArray[np.uint8] | None,
    render: RenderParams,
    options: ColorCommonOptions,
) -> NDArray[np.uint8]:
    """Pick the picture layer of a mixed page.

    With binarisation on, the layer is the untouched original unless colour
    illumination normalisation is on. Only then does it get the Wiener colour
    filter, and it is the normalised page only when the binarisation also
    normalises illumination.

    =============  =============  ===============================
    colour norm    binarisation   layer
    =============  =============  ===============================
    off            any            original, no Wiener filter
    on             on             normalised, Wiener filtered
    on             off            original, Wiener filtered
    =============  =============  ===============================

    Without binarisation (colour foreground), the layer is the normalised page
    if ``render.normalize_illumination`` says so, otherwise the original, and
    is always Wiener filtered.

    Args:
        original (numpy.ndarray of numpy.uint8):
            Original page, gray or (H, W, 3|4) BGR(A).
        brightness (numpy.ndarray of numpy.uint8 | None): Gray of the page with
            illumination normalised; only read when the layer is that page.
        render (RenderParams): Flags of the page.
        options (ColorCommonOptions): Wiener filter settings.

    Returns:
        numpy.ndarray of numpy.uint8: ``original`` itself when text is binarised and
            the colours are not normalised, otherwise a new array.

    Raises:
        ValueError: If the layer must be normalised but ``brightness`` is None.
    """
    if render.need_binarization and not render.normalize_illumination_color:
        return original
    if not render.normalize_illumination:
        brightness = None
    elif brightness is None:
        msg = "normalized gray is required when illumination is normalised"
        raise ValueError(msg)
    return wiener_color_filter(
        original, options.wiener_window_size, options.wiener_coef, brightness
    )


def background_lightness(color: int | tuple[int, ...]) -> int:
    """Lightness of a colour on the 0 to 255 scale, the posterizer's white level.

    Args:
        color (int | tuple[int, ...]): A gray level, or BGR(A) levels.

    Returns:
        int: Mean of the largest and smallest colour channel, halves rounded up.
    """
    if isinstance(color, int):
        return color
    channels = color[:_COLOR_CHANNELS]
    return (max(channels) + min(channels) + 1) // 2


def colorize_ink(
    image: NDArray[np.uint8],
    ink: NDArray[np.bool_],
    dpi: tuple[int, int],
    segmenter: ColorSegmenterOptions,
    posterization: PosterizationOptions | None = None,
    background_color: int | tuple[int, ...] | None = None,
) -> NDArray[np.uint8]:
    """Colour the ink with the colours of the original and optionally posterise it.

    Args:
        image (numpy.ndarray of numpy.uint8): Original page, gray or (H, W, 3|4) BGR(A).
            Not modified.
        ink (numpy.ndarray of numpy.bool): True where binarisation found ink.
        dpi (tuple[int, int]): Horizontal and vertical resolution of ``image``.
        segmenter (ColorSegmenterOptions): Noise reduction and thresholds.
        posterization (PosterizationOptions | None): Posterise the result with
            these options when given and enabled.
        background_color (int | tuple[int, ...] | None): Page background, whose
            lightness is the white level when stretching colours before
            posterising; white when None.

    Returns:
        numpy.ndarray of numpy.uint8:
            Ink in colour on white paper, same shape as ``image``.
    """
    segmented = segment_colors(
        ink,
        image,
        dpi,
        segmenter.noise_reduction,
        (
            segmenter.red_threshold_adjustment,
            segmenter.green_threshold_adjustment,
            segmenter.blue_threshold_adjustment,
        ),
    )
    if posterization is None or not posterization.enabled:
        return segmented
    white_level = (
        _PURE_WHITE
        if background_color is None
        else background_lightness(background_color)
    )
    return posterize(
        segmented,
        posterization.level,
        normalize=posterization.normalization_enabled,
        force_black_and_white=posterization.force_black_and_white,
        normalize_white_level=white_level,
    )


def compose_mixed_colored(
    layer: NDArray[np.uint8],
    text_region: NDArray[np.bool_],
    colored_text: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    """Put coloured text, from :func:`colorize_ink`, over the picture layer.

    Args:
        layer (numpy.ndarray of numpy.uint8): Picture layer, gray or (H, W, 3|4) BGR(A).
            Not modified.
        text_region (numpy.ndarray of numpy.bool):
            True where the text replaces the layer.
        colored_text (numpy.ndarray of numpy.uint8):
            Text on white paper, same shape as ``layer``.

    Returns:
        numpy.ndarray of numpy.uint8: New image. Outside the text region pure black and
            white of the layer become 1 and 254.
    """
    result = _reserve_black_and_white(layer, ~text_region)
    in_text = text_region if result.ndim == 2 else text_region[..., None]
    np.copyto(result, colored_text, where=in_text)
    return result


def compose_over_original(
    layer: NDArray[np.uint8],
    ink: NDArray[np.bool_],
    colored_text: NDArray[np.uint8] | None = None,
) -> NDArray[np.uint8]:
    """Draw ink over the original page, which stays as the background.

    Args:
        layer (numpy.ndarray of numpy.uint8): Original page, gray or (H, W, 3|4) BGR(A).
            Not modified.
        ink (numpy.ndarray of numpy.bool): True where ink is drawn.
        colored_text (numpy.ndarray of numpy.uint8 | None):
            Ink colours from :func:`colorize_ink`;
            pure white pixels of it are not drawn. Ink is black when None.

    Returns:
        numpy.ndarray of numpy.uint8:
            New image. Pure black and white of the page become 1
            and 254 away from the ink, so only ink is exactly black.
    """
    result = layer.copy()
    if colored_text is None:
        drawn = ink
        source = np.zeros_like(layer)
    else:
        colors = (
            colored_text[..., :_COLOR_CHANNELS]
            if colored_text.ndim == 3
            else colored_text
        )
        is_color = colors != _PURE_WHITE
        drawn = ink & (is_color if is_color.ndim == 2 else is_color.any(axis=2))
        source = colored_text
    if result.ndim == 2:
        result[drawn] = source[drawn]
    else:
        result[drawn, :_COLOR_CHANNELS] = source[drawn, :_COLOR_CHANNELS]
    return _reserve_black_and_white(result, ~ink)
