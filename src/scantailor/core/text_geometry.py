"""How output pages relate to their source pages, for placing text.

Importing this module loads no PDF library.
"""

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from scantailor.core.dewarp_spec import DewarpSpec
from scantailor.core.models import Dpi, OrthogonalDegrees
from scantailor.core.transformation import ImageTransformation

SourceArea = tuple[tuple[float, float], ...]
"""A polygon in source image pixels."""


class TextGeometry(BaseModel):
    """How an output page relates to its source page, as storable plain data.

    This is everything a text layer needs beyond the source PDF itself, so it can
    be saved with a project and still map text after the pipeline has not run in
    the current session.

    Source pixels here are those of the image as Fix Orientation turned it.
    """

    model_config = ConfigDict(frozen=True)

    matrix: tuple[float, ...]
    """The 3x3 source-pixel to output-pixel matrix of the page's transformation,
    row-major.
    """
    rect_x: float
    """Left edge of the transformation's resulting rect."""
    rect_y: float
    """Top edge of the transformation's resulting rect."""
    rect_width: float
    """Width of the transformation's resulting rect, which is the output width."""
    rect_height: float
    """Height of the transformation's resulting rect, which is the output height."""
    output_dpi: tuple[float, float]
    """Horizontal and vertical resolution of the output image."""
    dewarped: bool = False
    """True when the output was dewarped."""
    dewarp: DewarpSpec | None = None
    """How the output was dewarped; a dewarped page has text only when given."""
    kept_areas: tuple[SourceArea, ...] = ()
    """The output shows the source only inside all of these; empty when that is not
    known.
    """
    rotation: OrthogonalDegrees = 0
    """Clockwise turn Fix Orientation gave the image, in degrees."""

    @classmethod
    def of(
        cls,
        transformation: ImageTransformation,
        output_dpi: Dpi,
        *,
        dewarped: bool = False,
        dewarp: DewarpSpec | None = None,
        kept_areas: tuple[SourceArea, ...] = (),
        rotation: OrthogonalDegrees = 0,
    ) -> TextGeometry:
        """Capture the geometry of a page from its final transformation."""
        rect = transformation.resulting_rect
        return cls(
            matrix=tuple(float(v) for v in transformation.transform.ravel()),
            rect_x=float(rect.x),
            rect_y=float(rect.y),
            rect_width=float(rect.width),
            rect_height=float(rect.height),
            output_dpi=(output_dpi.horizontal, output_dpi.vertical),
            dewarped=dewarped,
            dewarp=dewarp,
            kept_areas=kept_areas,
            rotation=rotation,
        )

    def job(self, pdf_path: Path, page_index: int, source_dpi: Dpi) -> TextLayerJob:
        """Describe the text layer of source page ``page_index`` of ``pdf_path``."""
        return TextLayerJob(
            pdf_path=str(pdf_path),
            page_index=page_index,
            matrix=self.matrix,
            rect_x=self.rect_x,
            rect_y=self.rect_y,
            rect_width=self.rect_width,
            rect_height=self.rect_height,
            source_dpi=(source_dpi.horizontal, source_dpi.vertical),
            output_dpi=self.output_dpi,
            dewarped=self.dewarped,
            dewarp=self.dewarp,
            kept_areas=self.kept_areas,
            rotation=self.rotation,
        )


@dataclass(frozen=True)
class TextLayerJob:
    """Plain-data description of one output page's text layer, safe to pickle."""

    pdf_path: str
    """The source PDF."""
    page_index: int
    """Zero-based page in the source PDF."""
    matrix: tuple[float, ...]
    """The 3x3 source-pixel to output-pixel matrix of the page's transformation,
    row-major.
    """
    rect_x: float
    """Left edge of the transformation's resulting rect."""
    rect_y: float
    """Top edge of the transformation's resulting rect."""
    rect_width: float
    """Width of the transformation's resulting rect, which is the output width."""
    rect_height: float
    """Height of the transformation's resulting rect, which is the output height."""
    source_dpi: tuple[float, float]
    """Horizontal and vertical resolution the source page was imported at, before any
    turn.
    """
    output_dpi: tuple[float, float]
    """Horizontal and vertical resolution of the output image."""
    dewarped: bool = False
    """True when the output was dewarped."""
    dewarp: DewarpSpec | None = None
    """How the output was dewarped; without it a dewarped page gets no text layer."""
    kept_areas: tuple[SourceArea, ...] = ()
    """As in :class:`TextGeometry`."""
    rotation: OrthogonalDegrees = 0
    """As in :class:`TextGeometry`."""
