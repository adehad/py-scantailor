"""How output pages relate to their source pages, for placing text.

Importing this module loads no PDF library.
"""

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from scantailor.core.dewarp_spec import DewarpSpec
from scantailor.core.models import Dpi
from scantailor.core.transformation import ImageTransformation


class TextGeometry(BaseModel):
    """How an output page relates to its source page, as storable plain data.

    This is everything a text layer needs beyond the source PDF itself, so it can
    be saved with a project and still map text after the pipeline has not run in
    the current session.

    Attributes:
        matrix: The 3x3 source-pixel to output-pixel matrix of the page's
            transformation, row-major.
        rect_x: Left edge of the transformation's resulting rect.
        rect_y: Top edge of that rect.
        rect_width: Width of that rect, which is the output width.
        rect_height: Height of that rect, which is the output height.
        output_dpi: Horizontal and vertical resolution of the output image.
        dewarped: True when the output was dewarped.
        dewarp: How it was dewarped; a dewarped page has text only when given.
    """

    model_config = ConfigDict(frozen=True)

    matrix: tuple[float, ...]
    rect_x: float
    rect_y: float
    rect_width: float
    rect_height: float
    output_dpi: tuple[float, float]
    dewarped: bool = False
    dewarp: DewarpSpec | None = None

    @classmethod
    def of(
        cls,
        transformation: ImageTransformation,
        output_dpi: Dpi,
        *,
        dewarped: bool = False,
        dewarp: DewarpSpec | None = None,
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
        )

    def job(self, pdf_path: Path, page_index: int, source_dpi: Dpi) -> TextLayerJob:
        """Describe the text layer of source page ``page_index`` of ``pdf_path``."""
        return TextLayerJob(
            pdf_path=str(pdf_path),
            page_index=page_index,
            matrix=self.matrix,
            rect_x=self.rect_x,
            rect_y=self.rect_y,
            rect_height=self.rect_height,
            source_dpi=(source_dpi.horizontal, source_dpi.vertical),
            output_dpi=self.output_dpi,
            dewarped=self.dewarped,
            dewarp=self.dewarp,
            rect_width=self.rect_width,
        )


@dataclass(frozen=True)
class TextLayerJob:
    """Plain-data description of one output page's text layer, safe to pickle.

    Attributes:
        pdf_path (str): The source PDF.
        page_index (int): Zero-based page in that PDF.
        matrix (tuple[float, ...]): The 3x3 source-pixel to output-pixel matrix
            of the page's transformation, row-major.
        rect_x (float): Left edge of the transformation's resulting rect.
        rect_y (float): Top edge of the transformation's resulting rect.
        rect_height (float): Height of that rect, which is the output height.
        source_dpi (tuple[float, float]): Horizontal and vertical resolution the
            source page was imported at.
        output_dpi (tuple[float, float]): Horizontal and vertical resolution of
            the output image.
        dewarped (bool): True when the output was dewarped.
        dewarp (DewarpSpec | None): How it was dewarped; without it a dewarped
            page gets no text layer.
        rect_width (float): Width of the resulting rect, which is the output width.
    """

    pdf_path: str
    page_index: int
    matrix: tuple[float, ...]
    rect_x: float
    rect_y: float
    rect_height: float
    source_dpi: tuple[float, float]
    output_dpi: tuple[float, float]
    dewarped: bool = False
    dewarp: DewarpSpec | None = None
    rect_width: float = 0.0

    @staticmethod
    def of(
        pdf_path: Path,
        page_index: int,
        transformation: ImageTransformation,
        source_dpi: Dpi,
        output_dpi: Dpi,
        *,
        dewarped: bool = False,
        dewarp: DewarpSpec | None = None,
    ) -> TextLayerJob:
        """Describe the text layer of a page from its transformation."""
        geometry = TextGeometry.of(
            transformation, output_dpi, dewarped=dewarped, dewarp=dewarp
        )
        return geometry.job(pdf_path, page_index, source_dpi)
