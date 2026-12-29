"""Parameters for the Page Layout filter.

This module defines the parameter structures for storing page layout
settings on a per-page basis.
"""

from typing import Self

from pydantic import BaseModel, Field

from scantailor.core.models import Margins
from scantailor.filters.page_layout.alignment import Alignment


class ContentRect(BaseModel):
    """Rectangle defining content boundaries in pixels."""

    x: float = 0.0
    """Left edge x-coordinate."""
    y: float = 0.0
    """Top edge y-coordinate."""
    width: float = 0.0
    """Width of the content area."""
    height: float = 0.0
    """Height of the content area."""

    def is_empty(self) -> bool:
        """Return True if the rectangle has no area."""
        return self.width <= 0 or self.height <= 0


class ContentSize(BaseModel):
    """Size of content in millimeters."""

    width_mm: float = 0.0
    """Width in millimeters."""
    height_mm: float = 0.0
    """Height in millimeters."""

    def is_empty(self) -> bool:
        """Return True if the size is effectively zero."""
        return self.width_mm <= 0 or self.height_mm <= 0


def _default_hard_margins() -> Margins:
    return Margins(left=10.0, top=5.0, right=10.0, bottom=5.0)


class Params(BaseModel):
    """Parameters for a single page's layout settings."""

    hard_margins_mm: Margins = Field(default_factory=_default_hard_margins)
    """User-specified margins in millimeters (default 10 mm left and right, 5 mm top and
    bottom).
    """
    alignment: Alignment = Field(default_factory=Alignment.centered)
    """How the page is aligned relative to others."""
    content_rect: ContentRect = Field(default_factory=ContentRect)
    """Content bounding box in pixels (from select_content)."""
    page_rect: ContentRect = Field(default_factory=ContentRect)
    """Page bounding box in pixels."""
    content_size_mm: ContentSize = Field(default_factory=ContentSize)
    """Content size in millimeters."""
    auto_margins: bool = False
    """If True, margins follow the content's position in the page."""

    def is_measured(self) -> bool:
        """Tell whether a processing run recorded the page's geometry."""
        return not (self.content_size_mm.is_empty() and self.page_rect.is_empty())

    def hard_width_mm(self) -> float:
        """Calculate total hard width including margins."""
        return (
            self.content_size_mm.width_mm
            + self.hard_margins_mm.left
            + self.hard_margins_mm.right
        )

    def hard_height_mm(self) -> float:
        """Calculate total hard height including margins."""
        return (
            self.content_size_mm.height_mm
            + self.hard_margins_mm.top
            + self.hard_margins_mm.bottom
        )

    def with_margins(self, margins: Margins) -> Self:
        """Return a new Params with updated margins.

        Args:
            margins: New margins in millimeters.

        Returns:
            New Params instance with updated margins.
        """
        return self.model_copy(
            update={"hard_margins_mm": margins, "auto_margins": False}
        )

    def with_alignment(self, alignment: Alignment) -> Self:
        """Return a new Params with updated alignment.

        Args:
            alignment: New alignment settings.

        Returns:
            New Params instance with updated alignment.
        """
        return self.model_copy(update={"alignment": alignment})

    def with_auto_margins(self, auto: bool = True) -> Self:
        """Return a new Params with auto_margins flag set.

        Args:
            auto: Whether margins should be auto-calculated.

        Returns:
            New Params instance with updated auto_margins.
        """
        return self.model_copy(update={"auto_margins": auto})
