"""Alignment types for the Page Layout filter.

This module defines how pages are aligned both vertically and horizontally
when their sizes differ.
"""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel


class VerticalAlignment(StrEnum):
    """Vertical alignment mode for page content."""

    TOP = "top"
    """Align content to top of page, soft margin at bottom."""
    VCENTER = "vcenter"
    """Center content vertically, equal soft margins."""
    BOTTOM = "bottom"
    """Align content to bottom of page, soft margin at top."""
    VAUTO = "vauto"
    """Automatically determine alignment based on content position."""
    VORIGINAL = "voriginal"
    """Preserve original content position proportion."""


class HorizontalAlignment(StrEnum):
    """Horizontal alignment mode for page content."""

    LEFT = "left"
    """Align content to left of page, soft margin at right."""
    HCENTER = "hcenter"
    """Center content horizontally, equal soft margins."""
    RIGHT = "right"
    """Align content to right of page, soft margin at left."""
    HAUTO = "hauto"
    """Automatically determine alignment based on content position."""
    HORIGINAL = "horiginal"
    """Preserve original content position proportion."""


class Alignment(BaseModel):
    """Page alignment configuration.

    Defines how page content is aligned both vertically and horizontally.
    When pages have different sizes, soft margins are added to create
    uniform output sizes. The alignment determines where these soft
    margins are placed.
    """

    vertical: VerticalAlignment = VerticalAlignment.VCENTER
    """Vertical alignment mode."""
    horizontal: HorizontalAlignment = HorizontalAlignment.HCENTER
    """Horizontal alignment mode."""
    is_null: bool = False
    """If True, this page doesn't participate in aggregate size calculation (independent
    sizing).
    """

    def is_auto_vertical(self) -> bool:
        """Return True if vertical alignment is automatic."""
        return self.vertical == VerticalAlignment.VAUTO

    def is_auto_horizontal(self) -> bool:
        """Return True if horizontal alignment is automatic."""
        return self.horizontal == HorizontalAlignment.HAUTO

    def is_original_vertical(self) -> bool:
        """Return True if vertical alignment preserves original position."""
        return self.vertical == VerticalAlignment.VORIGINAL

    def is_original_horizontal(self) -> bool:
        """Return True if horizontal alignment preserves original position."""
        return self.horizontal == HorizontalAlignment.HORIGINAL

    def aligned_with_others(self) -> bool:
        """Return True if this page participates in aggregate sizing."""
        return not self.is_null

    @classmethod
    def centered(cls) -> Self:
        """Create a centered alignment (default)."""
        return cls(
            vertical=VerticalAlignment.VCENTER,
            horizontal=HorizontalAlignment.HCENTER,
        )

    @classmethod
    def top_left(cls) -> Self:
        """Create a top-left alignment."""
        return cls(
            vertical=VerticalAlignment.TOP,
            horizontal=HorizontalAlignment.LEFT,
        )

    @classmethod
    def independent(cls) -> Self:
        """Create an independent alignment (not aligned with others)."""
        return cls(is_null=True)
