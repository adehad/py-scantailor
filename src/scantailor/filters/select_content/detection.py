"""Detection mode enums for content and page detection."""

from enum import StrEnum


class ContentDetectionMode(StrEnum):
    """Mode for content detection."""

    AUTO = "auto"
    """Automatically detect content boundaries."""
    MANUAL = "manual"
    """Use manually specified content box."""
    DISABLED = "disabled"
    """Treat entire page as content."""


class PageDetectionMode(StrEnum):
    """Mode for page boundary detection."""

    AUTO = "auto"
    """Automatically detect page edges."""
    MANUAL = "manual"
    """Use manually specified page box."""
    DISABLED = "disabled"
    """Use full image as page (default)."""
