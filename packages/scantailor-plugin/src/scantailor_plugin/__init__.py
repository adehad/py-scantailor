"""Typed interface for writing ScanTailor plugins."""

from .errors import PluginError
from .models import Box, Color, Line, Page, Word
from .plugin import WordsPlugin
from .settings import PluginSettings

__all__ = [
    "Box",
    "Color",
    "Line",
    "Page",
    "PluginError",
    "PluginSettings",
    "Word",
    "WordsPlugin",
]
