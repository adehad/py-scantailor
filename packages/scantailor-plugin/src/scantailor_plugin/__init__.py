"""Typed interface for writing ScanTailor plugins."""

from .errors import PluginError
from .models import Box, Line, Page, Word
from .plugin import Plugin, WordsPlugin
from .settings import PluginSettings

__all__ = [
    "Box",
    "Line",
    "Page",
    "Plugin",
    "PluginError",
    "PluginSettings",
    "Word",
    "WordsPlugin",
]
