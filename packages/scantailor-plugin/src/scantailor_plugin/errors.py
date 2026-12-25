"""The error that plugin authors and users are meant to read."""


class PluginError(Exception):
    """A plugin, its manifest or its settings cannot be used as they are."""
