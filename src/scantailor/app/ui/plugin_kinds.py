"""What the user is told about each kind of plugin."""

from PySide6.QtCore import QCoreApplication
from scantailor_plugin.manifest import WORDS


def short_effect(kind: str) -> str:
    """Say what a plugin of a kind does, for its row in the stage list.

    Args:
        kind (str): The kind in its manifest.

    Returns:
        str: A few words.
    """
    if kind == WORDS:
        return QCoreApplication.translate("PluginKinds", "Finds words")
    return QCoreApplication.translate("PluginKinds", "Not supported yet")


def effect(kind: str) -> str:
    """Say what a plugin of a kind does, for someone choosing one.

    Args:
        kind (str): The kind in its manifest.

    Returns:
        str: One phrase.
    """
    if kind == WORDS:
        return QCoreApplication.translate(
            "PluginKinds", "Finds words, for a searchable PDF"
        )
    return QCoreApplication.translate(
        "PluginKinds", "This version of ScanTailor cannot run plugins of kind {kind}"
    ).format(kind=kind)
