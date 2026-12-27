"""Stands for a plugin of a kind that this version does not know."""

from scantailor_plugin import Line, Page, PluginSettings, WordsPlugin


class ImagePlugin(WordsPlugin):
    kind = "image"


plugin = ImagePlugin(
    id="remove-stains", name="Remove stains", version="0.4", settings=PluginSettings
)


@plugin.on_page
def clean(page: Page, settings: PluginSettings) -> list[Line]:
    return []
