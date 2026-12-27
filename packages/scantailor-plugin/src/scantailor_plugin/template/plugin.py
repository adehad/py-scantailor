from typing import Annotated, Literal

from pydantic import Field
from scantailor_plugin import Box, Line, Page, PluginSettings, Word, WordsPlugin


class Settings(PluginSettings):
    language: Literal["eng", "ara"] = "eng"
    min_confidence: Annotated[float, Field(ge=0, le=1, title="Lowest confidence")] = 0.6


plugin = WordsPlugin(
    id="example-ocr", name="Example OCR", version="0.1.0", settings=Settings
)


@plugin.on_page
def find_words(page: Page, settings: Settings) -> list[Line]:
    """Find the words in the image file at `page.image`."""
    box = Box(left=10, top=10, right=90, bottom=30)
    return [Line(words=[Word(text="Hello", box=box)])]
