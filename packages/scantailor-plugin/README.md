# scantailor-plugin

Write a plugin for ScanTailor in typed Python. A plugin runs in its own process, so
it can use any packages and any Python from 3.10.

A plugin is a folder with a `plugin.py`:

```python
from typing import Annotated, Literal

from pydantic import Field
from scantailor_plugin import Box, Line, OcrPlugin, Page, PluginSettings, Word


class Settings(PluginSettings):
    language: Literal["eng", "ara"] = "eng"
    min_confidence: Annotated[float, Field(ge=0, le=1, title="Lowest confidence")] = 0.6


plugin = OcrPlugin(
    id="example-ocr", name="Example OCR", version="0.1.0", settings=Settings
)


@plugin.recogniser
def recognise(page: Page, settings: Settings) -> list[Line]:
    """Find the words in the image file at `page.image`."""
    box = Box(left=10, top=10, right=90, bottom=30)
    return [Line(words=[Word(text="Hello", box=box)])]
```

Write the manifest after every change to the settings, name or version:

```text
python -m scantailor_plugin build FOLDER
```

ScanTailor reads `scantailor-plugin.json` to draw the settings without running the
plugin. Each setting needs a default value and one of these types:

| Type | Control |
|---|---|
| `bool` | Checkbox |
| `Literal` of strings, or an `Enum` with string values | Drop-down |
| `int` or `float`, with optional `ge` and `le` limits | Number box, and a slider when both limits are set |
| `str` | Text box |
| `Path` | Text box and Browse button |

`Field(title=..., description=...)` sets the label and the tooltip.
