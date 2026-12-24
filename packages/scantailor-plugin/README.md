# scantailor-plugin

Write a plugin for ScanTailor in typed Python. A plugin runs in its own process, so
it can use any packages and any Python from 3.10.

A plugin is a folder with a `plugin.py`:

```python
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
```

A `WordsPlugin` finds words on a page, as OCR does. `on_page` marks the function
that ScanTailor calls for each page.

Write the manifest after every change to the settings, name or version:

```text
python -m scantailor_plugin build FOLDER
```

Then test the plugin:

```text
python -m scantailor_plugin check FOLDER
```

This looks for missing or undeclared packages, starts the plugin and sends it two
sample pages. `--set NAME=VALUE` tries a setting. `--json` writes the report for
another program. The exit code is 1 when a step fails.

ScanTailor reads `scantailor-plugin.json` to draw the settings without running the
plugin. Each setting needs a default value and one of these types:

| Type | Control |
|---|---|
| `bool` | Checkbox |
| `Literal` of strings, or an `Enum` with string values | Drop-down |
| `int` or `float`, with optional `ge` and `le` limits | Number box, and a slider when both limits are set |
| `str` | Text box |
| `Path` | Text box and Browse button |

`Field(title=..., description=...)` sets the label and the
note below the control.

Use `Path` for every setting that names a file, a folder or a program. ScanTailor
keeps those values on the user's computer. The other settings are saved in the
project file, which may come from someone else.
