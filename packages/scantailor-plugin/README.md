# scantailor-plugin

Write a plugin for ScanTailor in typed Python. A plugin runs in its own process, so
it can use any packages and any Python from 3.10.

Start with one that works:

```text
uv run --with "scantailor-plugin @ git+https://github.com/adehad/py-scantailor#subdirectory=packages/scantailor-plugin" python -m scantailor_plugin new my-ocr
```

This writes a `pyproject.toml`, a test and this `plugin.py`, named after the folder:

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

`on_document` marks an optional second function. ScanTailor calls it with every page
the step uses, their lines and an empty folder, so the plugin can write a file for
the whole book.

`Word(..., color="warning")` makes a word stand out. `"error"` and your own
`Color(light="#00695c", dark="#4db6ac")` work too.

| Command | What it does |
|---|---|
| `python -m scantailor_plugin run FOLDER IMAGE...` | Prints the lines found on TIFF or PNG files. It calls your functions in its own process, so `breakpoint()` and an editor's debugger work. |
| `python -m scantailor_plugin check FOLDER` | Starts the plugin as ScanTailor does, sends it two sample pages and lets it write its book files. |

Both take `--set NAME=VALUE` to try a setting, and end with exit code 1 when something
failed. `run --debug FOLDER` writes the debug images, and `run --book FOLDER` calls
`on_document`.

The plugin describes itself to ScanTailor each time it starts, and ScanTailor draws
the settings from that. Each setting needs a default value and one of these types:

| Type | Control |
|---|---|
| `bool` | Checkbox |
| `Literal` of strings, or an `Enum` with string values | Drop-down |
| `int` or `float`, with optional `ge` and `le` limits | Number box, and a slider when both limits are set |
| `str` | Text box |
| `Path` | Text box and Browse button |

`Field(title=..., description=...)` sets the label and the note below the control.

Use `Path` for every setting that names a file, a folder or a program. ScanTailor
keeps those values on the user's computer. The other settings are saved in the
project file, which may come from someone else.
