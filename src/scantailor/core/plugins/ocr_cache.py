"""Words that a plugin found, kept until the page, plugin or settings change."""

import hashlib
import json
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel, ValidationError
from scantailor_plugin import Line
from scantailor_plugin.manifest import Manifest

from scantailor.core.project import FileStamp

CACHE_FOLDER = Path("cache", "ocr")


class _SavedPage(BaseModel):
    image: FileStamp
    version: str
    settings: str
    lines: list[Line]


class OcrCache:
    """The saved results of one plugin with one choice of settings.

    A page has one file, so results for earlier settings do not pile up.
    """

    def __init__(
        self, output_directory: Path, manifest: Manifest, settings: dict[str, Any]
    ) -> None:
        """Open the cache.

        Args:
            output_directory (pathlib.Path): The project's output folder.
            manifest (Manifest): The plugin's manifest.
            settings (dict[str, Any]): A value for every setting.
        """
        self._folder = output_directory / CACHE_FOLDER / manifest.id
        self._version = manifest.version
        # A digest, because the output folder may be shared and paths are private.
        text = json.dumps(settings, sort_keys=True)
        self._settings = hashlib.sha256(text.encode()).hexdigest()

    def find(self, image: Path) -> list[Line] | None:
        """Return the words saved for a page.

        Args:
            image (pathlib.Path): The page's output file.

        Returns:
            list[Line] | None: The lines, or None when nothing saved still applies.
        """
        try:
            text = self._file_of(image).read_text(encoding="utf-8")
            saved = _SavedPage.model_validate_json(text)
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            logger.warning("Ignoring saved OCR of {}: {}", image.name, error)
            return None
        applies = (saved.image, saved.version, saved.settings) == (
            FileStamp.of(image),
            self._version,
            self._settings,
        )
        return saved.lines if applies else None

    def save(self, image: Path, stamp: FileStamp, lines: list[Line]) -> None:
        """Save the words of a page.

        Args:
            image (pathlib.Path): The page's output file.
            stamp (FileStamp): The file as it was before the plugin read it.
            lines (list[Line]): What the plugin found.

        Raises:
            OSError: When the file cannot be written.
        """
        saved = _SavedPage(
            image=stamp, version=self._version, settings=self._settings, lines=lines
        )
        file = self._file_of(image)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(saved.model_dump_json(), encoding="utf-8")

    def _file_of(self, image: Path) -> Path:
        return self._folder / f"{image.name}.json"
