"""What a plugin found, kept until something it depends on changes."""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel, ValidationError
from pydantic_core import from_json
from scantailor_plugin import Line, PluginError
from scantailor_plugin.manifest import Manifest
from scantailor_plugin.models import FROM_ANY_VERSION, check_boxes
from scantailor_plugin.settings import PathSetting

from scantailor.core.image_io import ImageLoadError
from scantailor.core.plugins.pages import page_of
from scantailor.core.project import FileStamp

CACHE_FOLDER = Path("cache", "plugins")
# Holds everything a saved page says before its words, which can fill megabytes.
_ORIGIN_BYTES = 4096


class _Origin(BaseModel):
    image: FileStamp
    version: str
    made_with: str


class _SavedPage(_Origin):
    lines: list[Line]


class ResultCache:
    """The saved results of one plugin, as it is now, with one choice of settings.

    A page has one file, so results for earlier settings do not pile up.
    """

    def __init__(
        self,
        output_directory: Path,
        plugin_folder: Path,
        manifest: Manifest,
        settings: dict[str, Any],
    ) -> None:
        """Open the cache.

        Args:
            output_directory (pathlib.Path): The project's output folder.
            plugin_folder (pathlib.Path): The plugin's code. Its relative paths
                start there.
            manifest (Manifest): The plugin's manifest.
            settings (dict[str, Any]): A value for every setting.
        """
        self._folder = output_directory / CACHE_FOLDER / manifest.id
        self._version = manifest.version
        self._settings = settings
        self._plugin_folder = plugin_folder
        self._paths = [
            plugin_folder / settings[field.name]
            for field in manifest.settings
            if isinstance(field, PathSetting) and settings[field.name]
        ]

    def find(self, image: Path) -> list[Line] | None:
        """Return what is saved for a page.

        Args:
            image (pathlib.Path): The page's output file.

        Returns:
            list[Line] | None: The lines, or None when nothing saved still applies.
        """
        try:
            text = self._file_of(image).read_text(encoding="utf-8")
            saved = _SavedPage.model_validate_json(text, context=FROM_ANY_VERSION)
            if not self._still_applies(saved, image, self._digest()):
                return None
            check_boxes(saved.lines, page_of(image))
        except FileNotFoundError:
            return None
        except (
            OSError,
            UnicodeDecodeError,
            ValidationError,
            ImageLoadError,
            PluginError,
        ) as error:
            logger.warning("Ignoring the saved result of {}: {}", image.name, error)
            return None
        return saved.lines

    def select_done(self, images: Iterable[Path]) -> set[Path]:
        """Pick the pages whose saved result still applies, without reading its words.

        Args:
            images (Iterable[pathlib.Path]): Output files.

        Returns:
            set[pathlib.Path]: Those of them that ``find`` has a result for, unless
                its words are damaged.
        """
        made_with = self._digest()
        return {
            image
            for image in images
            if (origin := self._origin_of(image)) is not None
            and self._still_applies(origin, image, made_with)
        }

    def _origin_of(self, image: Path) -> _Origin | None:
        try:
            with self._file_of(image).open("rb") as file:
                start = from_json(file.read(_ORIGIN_BYTES), allow_partial=True)
            return _Origin.model_validate(start)
        except OSError, ValueError:
            return None

    def _still_applies(self, saved: _Origin, image: Path, made_with: str) -> bool:
        return (saved.image, saved.version, saved.made_with) == (
            FileStamp.of(image),
            self._version,
            made_with,
        )

    def save(self, image: Path, stamp: FileStamp, lines: list[Line]) -> None:
        """Save what was found on a page.

        Args:
            image (pathlib.Path): The page's output file.
            stamp (FileStamp): The file as it was before the plugin read it.
            lines (list[Line]): What the plugin found.

        Raises:
            OSError: When the file cannot be written.
        """
        saved = _SavedPage(
            image=stamp, version=self._version, made_with=self._digest(), lines=lines
        )
        file = self._file_of(image)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(saved.model_dump_json(), encoding="utf-8")

    @property
    def folder(self) -> Path:
        """Where the results are saved."""
        return self._folder

    @property
    def fingerprint(self) -> str:
        """Changes with the plugin, a setting, or a file that a setting names."""
        return f"{self._version} {self._digest()}"

    def _digest(self) -> str:
        # Taken anew each time, because a plugin may download a model on its first
        # page. Hashed, because the output folder may be shared and paths are private.
        code = [
            *sorted(self._plugin_folder.glob("*.py")),
            self._plugin_folder / "pyproject.toml",
        ]
        files = [_stamps_of(path) for path in [*code, *self._paths]]
        text = json.dumps([self._settings, files], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()

    def _file_of(self, image: Path) -> Path:
        return self._folder / f"{image.name}.json"


def _stamps_of(path: Path) -> list[tuple[str, int, int]]:
    """Stamp a file, or the files directly in a folder, such as a set of models."""
    try:
        files = sorted(path.iterdir()) if path.is_dir() else [path]
    except OSError:
        return []
    stamps = [(file.name, FileStamp.of(file)) for file in files]
    return [(name, s.size, s.mtime_ns) for name, s in stamps if s is not None]
