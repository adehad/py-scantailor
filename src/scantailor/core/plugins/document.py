"""The files a plugin writes for the whole book, which the user may then edit."""

import hashlib
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from loguru import logger
from pydantic import BaseModel, TypeAdapter, ValidationError
from scantailor_plugin import Line

from scantailor.core.project import FileStamp

DOCUMENT_FOLDER = Path("plugins")
_RECORD_NAME = "document.json"
_LINES = TypeAdapter(list[Line])


@dataclass
class DocumentResult:
    """What became of a plugin's files.

    Attributes:
        written: The files, relative to the project's output folder.
        kept: Files the user changed, each with the new file that was put beside it.
            Relative too.
        error: Why the plugin wrote no files, or empty.
    """

    written: list[Path] = field(default_factory=list)
    kept: dict[Path, Path] = field(default_factory=dict)
    error: str = ""


class _Record(BaseModel):
    """What was written last, with the SHA-256 of each file."""

    made_from: str
    files: dict[Path, str]


class DocumentFolder:
    """The folder of one plugin's files.

    It is outside the cache, because the user keeps what is in it. A file whose content
    is not the recorded one belongs to the user and is never replaced.
    """

    def __init__(
        self, output_directory: Path, cache_folder: Path, plugin_id: str
    ) -> None:
        """Name the folders.

        Args:
            output_directory (pathlib.Path): The project's output folder.
            cache_folder (pathlib.Path): Where the plugin's saved results are.
            plugin_id (str): The plugin's id.
        """
        self._output_directory = output_directory
        self._folder = output_directory / DOCUMENT_FOLDER / plugin_id
        self._record = cache_folder / _RECORD_NAME
        self._prefix = f".new-{plugin_id}-"

    def update(
        self,
        pages: Sequence[tuple[Path, int, list[Line]]],
        fingerprint: str,
        write: Callable[[Path], None],
    ) -> DocumentResult | None:
        """Let the plugin write its files again when they would differ.

        Args:
            pages (Sequence[tuple[pathlib.Path, int, list[Line]]]): The output files
                in book order, each with its page number and words.
            fingerprint (str): Changes with the plugin's version and settings.
            write (Callable[[pathlib.Path], None]): Has the plugin write into an
                empty folder.

        Returns:
            DocumentResult | None: What was written, or None when nothing changed.

        Raises:
            PluginError: When ``write`` raises it.
            OSError: When a file cannot be put in its place.
        """
        self._remove_leftovers()
        made_from = _digest(pages, fingerprint)
        record = self._load()
        there = all((self._folder / name).is_file() for name in record.files)
        if record.made_from == made_from and there:
            return None
        self._folder.parent.mkdir(parents=True, exist_ok=True)
        # Beside the final folder, so that relative paths to the pages stay right.
        with TemporaryDirectory(
            prefix=self._prefix, dir=self._folder.parent, ignore_cleanup_errors=True
        ) as name:
            write(Path(name))
            result = self._put_in_place(Path(name), record.files, made_from)
        return result

    def _remove_leftovers(self) -> None:
        """Delete the temporary folders that a crash left behind."""
        # What tempfile puts after a prefix.
        name = re.compile(re.escape(self._prefix) + "[a-z0-9_]{8}")
        for folder in self._folder.parent.glob(f"{self._prefix}*"):
            if name.fullmatch(folder.name) and folder.is_dir():
                shutil.rmtree(folder, ignore_errors=True)

    def _put_in_place(
        self, new_folder: Path, written: dict[Path, str], made_from: str
    ) -> DocumentResult:
        result = DocumentResult()
        record = _Record(made_from=made_from, files={})
        for new in sorted(new_folder.rglob("*")):
            if new.is_symlink() or not new.is_file():
                continue
            wanted = new.relative_to(new_folder)
            content = _hash_of(new)
            name = self._free_name(wanted, content, written)
            target = self._folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            new.replace(target)
            record.files[name] = content
            shown = target.relative_to(self._output_directory)
            result.written.append(shown)
            if name != wanted:
                changed = shown.with_name(wanted.name)
                result.kept[changed] = shown
                logger.warning(
                    "{} was changed since it was written, so the new file is {}",
                    changed,
                    shown,
                )
        self._record.parent.mkdir(parents=True, exist_ok=True)
        self._record.write_text(record.model_dump_json(), encoding="utf-8")
        return result

    def _free_name(self, wanted: Path, content: str, written: dict[Path, str]) -> Path:
        """Find a name that belongs to no file the user changed."""
        for number in count(1):
            name = wanted
            if number > 1:
                name = wanted.with_name(f"{wanted.stem}-{number}{wanted.suffix}")
            target = self._folder / name
            if not target.exists(follow_symlinks=False):
                return name
            if target.is_file() and _hash_of(target) in (written.get(name), content):
                return name
        raise AssertionError("count() does not end")

    def _load(self) -> _Record:
        try:
            return _Record.model_validate_json(self._record.read_text(encoding="utf-8"))
        except FileNotFoundError:
            pass
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            logger.warning("Ignoring {}: {}", self._record, error)
        return _Record(made_from="", files={})


def _hash_of(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _digest(pages: Sequence[tuple[Path, int, list[Line]]], fingerprint: str) -> str:
    digest = hashlib.sha256(fingerprint.encode())
    for image, number, lines in pages:
        origin = f"\n{number} {image.name} {FileStamp.of(image)}\n"
        digest.update(origin.encode())
        digest.update(_LINES.dump_json(lines))
    return digest.hexdigest()
