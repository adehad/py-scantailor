"""The OCR of one ``run`` or ``export pdf`` command."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from loguru import logger
from scantailor_plugin.settings import parse_settings

from scantailor.cli.errors import CliError, ExitCode
from scantailor.cli.reports import OcrReport
from scantailor.core.carried_text import carried_text_layers
from scantailor.core.models import PageId
from scantailor.core.plugins.ocr_runner import OcrProgress, OcrResult, OcrRunner
from scantailor.core.plugins.ocr_text import add_recognised_text, recognise_pages
from scantailor.core.plugins.registry import PluginRegistry
from scantailor.core.project import OcrBlock, Project
from scantailor.core.text_layer import TextLayer


@dataclass(frozen=True)
class OcrStep:
    """A plugin that is ready to find words on a project's output pages.

    Attributes:
        block (OcrBlock): The plugin and the settings of this command.
        runner (OcrRunner): Runs the plugin.
    """

    block: OcrBlock
    runner: OcrRunner

    @classmethod
    def prepare(
        cls,
        project: Project,
        output_directory: Path,
        plugin_id: str | None,
        assignments: Sequence[str],
        *,
        replace_text: bool = False,
    ) -> Self:
        """Combine the project's OCR with the command line, without starting it.

        Args:
            project (Project): The project, which is not changed.
            output_directory (pathlib.Path): Folder of the output pages.
            plugin_id (str | None): Plugin to use in place of the project's own.
            assignments (Sequence[str]): Settings as NAME=VALUE, applied over the
                project's own unless another plugin was named.
            replace_text (bool): Also recognise pages that have source text.

        Returns:
            OcrStep: The step.

        Raises:
            CliError: With ExitCode.USAGE when neither names a plugin.
            PluginError: When the plugin is not installed or not enabled, or a
                setting is malformed.
        """
        block = project.ocr_block
        if plugin_id is None and block is not None:
            plugin_id = block.plugin
        if plugin_id is None:
            raise CliError(ExitCode.USAGE, "the project has no OCR. Add --ocr ID")
        plugin = PluginRegistry.load().find_enabled(plugin_id)
        if block is None or block.plugin != plugin_id:
            block = OcrBlock(plugin=plugin_id)
        typed = parse_settings(plugin.manifest().settings, assignments)
        settings = plugin.settings_for(block.settings) | typed
        replace_text = replace_text or block.replace_text
        block = block.model_copy(
            update={"settings": settings, "replace_text": replace_text}
        )
        return cls(block, OcrRunner(plugin, settings, output_directory))

    def recognise(self, project: Project, files: Mapping[PageId, Path]) -> OcrReport:
        """Find the words an export of these pages will need, and save them.

        Args:
            project (Project): The project, which is not changed.
            files (Mapping[PageId, pathlib.Path]): The output file of each page.

        Returns:
            OcrReport: What the plugin did.

        Raises:
            PluginError: When the plugin cannot start.
        """
        result = recognise_pages(project, files, self.block, self.runner, _log_progress)
        return self._report(result)

    def text_layers(
        self,
        project: Project,
        pages: Sequence[PageId],
        files: Sequence[tuple[Path, tuple[float, float]]],
    ) -> tuple[list[TextLayer | None], OcrReport]:
        """Give each page of a PDF its source text or the words the plugin finds.

        Args:
            project (Project): The project, which is not changed.
            pages (Sequence[PageId]): The output pages.
            files (Sequence[tuple[pathlib.Path, tuple[float, float]]]): The file of
                each page, with the resolution it has in the PDF.

        Returns:
            tuple[list[TextLayer | None], OcrReport]: The text of every page, and
                what the plugin did.

        Raises:
            PluginError: When the plugin cannot start.
        """
        layers, result = add_recognised_text(
            files,
            carried_text_layers(project, pages),
            self.runner,
            replace=self.block.replace_text,
            on_progress=_log_progress,
        )
        return layers, self._report(result)

    def _report(self, result: OcrResult) -> OcrReport:
        return OcrReport(
            plugin=self.block.plugin,
            pages=sum(map(bool, result.lines.values())),
            without_words=[
                image.name for image, lines in result.lines.items() if not lines
            ],
            failed={image.name: error for image, error in result.failed.items()},
        )


def _log_progress(progress: OcrProgress) -> None:
    if progress.starting:
        logger.info("Starting the OCR plugin")
    else:
        logger.info("OCR: {} of {} pages", progress.done, progress.total)
