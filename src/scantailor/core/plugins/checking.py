"""Test an added plugin in its own environment, up to a readable PDF."""

import tempfile
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import pypdfium2 as pdfium
from scantailor_plugin import Line, PluginError
from scantailor_plugin.check import CheckReport, Finding, StepReport, sample_page
from scantailor_plugin.check import check_plugin as run_checks
from scantailor_plugin.manifest import Manifest
from scantailor_plugin.settings import parse_settings

from scantailor.core.image_io import list_image_pages, load_image, write_image
from scantailor.core.pdf_export import export_pdf
from scantailor.core.plugins.environments import Stopper
from scantailor.core.plugins.registry import PluginRegistry, RegisteredPlugin
from scantailor.core.plugins.runner import StepRunner
from scantailor.core.word_text_layer import PageWords, build_word_layers

_BOX_COLOUR = (0, 0, 255)


def check_plugin(
    plugin: RegisteredPlugin,
    settings: Sequence[str] = (),
    stopper: Stopper | None = None,
) -> CheckReport:
    """Install the plugin's packages, run it on sample pages and read back a test PDF.

    What the plugin says about itself is stored when the user has added it.

    Args:
        plugin (RegisteredPlugin): The plugin, enabled or not.
        settings (Sequence[str]): Settings to try, each as NAME=VALUE.
        stopper (Stopper | None): Lets another thread end the checks.

    Returns:
        CheckReport: Every step's result, with a last step for the PDF.

    Raises:
        PluginError: When its packages cannot be installed, the checks were stopped,
            or another plugin has the same id.
    """
    stopper = stopper or Stopper()

    def choose(manifest: Manifest) -> dict[str, Any]:
        known = plugin.model_copy(update={"manifest": manifest})
        return known.settings_for({}) | parse_settings(manifest.settings, settings)

    plugin.prepare(stopper)
    try:
        report = run_checks(lambda: plugin.start(stopper), choose)
    finally:
        stopper.follow(None)
    if stopper.is_stopped:
        raise PluginError("stopped")
    if report.manifest is not None:
        PluginRegistry.refresh(plugin, report.manifest)
    if report.passed:
        findings = check_pdf(report.sample_lines)
        status = "failed" if findings else "passed"
    else:
        findings, status = [], "skipped"
    last = StepReport(name="PDF", status=status, findings=findings)
    return report.model_copy(update={"steps": [*report.steps, last]})


def check_pdf(lines: list[Line]) -> list[Finding]:
    """Write the words found on the sample page to a PDF and read them back.

    Args:
        lines (list[Line]): What the plugin found.

    Returns:
        list[Finding]: An error when a word does not come back.
    """
    with tempfile.TemporaryDirectory() as folder, sample_page() as page:
        path = Path(folder, "sample.pdf")
        dpi = (page.dpi_x, page.dpi_y)
        layers = build_word_layers([PageWords(lines, page.height, dpi)])
        export_pdf([(page.image, dpi)], path, text_layers=layers)
        with pdfium.PdfDocument(path) as document:
            read = document[0].get_textpage().get_text_range()
    wanted = Counter(_composed(word.text) for line in lines for word in line.words)
    lost = wanted - Counter(_composed(read).split())
    if not lost:
        return []
    message = f"these words cannot be read back from a PDF: {', '.join(lost)}"
    return [Finding(level="error", message=message)]


def draw_words(
    plugin: RegisteredPlugin, settings: Sequence[str], image: Path, destination: Path
) -> list[Line]:
    """Run a plugin on one image and write a copy with a box around each word.

    Args:
        plugin (RegisteredPlugin): The plugin, whose manifest is known.
        settings (Sequence[str]): Settings to try, each as NAME=VALUE.
        image (pathlib.Path): The image to read.
        destination (pathlib.Path): The PNG or TIFF file to write.

    Returns:
        list[Line]: What the plugin found.

    Raises:
        PluginError: When the plugin fails.
    """
    image = image.resolve()
    chosen = parse_settings(plugin.settings, settings)
    with tempfile.TemporaryDirectory() as folder:
        result = StepRunner(plugin, {}, Path(folder), chosen).run([image])
    if image not in result.lines:
        raise PluginError(result.problem or result.failed[image])
    pixels, _ = load_image(list_image_pages(image)[0][0])
    drawn = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR) if pixels.ndim == 2 else pixels
    drawn = drawn[..., :3].copy()
    thickness = max(1, round(min(drawn.shape[:2]) / 500))
    for line in result.lines[image]:
        for word in line.words:
            corners = (word.box.left, word.box.top, word.box.right, word.box.bottom)
            left, top, right, bottom = map(round, corners)
            cv2.rectangle(drawn, (left, top), (right, bottom), _BOX_COLOUR, thickness)
    write_image(destination, drawn)
    return result.lines[image]


def _composed(text: str) -> str:
    return unicodedata.normalize("NFC", text)
