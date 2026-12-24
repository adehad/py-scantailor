"""Test an added plugin in its own environment, up to a readable PDF."""

import tempfile
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import cv2
import pypdfium2 as pdfium
from pydantic import ValidationError
from scantailor_plugin import Line, PluginError
from scantailor_plugin.check import CheckReport, Finding, StepReport, sample_page
from scantailor_plugin.manifest import read_manifest
from scantailor_plugin.models import FROM_ANY_VERSION
from scantailor_plugin.settings import parse_settings

from scantailor.core.image_io import list_image_pages, load_image, write_image
from scantailor.core.ocr_text_layer import RecognisedPage, build_ocr_text_layers
from scantailor.core.pdf_export import export_pdf
from scantailor.core.plugins.environments import Stopper, run
from scantailor.core.plugins.ocr_runner import OcrRunner
from scantailor.core.plugins.registry import RegisteredPlugin

_BOX_COLOUR = (0, 0, 255)


def check_plugin(
    plugin: RegisteredPlugin,
    settings: Sequence[str] = (),
    stopper: Stopper | None = None,
) -> CheckReport:
    """Install the plugin's packages, run its own checks and read back a test PDF.

    Args:
        plugin (RegisteredPlugin): The plugin, enabled or not.
        settings (Sequence[str]): Settings to try, each as NAME=VALUE.
        stopper (Stopper | None): Lets another thread end the checks.

    Returns:
        CheckReport: Every step's result, with a last step for the PDF.

    Raises:
        PluginError: When the environment cannot run the checks, they were stopped,
            or the folder now holds another plugin.
    """
    try:
        read_manifest(plugin.folder)
    except PluginError:
        # The checks report a manifest that cannot be read.
        paths = {}
    else:
        paths = plugin.settings_for({})
    plugin.prepare(stopper)
    python = str(plugin.environment.python(plugin.folder))
    command = [python, "-m", "scantailor_plugin", "check", "--json"]
    for name, path in paths.items():
        command += ["--set", f"{name}={path}"]
    for setting in settings:
        command += ["--set", setting]
    written = run(
        [*command, str(plugin.folder)],
        plugin.folder,
        plugin.environment.variables(),
        # The report says what failed.
        accept=(0, 1),
        stopper=stopper,
    )
    try:
        report = CheckReport.model_validate_json(
            written.output, context=FROM_ANY_VERSION
        )
    except ValidationError as error:
        if written.output:
            raise PluginError(f"cannot read the report of {python}: {error}") from error
        raise PluginError(
            f"{python} cannot run the checks. Is scantailor-plugin installed in it?\n"
            f"{written.log}"
        ) from None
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
        layers = build_ocr_text_layers([RecognisedPage(lines, page.height, dpi)])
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
        plugin (RegisteredPlugin): The plugin.
        settings (Sequence[str]): Settings to try, each as NAME=VALUE.
        image (pathlib.Path): The image to read.
        destination (pathlib.Path): The PNG or TIFF file to write.

    Returns:
        list[Line]: What the plugin found.

    Raises:
        PluginError: When the plugin fails.
    """
    image = image.resolve()
    chosen = parse_settings(plugin.manifest().settings, settings)
    values = plugin.settings_for({}) | chosen
    with tempfile.TemporaryDirectory() as folder:
        result = OcrRunner(plugin, values, Path(folder)).run([image])
    if image not in result.lines:
        raise PluginError(result.failed[image])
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
