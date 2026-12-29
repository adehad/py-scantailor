"""Sphinx extension embedding generated application screenshots.

``.. screenshot:: stage3_deskew`` shows ``light/stage3_deskew.png`` or
``dark/stage3_deskew.png`` according to the reader's colour scheme (furo hides the
other one). Screenshots missing on disk fall back to a placeholder image.

``.. screenshot:: deskew_before deskew_after`` puts two side by side, or one above the
other on a narrow screen. ``:captions: Before | After`` labels them.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import ClassVar

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.application import Sphinx
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

logger = logging.getLogger(__name__)

SKIP_ENV_VAR = "SCANTAILOR_DOCS_SKIP_SCREENSHOTS"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "tools" / "docs_screenshots.py"
_SCREENSHOTS = "_generated/screenshots"
_PLACEHOLDER = "/_static/images/screenshot-missing.svg"
_GENERATION_TIMEOUT_S = 900
_READTHEDOCS_TIMEOUT_S = 600
"""Seconds the screenshots may take on Read the Docs.

It stops the whole build at 15 minutes. Giving up on the screenshots sooner leaves time
to finish the manual with placeholders.
"""


def _expected_shots(out_dir: Path) -> list[Path]:
    spec = importlib.util.spec_from_file_location("docs_screenshots", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [
        out_dir / scheme / f"{name}.png"
        for scheme in module.SCHEMES
        for name in module.SHOT_NAMES
    ]


def generate_missing_screenshots(app: Sphinx) -> None:
    """Run the screenshot script when any expected image is absent.

    A failure is logged and the build carries on with placeholders, so a machine
    that cannot start the application can still build the manual.

    Args:
        app (Sphinx): The running application.
    """
    out_dir = Path(app.srcdir) / _SCREENSHOTS
    if os.environ.get(SKIP_ENV_VAR):
        return
    if all(path.is_file() for path in _expected_shots(out_dir)):
        return
    logger.info("Generating documentation screenshots (about a minute)")
    try:
        subprocess.run(
            [sys.executable, str(_SCRIPT), "--out", str(out_dir)],
            check=True,
            timeout=_READTHEDOCS_TIMEOUT_S
            if os.environ.get("READTHEDOCS")
            else _GENERATION_TIMEOUT_S,
        )
    except (subprocess.SubprocessError, OSError) as error:
        logger.info("Screenshot generation failed, using placeholders: %s", error)


class Screenshot(SphinxDirective):
    """Light and dark variants of one screenshot, or of several in a row."""

    required_arguments = 1
    final_argument_whitespace = True
    option_spec: ClassVar = {
        "alt": directives.unchanged,
        "captions": directives.unchanged,
    }

    def run(self) -> list[nodes.Node]:
        """Build the images.

        Returns:
            list[nodes.Node]: One paragraph for a lone screenshot without a caption,
                otherwise a row with a figure for each.

        Raises:
            docutils.parsers.rst.DirectiveError: If the captions do not match the
                screenshots in number.
        """
        names = self.arguments[0].split()
        if len(names) == 1 and "captions" not in self.options:
            return [nodes.paragraph("", "", *self._images(names[0]))]
        captions = [
            text.strip() for text in self.options.get("captions", "").split("|")
        ]
        if len(captions) != len(names):
            raise self.error("Give one caption for each screenshot")
        row = nodes.container(classes=["screenshot-row"])
        for name, caption in zip(names, captions, strict=True):
            row += nodes.figure(
                "", *self._images(name, caption), nodes.caption("", caption)
            )
        return [row]

    def _images(self, name: str, caption: str = "") -> list[nodes.image]:
        """Build the light and the dark image of one screenshot.

        Args:
            name (str): Name of the screenshot.
            caption (str): Its caption, which tells the images of a row apart in
                their alternative text.

        Returns:
            list[nodes.image]: Both images.
        """
        alt = self.options.get("alt", name.replace("_", " "))
        images = []
        for scheme in ("light", "dark"):
            relative = f"{_SCREENSHOTS}/{scheme}/{name}.png"
            exists = (Path(self.env.srcdir) / relative).is_file()
            images.append(
                nodes.image(
                    uri=f"/{relative}" if exists else _PLACEHOLDER,
                    alt=f"{alt}, {caption}" if caption else alt,
                    classes=["screenshot", f"only-{scheme}"],
                )
            )
        return images


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the directive and the generation hook.

    Args:
        app (Sphinx): The running application.

    Returns:
        dict[str, bool]: Extension metadata.
    """
    app.add_directive("screenshot", Screenshot)
    app.connect("builder-inited", generate_missing_screenshots)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
