"""Sphinx extension showing the application's own icons and an info tooltip.

``:icon:`lucide/pause``` puts ``resources/icons/lucide/pause.svg`` in the text. The
icons draw with ``currentColor``, so each takes the colour of the text around it in
both colour schemes. The green mark some have takes ``--app-icon-positive``.
Name the control beside the icon: screen readers skip it.

``:info:`Some help.``` puts an info button there that shows the text on a click, and
on hover in browsers that have ``interestfor``.
"""

import html
import re
from pathlib import Path

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxRole

_ICONS = Path(__file__).resolve().parents[2] / "src/scantailor/resources/icons"
_POSITIVE_MARK = "#008a1a"


def _svg(name: str) -> str:
    """Read an icon for use inside a line of text.

    Args:
        name (str): Path of the icon below ``resources/icons``, without ``.svg``.

    Returns:
        str: The ``svg`` element, without its comments, class and size.

    Raises:
        ValueError: If the icon has a colour of its own, which one of the colour
            schemes might not show.
        OSError: If there is no such icon.
    """
    source = (_ICONS / f"{name}.svg").read_text(encoding="utf-8")
    colours = set(re.findall(r'(?:fill|stroke)="([^"]*)"', source))
    if colours - {"none", "currentColor", _POSITIVE_MARK}:
        raise ValueError(f"The icon {name} has fixed colours")
    element = source[source.index("<svg") :].replace(
        _POSITIVE_MARK, "var(--app-icon-positive)"
    )
    tag, shapes = element.split(">", 1)
    tag = re.sub(r'\s(?:class|width|height)="[^"]*"', "", tag)
    return " ".join(f'{tag} class="app-icon" aria-hidden="true">{shapes}'.split())


class IconRole(SphinxRole):
    """An icon of the application."""

    def run(self) -> tuple[list[nodes.Node], list[nodes.system_message]]:
        """Build the icon.

        Returns:
            tuple[list[nodes.Node], list[nodes.system_message]]: The icon, or the
                error when it cannot be shown.
        """
        try:
            svg = _svg(self.text)
        except (OSError, ValueError) as error:
            message = self.inliner.reporter.error(str(error), line=self.lineno)
            return [self.inliner.problematic(self.rawtext, self.rawtext, message)], [
                message
            ]
        return [nodes.raw("", svg, format="html")], []


class InfoRole(SphinxRole):
    """An info button with a tooltip, as beside the options of the application."""

    def run(self) -> tuple[list[nodes.Node], list[nodes.system_message]]:
        """Build the button and its tooltip.

        Returns:
            tuple[list[nodes.Node], list[nodes.system_message]]: Both as one node.
        """
        target = f"info-{self.env.new_serialno('info')}"
        markup = (
            f'<button type="button" class="app-info" aria-label="Help"'
            f' interestfor="{target}" popovertarget="{target}"'
            f' popovertargetaction="show">{_svg("lucide/info")}</button>'
            f'<span class="app-tooltip" id="{target}" popover>'
            f"{html.escape(self.text)}</span>"
        )
        return [nodes.raw("", markup, format="html")], []


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the roles.

    Args:
        app (Sphinx): The running application.

    Returns:
        dict[str, bool]: Extension metadata.
    """
    app.add_role("icon", IconRole())
    app.add_role("info", InfoRole())
    return {"parallel_read_safe": True, "parallel_write_safe": True}
