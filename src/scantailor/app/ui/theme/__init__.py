"""One cross-platform glass look, light or dark, with a bundled typeface and icons.

The look follows the operating system colour scheme and updates when it changes.
Type sizes follow the application font and update when it changes.
The QSettings key ``appearance/theme`` (``auto``, ``light`` or ``dark``) forces a
scheme, and the ``SCANTAILOR_THEME`` environment variable overrides both. The key
``appearance/header_hover`` (``neutral`` or ``accent``) picks the fill behind a
hovered group header or splitter.
"""

import os
from collections import defaultdict
from collections.abc import Callable

from loguru import logger
from PySide6 import QtCore, QtGui, QtWidgets

from scantailor.app.ui import icons

from . import docks, fonts, spin_boxes
from .assets import write_assets
from .layout_style import LayoutStyle
from .palette import build_palette
from .stylesheet import build_stylesheet
from .tokens import DARK, LIGHT, Tokens, set_active_tokens

__all__ = [
    "ACCENT",
    "AUTO",
    "HOVER_KEY",
    "HOVER_STYLES",
    "NEUTRAL",
    "SCHEMES",
    "SETTINGS_KEY",
    "THEME_ENV_VAR",
    "THEME_MODES",
    "apply_theme",
    "resolve_hover",
    "resolve_mode",
    "resolve_scheme",
]

AUTO = "auto"
THEME_ENV_VAR = "SCANTAILOR_THEME"
SETTINGS_KEY = "appearance/theme"
_TOKENS = {"light": LIGHT, "dark": DARK}
SCHEMES = tuple(_TOKENS)
THEME_MODES = (AUTO, *SCHEMES)
HOVER_KEY = "appearance/header_hover"
NEUTRAL = "neutral"
ACCENT = "accent"
HOVER_STYLES = (NEUTRAL, ACCENT)
_CONTROLLER_NAME = "scantailorThemeController"


def resolve_mode() -> str:
    """Pick the requested mode from SCANTAILOR_THEME, then QSettings.

    Returns:
        str: A name in THEME_MODES; unknown values fall back to "auto".
    """
    raw = os.environ.get(THEME_ENV_VAR) or str(
        QtCore.QSettings().value(SETTINGS_KEY, AUTO)
    )
    mode = raw.strip().lower()
    if mode not in THEME_MODES:
        logger.warning("Unknown theme {!r}; using {!r}", raw, AUTO)
        return AUTO
    return mode


def resolve_hover() -> str:
    """Read the header hover style from QSettings.

    Returns:
        str: A name in HOVER_STYLES; anything else falls back to "neutral".
    """
    hover = str(QtCore.QSettings().value(HOVER_KEY, NEUTRAL)).strip().lower()
    return hover if hover in HOVER_STYLES else NEUTRAL


def resolve_scheme(app: QtWidgets.QApplication, mode: str) -> str:
    """Turn a mode into the concrete scheme to draw.

    Args:
        app (QtWidgets.QApplication): The running application.
        mode (str): One of THEME_MODES.

    Returns:
        str: "light" or "dark"; "auto" follows the operating system and
            treats an unknown colour scheme as light.
    """
    if mode in _TOKENS:
        return mode
    return "dark" if system_color_scheme(app) == QtCore.Qt.ColorScheme.Dark else "light"


def system_color_scheme(app: QtWidgets.QApplication) -> QtCore.Qt.ColorScheme:
    """Report the operating system colour scheme.

    Args:
        app (QtWidgets.QApplication): The running application.

    Returns:
        QtCore.Qt.ColorScheme: Unknown when the platform does not say.
    """
    return app.styleHints().colorScheme()


def semantic_colors(tokens: Tokens) -> icons.SemanticColors:
    """Return the glyph colours of a look.

    Args:
        tokens (Tokens): Colours for the look.
    """
    return icons.SemanticColors(
        positive=QtGui.QColor(tokens.positive),
        warning=QtGui.QColor(tokens.warning),
        danger=QtGui.QColor(tokens.danger),
    )


class _ThemeController(QtCore.QObject):
    """Owns the application look and re-applies it when the OS scheme changes.

    Python runs for every event of every object that an application event filter
    sees, so the theme installs only this one. It passes an event on to the handlers
    that its modules declare for the type.
    """

    def __init__(self, app: QtWidgets.QApplication) -> None:
        super().__init__(app)
        self.setObjectName(_CONTROLLER_NAME)
        self._app = app
        self._requested: str | None = None
        self._requested_hover: str | None = None
        self.scheme = "light"
        # Native styles ignore the palette and several QSS rules.
        app.setStyle(LayoutStyle(QtWidgets.QStyleFactory.create("Fusion")))
        fonts.apply_fonts(app)
        self._handlers: defaultdict[
            QtCore.QEvent.Type, list[Callable[[QtCore.QObject], None]]
        ] = defaultdict(list)
        for declared in (
            {QtCore.QEvent.Type.ApplicationFontChange: self._on_font_changed},
            docks.EVENT_HANDLERS,
            spin_boxes.EVENT_HANDLERS,
            fonts.EVENT_HANDLERS,
            icons.EVENT_HANDLERS,
        ):
            for kind, handler in declared.items():
                self._handlers[kind].append(handler)
        app.styleHints().colorSchemeChanged.connect(self._on_scheme_changed)
        app.installEventFilter(self)

    def apply(self, mode: str | None, hover: str | None) -> str:
        """Draw the look; a None mode or hover re-reads the environment and settings."""
        self._requested = mode
        self._requested_hover = hover
        return self._draw()

    def _draw(self) -> str:
        mode = self._requested if self._requested is not None else resolve_mode()
        scheme = resolve_scheme(self._app, mode)
        tokens = _TOKENS[scheme]
        self.scheme = scheme
        set_active_tokens(tokens)
        icons.set_semantic_colors(semantic_colors(tokens))
        self._app.setPalette(build_palette(tokens))
        hover = self._requested_hover or resolve_hover()
        self._app.setStyleSheet(
            build_stylesheet(
                tokens,
                write_assets(tokens, scheme),
                self._app.font(),
                accent_hover=hover == ACCENT,
            )
        )
        # Windows has fonts of its own for menus, tooltips and item views. Qt brings
        # them back with the stylesheet, and drops them when the font is set again.
        self._app.setFont(self._app.font())
        return scheme

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Run the handlers declared for the event's type.

        Args:
            watched (QtCore.QObject): Object receiving the event.
            event (QtCore.QEvent): The event.

        Returns:
            bool: Always False; the event is never consumed.
        """
        for handler in self._handlers.get(event.type(), ()):
            handler(watched)
        return False

    def _on_font_changed(self, watched: QtCore.QObject) -> None:
        """Rebuild the stylesheet sizes, which follow the application font."""
        if watched is self._app:
            self._draw()

    def _on_scheme_changed(self, _scheme: QtCore.Qt.ColorScheme) -> None:
        mode = self._requested if self._requested is not None else resolve_mode()
        if mode == AUTO:
            self._draw()


def apply_theme(
    app: QtWidgets.QApplication, mode: str | None = None, hover: str | None = None
) -> str:
    """Apply the look to the application and keep it in step with the OS.

    Safe to call again, for example after the setting changed.

    Args:
        app (QtWidgets.QApplication): The running application.
        mode (str | None): "auto", "light" or "dark"; None resolves it from the
            environment and settings, and is resolved again on every OS change.
        hover (str | None): "neutral" or "accent" header hover fill; None reads
            it from settings.

    Returns:
        str: The scheme drawn now, "light" or "dark".
    """
    if mode is not None and mode not in THEME_MODES:
        logger.warning("Unknown theme {!r}; using {!r}", mode, AUTO)
        mode = AUTO
    controller = app.findChild(_ThemeController, _CONTROLLER_NAME)
    if controller is None:
        controller = _ThemeController(app)
    if hover is not None and hover not in HOVER_STYLES:
        logger.warning("Unknown hover style {!r}; using {!r}", hover, NEUTRAL)
        hover = NEUTRAL
    return controller.apply(mode, hover)
