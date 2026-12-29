"""The docs extension shows types beside attributes and leaves functions alone."""

import pathlib
import textwrap

from sphinx.testing.util import SphinxTestApp

_EXTENSIONS = pathlib.Path(__file__).resolve().parents[2] / "docs" / "_ext"


def test_types_appear_beside_attributes_and_not_in_functions(tmp_path, monkeypatch):
    """Authored fields stay, and those autodoc adds go."""
    monkeypatch.syspath_prepend(_EXTENSIONS)
    monkeypatch.syspath_prepend(tmp_path)
    source = '''
        """A module."""

        class Page:
            """A page."""

            width: float
            """In pixels."""

        def halve(page: Page, times) -> bytes:
            """Halve a page.

            :param page: Authored text.
            :returns: Authored result.
            """

        def count() -> bytes:
            """Count the pages."""
    '''
    (tmp_path / "typed_sample.py").write_text(textwrap.dedent(source), "utf-8")
    (tmp_path / "index.rst").write_text(".. automodule:: typed_sample\n", "utf-8")
    (tmp_path / "conf.py").write_text(
        'extensions = ["sphinx.ext.autodoc", "attribute_types"]\n'
        'autodoc_default_options = {"members": True}\n'
        'autodoc_typehints = "description"\n',
        "utf-8",
    )

    app = SphinxTestApp("text", srcdir=tmp_path)
    app.build()
    app.cleanup()

    text = (app.outdir / "index.txt").read_text("utf-8")
    assert text.count("float") == 1
    assert "width: float" in text
    assert "Authored text." in text
    assert "Authored result." in text
    assert "times --" not in text
    assert "bytes" not in text
