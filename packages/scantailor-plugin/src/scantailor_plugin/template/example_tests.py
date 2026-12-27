"""Call the plugin's functions as plain Python."""

from plugin import Settings, find_words
from scantailor_plugin.check import sample_page


def test_words_are_found_on_the_sample_page() -> None:
    """The sample page holds three lines of English text."""
    with sample_page() as page:
        lines = find_words(page, Settings())

    assert lines
