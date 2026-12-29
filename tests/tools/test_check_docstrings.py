"""The docstring check flags text that belongs under an attribute or in a reference."""

import importlib.util
import pathlib
import textwrap
from types import ModuleType

import pytest

_TOOL = pathlib.Path(__file__).resolve().parents[2] / "tools" / "check_docstrings.py"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """``tools/check_docstrings.py``, imported by path: ``tools/`` is no package."""
    spec = importlib.util.spec_from_file_location("check_docstrings", _TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _codes(checker: ModuleType, source: str) -> list[tuple[int, str]]:
    findings = checker.check_source(pathlib.Path("x.py"), textwrap.dedent(source))
    return [(finding.line, finding.code) for finding in findings]


@pytest.mark.parametrize(
    "listing",
    [
        "Attributes:\n        other: Set in a method.",
        "Args:\n        size (int): In pixels.",
        "Signals:\n        size: In pixels.",
        "size: In pixels.",
        "- ``size``: In pixels.",
    ],
)
def test_attributes_listed_in_a_class_docstring_are_flagged(checker, listing):
    source = f'class A:\n    """An A.\n\n    {listing}\n    """\n\n    size: int\n'

    assert [code for _, code in _codes(checker, source)] == ["STD001"]


def test_an_attribute_on_the_first_line_of_a_class_docstring_is_flagged(checker):
    source = 'class A:\n    """size: In pixels."""\n\n    size: int\n'

    assert _codes(checker, source) == [(2, "STD001")]


def test_constructor_arguments_that_are_no_class_attributes_pass(checker):
    source = '''
        class A:
            """An A.

            Args:
                size (int): In pixels.
            """

            def __init__(self, size):
                self._size = size
    '''

    assert _codes(checker, source) == []


@pytest.mark.parametrize(
    "variable",
    ["LIMIT = 3", "LIMIT: int = 3", "type Limit = int", "A = B = 3", "A, B = 3, 4"],
)
def test_a_comment_above_a_variable_is_flagged_at_its_first_line(checker, variable):
    module = f"# The most pages\n# of a job.\n{variable}\n"
    in_class = f"class A:\n    # The most pages.\n    {variable}\n"

    assert _codes(checker, module) == [(1, "STD002")]
    assert _codes(checker, in_class) == [(2, "STD002")]


def test_a_comment_after_the_value_of_a_variable_is_flagged(checker):
    assert _codes(checker, 'LIMIT = "é#"  # The most.\n') == [(1, "STD002")]


@pytest.mark.parametrize("header", ["if WINDOWS:", "try:\n    pass\nexcept OSError:"])
def test_a_comment_on_a_variable_inside_a_module_level_block_is_flagged(
    checker, header
):
    source = f"{header}\n    # The most.\n    LIMIT = 3\n"

    assert [code for _, code in _codes(checker, source)] == ["STD002"]


@pytest.mark.parametrize(
    ("first_line", "codes"),
    [
        ("Pages: the most.", ["STD004"]),
        ("\n    Pages: the most.", ["STD004"]),
        ("The most a :class:`Path` or ``a: b`` holds.", []),
    ],
)
def test_a_colon_passes_only_inside_a_reference_or_a_literal(
    checker, first_line, codes
):
    in_class = f'class A:\n    x: int\n    """{first_line}"""\n'
    in_method = f'def f(self):\n    self.x = 3\n    """{first_line}"""\n'

    for source in (in_class, in_method):
        assert [code for _, code in _codes(checker, source)] == codes


@pytest.mark.parametrize(
    "source",
    [
        "LIMIT = 3  # noqa: N816\n",
        'LIMIT = 3\n"""The most."""  # noqa: E501\n',
        "# noqa: E501\nLIMIT = 3\n",
        "# npd: ok a small table\nLIMIT = 3\n",
        "# -- Limits ------\nLIMIT = 3\n",
        "# Limits\n\nLIMIT = 3\n",
        "# Explains the call.\nprint(3)\n",
        "def f():\n    # A step.\n    limit = 3\n",
        "# Fills the table.\ntable[0] = 3\n",
    ],
)
def test_directives_dividers_and_comments_on_steps_pass(checker, source):
    assert _codes(checker, source) == []


@pytest.mark.parametrize(
    "name",
    ["helper", "helper()", "LIMIT", "Page.size", "A", "Later", "Alias", "zones.Zone"],
)
def test_own_names_in_double_backticks_are_flagged(checker, name):
    source = f'''
        from typing import TYPE_CHECKING

        import scantailor.core.zones as zones
        from scantailor.core.models import PageId as Page
        if TYPE_CHECKING:
            from .later import Later

        type Alias = int
        LIMIT = 3
        """At most what ``{name}`` gives."""

        def helper(): ...

        class A: ...
    '''

    assert _codes(checker, source) == [(11, "STD003")]


@pytest.mark.parametrize(
    "literal", ["None", "np.ndarray", "Path", "page", "helper(3)", "helper=3", "local"]
)
def test_other_literals_in_double_backticks_pass(checker, literal):
    source = f'''
        from pathlib import Path

        def helper(): ...

        def page(): ...

        def f(page):
            """Read ``{literal}``."""
            local = page
    '''

    assert _codes(checker, source) == []


def test_a_name_is_code_again_after_the_function_it_is_a_parameter_of(checker):
    source = '''
        def page(): ...

        def f(page): ...

        def g():
            """Call ``page``."""
    '''

    assert _codes(checker, source) == [(7, "STD003")]


def test_a_constructor_parameter_passes_in_the_class_docstring_only(checker):
    source = '''
        def page(): ...

        class A:
            """Shows ``page``."""

            def __init__(self, page): ...

            def f(self):
                """Call ``page``."""
    '''

    assert _codes(checker, source) == [(10, "STD003")]


def test_findings_that_print_the_same_appear_once(checker):
    twice = 'def run(): ...\n"""Either ``run`` or ``run``."""{}\n'

    assert _codes(checker, twice.format("")) == [(2, "STD003")]
    assert _codes(checker, twice.format("  # doc: ok")) == [(2, "STD000")]


def test_a_suppression_needs_a_reason(checker):
    comment = "# doc: ok{}\n# About every constant below.\nLIMIT = 3\n"
    docstring = 'def run(): ...\n"""The ``run`` command."""  # doc: ok{}\n'

    for source, line in ((comment, 1), (docstring, 2)):
        assert _codes(checker, source.format(" a command")) == []
        assert _codes(checker, source.format("")) == [(line, "STD000")]


def test_a_suppression_quoted_in_a_docstring_silences_nothing(checker):
    source = 'def run(): ...\n"""The ``run`` command, # doc: ok quoted."""\n'

    assert _codes(checker, source) == [(2, "STD003")]


def test_a_suppression_without_a_reason_is_flagged_where_nothing_else_is(checker):
    assert _codes(checker, "print(3)  # doc: ok\n") == [(1, "STD000")]


def test_main_exits_non_zero_and_prints_each_finding(checker, tmp_path, capsys):
    bad = tmp_path / "bad.py"
    bad.write_text("# The most pages.\nLIMIT = 3\n", encoding="utf-8")
    good = tmp_path / "good.py"
    good.write_text('LIMIT = 3\n"""The most pages."""\n', encoding="utf-8")

    assert checker.main([str(good)]) == 0
    assert checker.main([str(tmp_path)]) == 1
    assert capsys.readouterr().out == (
        f"{bad.as_posix()}:1: STD002 put this in a docstring under LIMIT\n"
    )
