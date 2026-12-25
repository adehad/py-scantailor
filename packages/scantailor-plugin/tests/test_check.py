import json
import sys

import pytest

from scantailor_plugin.check import check_files, check_imports
from scantailor_plugin.manifest import read_manifest, write_manifest

READER = """
from scantailor_plugin import Box, Line, PluginSettings, Word, WordsPlugin


class Settings(PluginSettings):
    shift: int = 0
    ink: bool = True


plugin = WordsPlugin(id="reader", name="Reader", version="1", settings=Settings)


@plugin.on_page
def find_words(page, settings):
    if "words" not in page.image.name:
        return []
    left = 130 + settings.shift
    box = Box(left=left, top=130, right=left + 70, bottom=170)
    return [Line(words=[Word(text="The", box=box)])]
"""


@pytest.fixture
def write(tmp_path):
    """Return a function that writes files into a plugin folder."""

    def write_files(**files):
        for name, text in files.items():
            path = tmp_path / name.replace("__", "/").replace("_toml", ".toml")
            path = path if path.suffix else path.with_suffix(".py")
            path.parent.mkdir(exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return tmp_path

    return write_files


@pytest.fixture
def reader(write, run_command):
    """Return a plugin folder that finds the sample page's first word."""
    folder = write(plugin=READER)
    assert run_command("build", folder).returncode == 0
    return folder


def problems(findings):
    """Return each finding as its level, file name, line and message."""
    return [(f.level, f.file and f.file.name, f.line, f.message) for f in findings]


def test_a_working_plugin_passes_every_step(run_command, reader):
    done = run_command("check", reader)

    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count("passed") == 4
    assert "found 1 of the 13 words" in done.stdout


@pytest.mark.parametrize(
    ("setting", "step", "message"),
    [
        ("shift=500", "Sample pages  passed", "1 words are in the wrong place"),
        ("shift=5000", "Sample pages  failed", "outside the page"),
        ("ink=maybe", "Start         failed", "'ink' must be true or false"),
    ],
)
def test_a_setting_is_tried_on_the_sample_page(
    run_command, reader, setting, step, message
):
    done = run_command("check", reader, "--set", setting)

    assert step in done.stdout
    assert message in done.stdout


def test_a_manifest_that_differs_from_the_code_fails_the_start(run_command, reader):
    manifest = read_manifest(reader)
    write_manifest(manifest.model_copy(update={"settings": []}), reader)

    done = run_command("check", reader)

    assert done.returncode == 1
    assert "manifest does not match plugin.py" in done.stdout
    assert "Sample pages  skipped" in done.stdout


def test_a_plugin_that_cannot_load_shows_what_it_printed(run_command, reader):
    with (reader / "plugin.py").open("a") as file:
        file.write("\nraise SystemExit('no language data')\n")

    done = run_command("check", reader)

    assert "exit code 1" in done.stdout
    assert "no language data" in done.stdout


def test_files_step_names_the_line_of_a_syntax_error_and_the_missing_manifest(write):
    folder = write(plugin="import json\ndef broken(:\n")

    missing, syntax = problems(check_files(folder))

    assert "python -m scantailor_plugin build" in missing[3]
    assert syntax[:3] == ("error", "plugin.py", 2)


def test_importing_the_application_is_an_error_even_in_a_helper_module(write):
    folder = write(
        plugin="from tools import page", tools__page="import scantailor.core"
    )

    assert ("error", "page.py", 1) in [p[:3] for p in problems(check_files(folder))]


def test_a_missing_module_is_found_inside_a_function(write):
    folder = write(plugin="def find_words():\n    import no_such_module\n")

    assert problems(check_imports(folder)) == [
        ("error", "plugin.py", 2, "'no_such_module' is not installed")
    ]


def test_a_missing_module_the_code_handles_is_a_warning(write):
    folder = write(
        plugin="try:\n    import no_such_module\nexcept ImportError:\n    pass\n"
    )

    assert [p[:3] for p in problems(check_imports(folder))] == [
        ("warning", "plugin.py", 2)
    ]


@pytest.mark.parametrize(
    ("code", "level"),
    [
        ("try:\n    import helper\nexcept ImportError:\n    pass\n", "warning"),
        (
            "try:\n    import helper\nexcept ImportError:\n    pass\nimport helper\n",
            "error",
        ),
    ],
    ids=["only optional", "also needed"],
)
def test_a_module_missing_from_a_helper_matters_when_the_helper_is_needed(
    write, code, level
):
    folder = write(plugin=code, helper="import no_such_module\n")

    assert [p[:2] for p in problems(check_imports(folder))] == [(level, "helper.py")]


@pytest.mark.parametrize(
    "test", ["sys.platform == 'win32'", "sys.version_info < (3, 11)", "os.name == 'nt'"]
)
def test_a_module_missing_for_some_platforms_only_is_a_warning(write, test):
    folder = write(plugin=f"import os, sys\nif {test}:\n    import no_such_module\n")

    assert [p[0] for p in problems(check_imports(folder))] == ["warning"]


def test_a_folder_that_holds_only_packages_can_be_imported_from(tmp_path):
    package = tmp_path / "tools" / "page"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (tmp_path / "plugin.py").write_text("import tools.page\n", encoding="utf-8")

    assert check_imports(tmp_path) == []


def test_dependencies_that_are_not_texts_are_reported(tmp_path):
    (tmp_path / "plugin.py").touch()
    (tmp_path / "pyproject.toml").write_text("[project]\ndependencies = [42]\n")

    (finding,) = check_imports(tmp_path)

    assert "dependencies must be a list of texts" in finding.message


def test_imports_that_work_are_not_reported(write):
    folder = write(
        plugin=(
            "import os.path\n"
            "import xml.etree.ElementTree\n"
            "from typing import TYPE_CHECKING\n"
            "from tools.page import size\n"
            "if TYPE_CHECKING:\n    import no_such_module\n"
        ),
        tools__page="from . import shapes\nfrom .shapes import box\n",
        tools__shapes="",
    )

    assert check_imports(folder) == []


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("import tools.pgae", "cannot find 'tools.pgae' in the plugin folder"),
        ("from .tools import page", "cannot find '.tools' in the plugin folder"),
    ],
)
def test_a_wrong_import_of_the_plugins_own_module_is_an_error(write, code, message):
    folder = write(plugin=code, tools__page="")

    assert problems(check_imports(folder)) == [("error", "plugin.py", 1, message)]


def test_a_misspelt_submodule_is_reported_without_running_its_package(
    write, monkeypatch
):
    monkeypatch.delitem(sys.modules, "pydantic.v1", raising=False)
    folder = write(plugin="import pydantic.v1.nothing")

    assert "cannot find 'pydantic.v1.nothing'" in check_imports(folder)[0].message
    assert "pydantic.v1" not in sys.modules


DECLARING = (
    "# /// script\n# dependencies = [\n#   {}\n# ]\n# ///\nimport pydantic, pytest\n"
)


@pytest.mark.parametrize(
    "files",
    [
        {"plugin": DECLARING.format("'numpy'")},
        {
            "plugin": DECLARING.format("'pytest'"),
            "pyproject_toml": "[project]\ndependencies = ['numpy>=2']",
        },
    ],
    ids=["inline", "pyproject comes first"],
)
def test_an_installed_package_that_is_not_declared_is_an_error(write, files):
    (finding,) = check_imports(write(**files))

    assert finding.level == "error"
    assert "Add 'pytest' to the plugin's dependencies" in finding.message


@pytest.mark.parametrize("need", ["'PyTest>=2'", "'pytest[dev]; os_name'"])
def test_a_declared_package_is_accepted_however_it_is_written(write, need):
    assert check_imports(write(plugin=DECLARING.format(need))) == []


def test_a_missing_manifest_is_reported_as_json_when_settings_are_given(
    tmp_path, run_command
):
    (tmp_path / "plugin.py").touch()

    done = run_command("check", "--json", "--set", "word=x", tmp_path)

    steps = json.loads(done.stdout)["steps"]
    assert (steps[0]["name"], steps[0]["status"]) == ("Files", "failed")
