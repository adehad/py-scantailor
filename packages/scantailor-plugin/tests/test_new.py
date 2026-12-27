import os
import re
import subprocess
import sys
from pathlib import Path

import scantailor_plugin
from scantailor_plugin.new import TEMPLATE

PACKAGE = Path(__file__).resolve().parents[1]


def test_a_new_plugin_is_named_after_its_folder_and_passes_check_and_its_own_test(
    tmp_path, run_command
):
    folder = tmp_path / "My OCR_2"

    assert run_command("new", folder).returncode == 0

    done = run_command("check", folder)
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'id="my-ocr-2", name="My ocr 2"' in (folder / "plugin.py").read_text("utf-8")
    assert 'name = "my-ocr-2"' in (folder / "pyproject.toml").read_text("utf-8")
    source = str(Path(scantailor_plugin.__file__).parents[1])
    tests = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": source},
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert "1 passed" in tests.stdout


def test_a_folder_with_a_file_in_it_is_left_alone(tmp_path, run_command):
    (tmp_path / "notes.txt").touch()

    done = run_command("new", tmp_path)

    assert done.returncode == 1
    assert "is not empty" in done.stderr
    assert [file.name for file in tmp_path.iterdir()] == ["notes.txt"]


def test_the_readme_shows_the_plugin_that_new_writes():
    readme = (PACKAGE / "README.md").read_text(encoding="utf-8")
    (example, *_) = re.findall(r"```python\n(.*?)```", readme, re.DOTALL)

    assert example == TEMPLATE.joinpath("plugin.py").read_text(encoding="utf-8")
