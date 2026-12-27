import pytest


@pytest.fixture
def reader(tmp_path, copy_plugin):
    """Return a plugin folder that finds the sample page's first word."""
    return copy_plugin("reader", tmp_path)


def test_a_working_plugin_passes_every_step(run_command, reader):
    done = run_command("check", reader)

    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count("passed") == 4
    assert "found 1 of the 13 words" in done.stdout


@pytest.mark.parametrize(
    ("setting", "step", "message"),
    [
        ("shift=500", "Sample pages  passed", "1 words are in the wrong place"),
        ("shift=-140", "Sample pages  passed", "1 box crosses the edge of the page"),
        ("shift=5000", "Sample pages  failed", "outside the page"),
        ("shift=5000", "Book files    skipped", ""),
        ("disk_full=true", "Book files    failed", "no space left"),
        ("ink=maybe", "Settings      failed", "'ink' must be true or false"),
    ],
)
def test_a_setting_is_tried_on_the_sample_page(
    run_command, reader, setting, step, message
):
    done = run_command("check", reader, "--set", setting)

    assert step in done.stdout
    assert message in done.stdout


def test_a_plugin_that_cannot_load_shows_what_it_printed(run_command, reader):
    with (reader / "plugin.py").open("a") as file:
        file.write("\nraise SystemExit('no language data')\n")

    done = run_command("check", reader)

    assert done.returncode == 1
    assert "exit code 1" in done.stdout
    assert "no language data" in done.stdout
    assert "Sample pages  skipped" in done.stdout
