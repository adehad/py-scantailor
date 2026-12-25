import json

from scantailor_plugin.manifest import API_VERSION, MANIFEST_NAME


def test_the_plugin_says_hello_before_any_page_and_ends_when_input_closes(ask):
    done = ask()

    (hello,) = done.messages
    assert hello == {"type": "hello", "api": API_VERSION}
    assert done.code == 0


def test_printed_text_goes_to_the_log_and_not_into_the_messages(ask):
    done = ask("one")

    assert [m["type"] for m in done.messages] == ["hello", "words"]
    assert "printed while loading" in done.log
    assert "printed for a page" in done.log


def test_a_program_the_plugin_starts_can_neither_reply_nor_read_requests(ask):
    done = ask("child", "next")

    assert [m["type"] for m in done.messages] == ["hello", "words", "words"]
    assert "from a child" in done.log


def test_a_failed_page_reports_its_reason_and_the_next_page_still_works(ask):
    done = ask("crash", "invalid", "بِسْمِ")

    crash, invalid, good = done.messages[1:]
    assert (crash["type"], crash["request"]) == ("error", 0)
    assert crash["message"] == "RuntimeError: no engine"
    assert (invalid["type"], invalid["request"]) == ("error", 1)
    assert "invalid lines" in invalid["message"]
    assert good["request"] == 2
    assert good["lines"][0]["words"][0]["text"] == "بِسْمِ"


def test_a_plugin_whose_settings_changed_since_the_build_does_not_start(
    plugin_folder, run_command
):
    run_command("build", plugin_folder)
    code = plugin_folder / "plugin.py"
    code.write_text(code.read_text("utf-8").replace("hello", "bye"), encoding="utf-8")

    done = run_command("serve", plugin_folder)

    assert done.returncode == 1
    assert "the manifest does not match plugin.py" in done.stderr


def test_a_manifest_and_a_request_from_a_newer_package_are_read(
    plugin_folder, run_command
):
    run_command("build", plugin_folder)
    path = plugin_folder / MANIFEST_NAME
    manifest = json.loads(path.read_text("utf-8")) | {"homepage": "x"}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    page = {"image": "p", "width": 9, "height": 9, "dpi_x": 1, "dpi_y": 1, "number": 7}
    request = {"type": "page", "request": 0, "page": page, "settings": {}, "book": "b"}

    done = run_command("serve", plugin_folder, text=json.dumps(request) + "\n")

    assert [json.loads(m)["type"] for m in done.stdout.splitlines()] == [
        "hello",
        "words",
    ]
