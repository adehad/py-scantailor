import json
import re

from scantailor_plugin.manifest import API_VERSION


def test_the_plugin_says_hello_before_any_page_and_ends_when_input_closes(ask):
    done = ask()

    (hello,) = done.messages
    assert (hello["type"], hello["api"]) == ("hello", API_VERSION)
    assert hello["manifest"]["id"] == "fake-ocr"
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
    assert re.fullmatch(
        r"plugin\.py:\d+ in find_words: RuntimeError: no engine", crash["message"]
    )
    assert (invalid["type"], invalid["request"]) == ("error", 1)
    assert "invalid lines" in invalid["message"]
    assert good["request"] == 2
    assert good["lines"][0]["words"][0]["text"] == "بِسْمِ"


def test_a_newer_scantailor_gets_an_answer_to_every_request(plugin_folder, run_command):
    page = {"image": "p", "width": 9, "height": 9, "dpi_x": 1, "dpi_y": 1, "mood": 7}
    unknown = {"type": "preview", "request": 1, "page": page}
    known = {"type": "page", "request": 2, "page": page, "settings": {}, "book": "b"}

    text = f"{json.dumps(unknown)}\n{json.dumps(known)}\n"
    done = run_command("serve", plugin_folder, text=text)

    _, refused, words = map(json.loads, done.stdout.splitlines())
    assert (refused["type"], refused["request"]) == ("error", 1)
    assert "does not know 'preview' requests" in refused["message"]
    assert (words["type"], words["request"]) == ("words", 2)


def test_a_folder_without_a_plugin_says_so_and_does_not_start(tmp_path, run_command):
    (tmp_path / "plugin.py").touch()

    done = run_command("serve", tmp_path)

    assert (done.returncode, done.stdout) == (1, "")
    assert "must create one plugin" in done.stderr
