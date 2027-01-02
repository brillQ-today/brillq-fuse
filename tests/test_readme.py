"""The Python examples of the README and of the skill run as they are printed."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

from brillq_fuse.savings import load_reports

ROOT = Path(__file__).resolve().parent.parent


def blocks(name):
    """The Python code of a document, without the indentation of a list."""
    found = re.findall(r"(?ms)^( *)```python\n(.*?)^ *```", (ROOT / name).read_text(encoding="utf-8"))
    return [re.sub(rf"(?m)^{indent}", "", code) for indent, code in found]


class Model:
    """Stands in for the client of a provider. It is done after so many answers."""

    def __init__(self, answers):
        self.answers, self.asked = answers, 0
        self.responses = self

    def __bool__(self):
        return self.asked >= self.answers

    def create(self, model, input):
        self.asked += 1
        return SimpleNamespace(model=model, usage=SimpleNamespace(input_tokens=20_000, output_tokens=500, total_tokens=20_500))


def test_the_examples_of_the_readme(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    run, by_hand, team, note, report = blocks("README.md")
    well = Model(3)
    names = {"client": well, "done": well, "messages": []}
    exec(run, names)
    assert well.asked == 3 and capsys.readouterr().out == "" and names["fuse"].report()["usage"]["total_tokens"] == 61_500
    assert names["search"]("rain") is None and names["fuse"].report()["tool_calls"] == 1
    names |= {"send_email": lambda *about: "sent", "system_prompt": "You help.", "json": json}
    exec(by_hand, names)
    exec(note, names)
    said, added = re.search(r"(?m)^# (Remaining budget .*)$", note)[1], names["system_prompt"].partition("\n")[2]
    assert re.sub(r"[\d,.]*\d", "N", said) == re.sub(r"[\d,.]*\d", "N", added)
    exec(report, names)
    exec(report, names)
    assert len(load_reports((tmp_path / "reports.jsonl").read_text(encoding="utf-8"))) == 2
    exec(team, names)
    assert {child.name for child in (names["researcher"], names["writer"])} == {"run/researcher", "run/writer"}


def test_the_example_of_the_readme_stops_a_run_that_spends_too_much(capsys):
    endless = Model(1_000)
    exec(blocks("README.md")[0], {"client": endless, "done": endless, "messages": []})
    assert endless.asked == 10 and capsys.readouterr().out.startswith("total_tokens ")


def test_the_example_of_the_skill():
    code, = blocks("skills/brillq-fuse/SKILL.md")
    names = {}
    exec(code, names)
    assert (names["fuse"].limits.max_steps, names["fuse"].limits.max_seconds) == (40, 600)
