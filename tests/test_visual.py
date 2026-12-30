"""The picture and the report of this library, drawn from ordinary, empty, large and hostile data."""

import json

from test_report import EVIL, check

from brillq_fuse import Limits, Prices, visual
from brillq_fuse.cli import main
from brillq_fuse.replay import Event, Usage, replay


def both(events, limits=None, prices=None):
    result = replay(events, limits or Limits(), prices)
    stage, html = visual.draw(result, events, prices), visual.report(result, events, prices)
    check(stage, html)
    return stage.svg("light"), html


def calls(count, tokens=100):
    return [Event("llm", model="m", usage=Usage(tokens, 5)) for _ in range(count)]


def test_a_stopped_run_shows_where_and_what_was_saved():
    picture, html = both(calls(30), Limits(max_total_tokens=500))
    assert "Stopped at event" in picture and "never spent" in picture
    assert html.count("<tr>") > 5


def test_a_run_within_the_limits():
    picture, _ = both(calls(3))
    assert "within every limit" in picture and "never spent" not in picture


def test_costs_are_drawn_when_prices_are_known():
    picture, _ = both(calls(30, 10**6), Limits(max_cost=2.0), Prices({"m": (1.0, 2.0)}))
    assert "of the cost" in picture


def test_empty_single_huge_and_hostile_runs():
    both([])
    both([Event("tool", name=EVIL.replace("\ud800", ""), result=EVIL.replace("\ud800", ""))])
    both(calls(30), Limits(max_total_tokens=1))
    picture, _ = both(calls(3000, 10**9), Limits(max_steps=2990))
    assert "T</text>" in picture  # trillions, short enough for the axis


def test_replay_saves_the_report(tmp_path, capsys):
    run = tmp_path / "run.jsonl"
    run.write_text("\n".join(json.dumps({"type": "llm", "model": "m", "usage": {"input_tokens": 90, "output_tokens": 9}}) for _ in range(9)), encoding="utf-8")
    assert main(["replay", str(run), "--max-steps", "4", "--json", "--report", str(tmp_path / "r.html")]) == 1
    json.loads(capsys.readouterr().out)  # the report does not disturb the JSON output
    assert "Stopped at event" in (tmp_path / "r.html").read_text(encoding="utf-8")
