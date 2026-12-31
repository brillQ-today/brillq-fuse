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


def test_a_stopped_run_shows_where_and_what_could_be_saved():
    picture, html = both(calls(30), Limits(max_total_tokens=500))
    assert "A stop at event 5 of 30 would save 83% of the tokens." in picture and "a potential saving" in picture
    assert "2,625 could be saved" in picture and "with the fuse" in picture and "as recorded" in picture
    assert html.count("<tr>") > 5


def test_a_run_within_the_limits():
    picture, _ = both(calls(3))
    assert "within every limit" in picture and "could be saved" not in picture and ">replay of a recorded run<" in picture


def test_a_stop_that_saves_nothing_or_very_little():
    picture, _ = both(calls(5), Limits(max_total_tokens=500))
    assert "A stop at event 5 of 5 would save nothing." in picture
    picture, _ = both([*calls(1000), *calls(1, 5)], Limits(max_total_tokens=104_999))
    assert "would save less than 1% of the tokens." in picture
    picture, _ = both([*calls(1), *calls(1000)], Limits(max_total_tokens=100))
    assert "would save more than 99% of the tokens." in picture
    tools = [Event("tool", name="a", args={"n": n}, result=n) for n in range(9)]
    picture, _ = both(tools, Limits(max_tool_calls=8))
    assert "A stop at event 9 of 9 would save 1 call." in picture


def test_calls_that_overlap_are_drawn_below_each_other():
    crowd = [Event("llm", 10.0 + n, "m", Usage(100, 5), start=float(n)) for n in range(12)]
    picture, html = both(crowd, Limits(max_total_tokens=300))
    assert "in the order in which they ended" in picture and "9 calls under way" in picture
    assert html.count("counts as spent") == 9


def test_costs_are_drawn_when_prices_are_known():
    picture, _ = both(calls(30, 10**6), Limits(max_cost=2.0), Prices({"m": (1.0, 2.0)}))
    assert "of the cost" in picture
    picture, _ = both(calls(30), Limits(max_total_tokens=500), Prices({"another": (1.0, 2.0)}))
    assert "of the tokens" in picture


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
    assert "A stop at event 5 of 9 would save" in (tmp_path / "r.html").read_text(encoding="utf-8")
