"""What a fuse reports from production: what was spent after the trip, which calls it refused, and the sums of many runs."""

from __future__ import annotations

import contextlib
import io
import json
import xml.dom.minidom

import pytest
from test_report import EVIL, check

from brillq_fuse import Fuse, FuseTripped, Limits, Prices, Usage, replay, sum_reports, visual
from brillq_fuse.cli import main
from brillq_fuse.replay import Event

PRICES = {"m": (1.0, 2.0)}
NOTHING = {"model_calls": 0, "tool_calls": 0, "total_tokens": 0, "cost": 0}


def polling(rounds, **options):
    """An agent that asks for the same order again and again, each time with a longer conversation."""
    fuse = Fuse(prices=PRICES, **options)
    try:
        for number in range(rounds):
            fuse.before_llm()
            fuse.record_llm(usage=Usage(1000 * (number + 1), 100), model="m")
            fuse.after_tool(fuse.before_tool("status", {"order": 7}), result="pending")
    except FuseTripped:
        pass
    return fuse


def test_a_watching_fuse_measures_what_is_spent_after_the_trip():
    report = polling(9, raise_on_trip=False).report()
    assert report["trip"]["reason"] == "no_progress" and report["tool_calls"] == 9 and report["refused_calls"] == 0
    assert report["after_trip"] == {"model_calls": 4, "tool_calls": 4, "total_tokens": 6000 + 7000 + 8000 + 9000 + 400, "cost": pytest.approx(0.0308)}
    events = [event for number in range(9) for event in (
        Event("llm", model="m", usage=Usage(1000 * (number + 1), 100)), Event("tool", name="status", args={"order": 7}, result="pending"))]
    potential = replay(events, Limits(), Prices(PRICES)).saved  # what a replay of the same run expects
    assert {**report["after_trip"], "seconds": None} == potential


def test_a_fuse_that_stops_counts_the_calls_it_refuses():
    fuse = polling(9)
    assert fuse.report()["refused_calls"] == 0  # the program has ended the run at the trip
    for call in (fuse.before_llm, lambda: fuse.before_tool("other"), fuse.tool(lambda: 1, name="other"), fuse.watch(lambda: 1)):
        with pytest.raises(FuseTripped):
            call()
    report = fuse.report()
    assert report["refused_calls"] == 4 and report["after_trip"] == NOTHING and report["steps"] == report["tool_calls"] == 5
    with pytest.raises(FuseTripped):  # recorded without asking first: it was spent, so the report says so
        fuse.record_llm(usage=Usage(500, 0), model="m")
    assert fuse.report()["after_trip"] == {"model_calls": 1, "tool_calls": 0, "total_tokens": 500, "cost": 0.0005}


def test_what_is_under_way_at_the_trip_is_not_spent_after_it():
    fuse = Fuse(Limits(max_tool_calls=1), raise_on_trip=False)
    before = fuse.before_tool("a")
    within = fuse.before_tool("b")  # no room: this one trips the fuse, which only watches
    fuse.after_tool(before)
    assert fuse.report()["after_trip"] == {**NOTHING, "tool_calls": 1}  # the second one alone, from its beginning on
    fuse.after_tool(within)
    assert fuse.tool_calls == 2 and fuse.report()["after_trip"] == {**NOTHING, "tool_calls": 1}


def test_a_team_reports_what_its_sub_agents_spend_after_their_trip():
    team = Fuse(prices=PRICES, raise_on_trip=False)
    looping, working = team.child("a", Limits(max_steps=1)), team.child("b")
    for fuse in (looping, working, looping, working, looping):
        fuse.record_llm(usage=Usage(1000, 0), model="m")
    assert looping.trip.reason == "steps" and team.trip is None and not team.tripped and not working.tripped
    after = {"model_calls": 1, "tool_calls": 0, "total_tokens": 1000, "cost": 0.001}
    assert looping.report()["after_trip"] == team.report()["after_trip"] == after and working.report()["after_trip"] == NOTHING
    assert team.report()["tripped_children"] == ["run/a"] and looping.report()["parent"] == "run"


def reports():
    """Two watched runs, one with a loop; three guarded ones, one with a loop and one with a loop in a sub-agent; and a report of a child."""
    stopped, team = polling(9), Fuse(prices=PRICES)
    for _ in range(3):
        with pytest.raises(FuseTripped):
            stopped.before_llm()
    child = team.child("a", Limits(max_steps=0))
    with pytest.raises(FuseTripped):
        child.before_llm()
    return [fuse.report() for fuse in (polling(9, raise_on_trip=False), polling(2, raise_on_trip=False), stopped, polling(2), team, child)]


def test_the_sums_keep_the_two_kinds_apart():
    sums = sum_reports(reports())
    watched, guarded = sums["watched"], sums["guarded"]
    assert (watched["runs"], watched["tripped"], watched["reasons"]) == (2, 1, {"no_progress": 1})
    assert watched["spent_after_trip"] == {"model_calls": 4, "tool_calls": 4, "total_tokens": 30_400, "cost": pytest.approx(0.0308)}
    assert watched["spent"] == {"model_calls": 11, "tool_calls": 11, "total_tokens": 49_100, "cost": pytest.approx(0.0502)}
    assert (guarded["runs"], guarded["tripped"], guarded["reasons"]) == (3, 2, {"no_progress": 1, "in a sub-agent": 1})
    assert guarded["refused_calls"] == 4 and guarded["spent_after_trip"] == NOTHING
    assert guarded["spent_in_tripped_runs"] == {"model_calls": 5, "tool_calls": 5, "total_tokens": 15_500, "cost": pytest.approx(0.016)}
    assert sums["reports_of_children"] == 1 and (sums["unpriced_models"], sums["unmetered_calls"]) == ([], 0)
    assert sum_reports([])["watched"]["runs"] == 0


@pytest.mark.filterwarnings("ignore:no price", "ignore:a model call has no usage")
def test_the_sums_name_what_has_no_price_or_no_usage():
    fuse = Fuse(Limits(max_cost=9), PRICES)
    fuse.record_llm(usage=Usage(5, 5), model="free")
    fuse.record_llm(model="m")
    sums = sum_reports([fuse.report()] * 2)
    assert (sums["unpriced_models"], sums["unmetered_calls"]) == (["free"], 2)
    picture, html = draw(*[fuse.report()] * 2)
    assert "Calls without price or usage are left out." in picture
    assert "No price for" in html and "Model calls without usage" in html
    assert "left out" not in draw(polling(2).report())[0]


@pytest.mark.parametrize("wrong", [{}, [], "text", 7, None, {"parent": None}, {**Fuse().report(), "usage": 5}])
def test_what_is_no_report_is_named(wrong):
    with pytest.raises(ValueError, match="report 2 is not one that fuse"):
        sum_reports([Fuse().report(), wrong])


def test_the_command_adds_up_a_file_of_reports(tmp_path, capsys, monkeypatch):
    lines = "\n".join(map(json.dumps, reports())) + "\n\n"
    path = tmp_path / "reports.jsonl"
    path.write_text(lines, encoding="utf-8")
    assert main(["savings", str(path)]) == 0
    assert capsys.readouterr().out == """\
5 runs. Costs are in the currency of your price list.
Watched (the fuse takes notes, the run goes on): 1 of 2 runs tripped (no_progress 1).
  Spent after the trip, measured: 4 model calls, 4 tool calls, 30,400 tokens, cost 0.0308.
  Spent in all watched runs: 11 model calls, 11 tool calls, 49,100 tokens, cost 0.0502.
Guarded (the fuse stops the run): 2 of 3 runs tripped (no_progress 1, in a sub-agent 1).
  Spent in the runs that tripped: 5 model calls, 5 tool calls, 15,500 tokens, cost 0.0160.
  Calls refused: 4. What they would have cost is not known.
Reports of child fuses left out, because their team's report holds what they spent: 1
"""
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(lines.encode("utf-8-sig"))))
    assert main(["savings", "-", "--json", "--report", str(tmp_path / "r.html")]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(sum_reports(reports())))
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    for words in ("1 of 2 watched runs tripped and cost 0.0308 after that.", "never added together", "3 refused", "4 calls refused:", "no trip", "run/a"):
        assert words in page
    assert main(["savings", str(path), "--report", str(tmp_path / "r.svg")]) == 0
    xml.dom.minidom.parse(str(tmp_path / "r.svg"))


def test_the_command_says_what_was_spent_although_the_fuse_had_tripped(tmp_path, capsys):
    fuse = Fuse(Limits(max_steps=1))
    for _ in range(3):
        with contextlib.suppress(FuseTripped):
            fuse.record_llm(usage=Usage(10, 0))  # never asks before the call
    (tmp_path / "r.jsonl").write_text(json.dumps(fuse.report()), encoding="utf-8")
    assert main(["savings", str(tmp_path / "r.jsonl")]) == 0
    said = capsys.readouterr().out
    assert "Spent after the trip all the same: 1 model call, 0 tool calls, 10 tokens, cost 0.0000. A call that is only recorded" in said
    assert "Watched" not in said
    (tmp_path / "r.jsonl").write_text(json.dumps(Fuse(raise_on_trip=False).report()), encoding="utf-8")
    assert main(["savings", str(tmp_path / "r.jsonl")]) == 0
    said = capsys.readouterr().out
    assert "0 of 1 runs tripped." in said and "Guarded" not in said


@pytest.mark.parametrize("text, message", [
    ("", "no report of a run in "), (json.dumps(Fuse(parent=Fuse()).report()), ", only reports of child fuses"),
    ("{}\n{x", "line 2 is not valid JSON"), ("7", "report 1 is not one that fuse.report() gives")])
def test_a_file_without_reports_is_explained(tmp_path, capsys, text, message):
    (tmp_path / "r.jsonl").write_text(text, encoding="utf-8")
    assert main(["savings", str(tmp_path / "r.jsonl")]) == 2
    out, error = capsys.readouterr()
    assert message in error and out == "" and error.count("\n") == 1


def draw(*found):
    sums = sum_reports(found)
    stage, html = visual.draw_savings(sums, found), visual.report_savings(sums, found)
    check(stage, html)
    return stage.svg("light"), html


def test_the_picture_of_many_runs():
    picture, html = draw(*reports())
    assert "watched runs" in picture and "4 calls refused" in picture and "really spent" in picture and html.count("<tr>") == 6
    picture, _ = draw(polling(2).report(), polling(2, raise_on_trip=False).report())
    assert "There was no trip in 2 runs." in picture and picture.count("nothing to report") == 2
    picture, _ = draw(polling(9).report())
    assert "The fuse stopped 1 of 1 guarded runs." in picture and "Watched: no runs" in picture
    free = Fuse(Limits(max_steps=1), raise_on_trip=False)
    for _ in range(5):
        free.record_llm(usage=Usage(10**9, 0))
    picture, _ = draw(free.report())
    assert "1 of 1 watched runs tripped and used 3.0B tokens after that." in picture and "Guarded: no runs" in picture


def test_the_picture_with_hostile_names_and_many_runs():
    name = EVIL.replace("\ud800", "")
    picture, html = draw(*[polling(6 + number % 5, name=name, raise_on_trip=number % 2 == 0).report() for number in range(30)], *[
        Fuse(name=name).report()] * 200)
    assert "and 9 more" in picture and "more" in html
