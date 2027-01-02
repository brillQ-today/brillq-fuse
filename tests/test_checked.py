"""What is given to a fuse is checked when it is given: limits, prices, reports of runs and recordings. What cannot be
right is named in one line, and what a recording holds besides its calls is counted and said."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from fractions import Fraction

import pytest

from brillq_fuse import (
    Event,
    Fuse,
    FuseTripped,
    Limits,
    Price,
    Prices,
    Recording,
    Usage,
    load_events,
    replay,
    sum_reports,
    visual,
)
from brillq_fuse.cli import main

CALL = {"type": "llm", "model": "m", "usage": {"input_tokens": 1000, "output_tokens": 100}}
BREAKS = ["\n", "\r", "\r\n", "\u2028", "\u2029", "\x85", "\x0b", "\x0c"]


def lines(*events):
    return "\n".join(json.dumps(event) for event in events)


# Limits ---------------------------------------------------------------------------------------------------

BUDGETS = ["max_total_tokens", "max_input_tokens", "max_output_tokens", "max_steps", "max_tool_calls", "max_input_tokens_per_call"]


@pytest.mark.parametrize("name", BUDGETS)
@pytest.mark.parametrize("value", [-1, -3, 1.5, math.nan, math.inf, "40", True, [3]])
def test_a_budget_is_a_whole_number_from_0_on(name, value):
    with pytest.raises(ValueError, match=f"^{name} must be a whole number from 0 on, or None for no limit, not "):
        Limits(**{name: value})
    assert getattr(Limits(**{name: 0}), name) == 0 and getattr(Limits(**{name: None}), name) is None


@pytest.mark.parametrize("name", ["max_cost", "max_seconds"])
@pytest.mark.parametrize("value", [-0.5, math.nan, math.inf, -math.inf, "2", False])
def test_a_cost_and_a_time_are_numbers_from_0_on(name, value):
    with pytest.raises(ValueError, match=f"^{name} must be a number from 0 on, or None for no limit, not "):
        Limits(**{name: value})
    assert getattr(Limits(**{name: 0}), name) == 0 and getattr(Limits(**{name: 2.5}), name) == 2.5


@pytest.mark.parametrize("name", ["max_no_progress", "max_error_streak"])
@pytest.mark.parametrize("value", [0, -1, 2.0, math.nan, "4", True])
def test_a_loop_rule_needs_at_least_one_call(name, value):
    with pytest.raises(ValueError, match=f"^{name} must be a whole number from 1 on, or None for no limit, not "):
        Limits(**{name: value})
    assert getattr(Limits(**{name: 1}), name) == 1 and getattr(Limits(**{name: None}), name) is None


@pytest.mark.parametrize("limits, message", [
    ({"max_calls_per_tool": {"search": -1}}, "max_calls_per_tool must give each tool a whole number from 0 on"),
    ({"max_calls_per_tool": {"search": 2.5}}, "max_calls_per_tool must give each tool a whole number from 0 on"),
    ({"max_calls_per_tool": {7: 1}}, "max_calls_per_tool must give each tool a whole number from 0 on"),
    ({"max_calls_per_tool": ["search"]}, "max_calls_per_tool must give each tool a whole number from 0 on"),
    ({"may_repeat": 7}, "may_repeat must be the names of tools"),
    ({"may_repeat": ["wait", 7]}, "may_repeat must be the names of tools"),
    ({"warn_at": 80}, "warn_at must be a share of a budget from 0 to 1, like 0.8, not 80"),
    ({"warn_at": -0.1}, "warn_at must be a share of a budget from 0 to 1"),
    ({"warn_at": math.nan}, "warn_at must be a share of a budget from 0 to 1"),
    ({"warn_at": "0.8"}, "warn_at must be a share of a budget from 0 to 1"),
])
def test_the_other_limits_are_checked_too(limits, message):
    with pytest.raises(ValueError, match=message) as wrong:
        Limits(**limits)
    assert "\n" not in str(wrong.value)
    Limits(max_calls_per_tool={"search": 0}, may_repeat="wait", warn_at=0)
    Limits(may_repeat={"wait", "poll"}, warn_at=1)


def test_numbers_of_every_kind_are_kept_as_plain_ones():
    limits = Limits(max_cost=Decimal("0.5"), max_seconds=Fraction(5, 2), warn_at=Decimal("0.9"))
    assert [(type(value), value) for value in (limits.max_cost, limits.max_seconds, limits.warn_at)] == [(float, 0.5), (float, 2.5), (float, 0.9)]
    price = Price(Decimal("1.25"), Fraction(1, 2), cached_input=Decimal("0.125"))
    assert price == Price(1.25, 0.5, 0.125) and type(price.input) is float
    fuse = Fuse(limits, {"m": price})
    fuse.record_llm({"model": "m", "usage": {"input_tokens": 1000, "output_tokens": 100}})
    assert json.loads(json.dumps(fuse.report()))["cost"] == 0.0013
    for wrong in (Decimal("NaN"), Decimal("-1"), Decimal("Infinity"), Fraction(-1, 2), 1j):
        with pytest.raises(ValueError, match=r"^max_cost must be a number from 0 on"):
            Limits(max_cost=wrong)
        with pytest.raises(ValueError, match=r"^input must be a number from 0 on"):
            Price(wrong, 1)


def test_numbers_of_numpy_are_kept_as_plain_ones():
    numpy = pytest.importorskip("numpy")
    limits = Limits(max_steps=numpy.int64(3), max_cost=numpy.float32(0.5), max_calls_per_tool={"search": numpy.int32(2)})
    assert [type(value) for value in (limits.max_steps, limits.max_cost, limits.max_calls_per_tool["search"])] == [int, float, int]
    assert limits == Limits(max_steps=3, max_cost=0.5, max_calls_per_tool={"search": 2})
    with pytest.raises(ValueError, match=r"^max_steps must be a whole number from 0 on"):
        Limits(max_steps=numpy.float64(3.5))


def test_a_budget_of_0_lets_no_call_begin():
    for limits, begin in (({"max_steps": 0}, lambda fuse: fuse.before_llm()), ({"max_tool_calls": 0}, lambda fuse: fuse.before_tool("a")),
                          ({"max_total_tokens": 0}, lambda fuse: fuse.before_llm()), ({"max_seconds": 0}, lambda fuse: fuse.before_tool("a")),
                          ({"max_calls_per_tool": {"a": 0}}, lambda fuse: fuse.before_tool("a"))):
        fuse = Fuse(Limits(**limits))
        with pytest.raises(FuseTripped) as stop:
            begin(fuse)
        assert not stop.value.ran and fuse.refused_calls == 1 and fuse.steps == fuse.tool_calls == 0


# Prices ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("field", ["input", "output", "cached_input", "cache_write"])
@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf, "3", True])
def test_a_price_is_a_number_from_0_on(field, value):
    with pytest.raises(ValueError, match=f"^{field} must be a number from 0 on, not "):
        Price(**{"input": 1.0, "output": 2.0, field: value})
    with pytest.raises(ValueError, match=f'^the price of "m": {field} must be a number from 0 on, not '):
        Prices({"m": {"input": 1.0, "output": 2.0, field: value}})


@pytest.mark.parametrize("table, message", [
    ([["m", 1, 2]], r'prices must be a table like {"model or pattern": \[input, output\]}, not list'),
    ("m", "prices must be a table like"),
    ({"m": 3}, 'the price of "m" must be [input, output], with cached_input and cache_write after them'),
    ({"m": [1]}, 'the price of "m" must be [input, output]'),
    ({"m": [1, 2, 3, 4, 5]}, 'the price of "m" must be [input, output]'),
    ({"m": "1, 2"}, 'the price of "m" must be [input, output]'),
    ({"m": {"in": 1, "out": 2}}, 'the price of "m" has the unknown field "in"; a price has input, output and'),
    ({"m": {"input": 1}}, 'the price of "m" has no field "output"; a price has input, output and'),
    ({"m": [1, None]}, 'the price of "m": output must be a number from 0 on, not None'),
    ({"m": [-1.0, -2.0]}, 'the price of "m": input must be a number from 0 on, not -1.0'),
    ({7: [1, 2]}, 'the price of 7 must stand under the name of a model or a pattern like "gpt-5*"'),
    ({"a\nb": [1, "x"]}, 'the price of "a\\nb": output must be a number from 0 on'),
])
def test_a_table_of_prices_names_what_is_wrong(table, message):
    with pytest.raises(ValueError) as wrong:
        Prices(table)
    assert message.replace("\\[", "[").replace("\\]", "]") in str(wrong.value) and "\n" not in str(wrong.value)


def test_prices_as_they_may_be_given():
    prices = Prices({"a": (1, 2), "b": [1, 2, 0.5], "c": [1, 2, 0.5, 1.25], "d": {"input": 1, "output": 2, "cache_write": None}, "e": Price(1, 2)})
    assert [prices.find(name).cost(Usage(1_000_000, 0)) for name in "abcde"] == [1.0] * 5
    assert prices.find("c") == Price(1, 2, 0.5, 1.25) and Fuse(prices=prices).prices is prices


def test_a_price_file_is_answered_in_one_line_with_its_name(tmp_path, capsys):
    run, prices = tmp_path / "run.jsonl", tmp_path / "my prices.json"
    run.write_text(lines(CALL), encoding="utf-8")
    for text, words in (('{"m": {"in": 1, "out": 2}}', 'my prices.json: the price of "m" has the unknown field "in"; a price has input, output and'),
                        ('{"m": [1, "two"]}', "my prices.json: the price of \"m\": output must be a number from 0 on, not 'two'"),
                        ('{"m": [-1.0, -2.0]}', 'my prices.json: the price of "m": input must be a number from 0 on, not -1.0'),
                        ('{"m": [NaN, 2.0]}', 'my prices.json: the price of "m": input must be a number from 0 on, not nan'),
                        ("[1, 2]", "my prices.json: prices must be a table like"),
                        ('{"m": [1, 2]', "my prices.json: the input is not valid JSON (Expecting ',' delimiter at line 1, column 13)"),
                        ("[" * 100_000, "my prices.json: the input ")):  # nested too deeply, or read to its end, as the version of Python has it
        prices.write_text(text, encoding="utf-8")
        assert main(["replay", str(run), "--prices", str(prices), "--max-cost", "1"]) == 2
        error = capsys.readouterr().err
        assert words in error and error.count("\n") == 1 and "Traceback" not in error and "BRILLQ_DEBUG" not in error
    assert main(["replay", str(run), "--prices", str(tmp_path / "none.json")]) == 2
    assert "no such file or folder" in capsys.readouterr().err


# The command line ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("option, value, words", [
    ("--max-steps", "-3", "argument --max-steps: '-3' is not a whole number from 0 on"),
    ("--max-total-tokens", "-1", "argument --max-total-tokens: '-1' is not a whole number from 0 on"),
    ("--max-tool-calls", "2.5", "argument --max-tool-calls: '2.5' is not a whole number from 0 on"),
    ("--max-input-tokens", "many", "argument --max-input-tokens: 'many' is not a whole number from 0 on"),
    ("--max-output-tokens", "9" * 5000, "is not a whole number from 0 on"),
    ("--max-input-tokens-per-call", "nan", "argument --max-input-tokens-per-call: 'nan' is not a whole number from 0 on"),
    ("--max-cost", "nan", "argument --max-cost: 'nan' is not a number from 0 on"),
    ("--max-cost", "-0.5", "argument --max-cost: '-0.5' is not a number from 0 on"),
    ("--max-seconds", "inf", "argument --max-seconds: 'inf' is not a number from 0 on"),
    ("--max-seconds", "soon", "argument --max-seconds: 'soon' is not a number from 0 on"),
    ("--max-no-progress", "0", "argument --max-no-progress: '0' is not a whole number from 1 on; give none to switch the rule off"),
    ("--max-no-progress", "-1", "argument --max-no-progress: '-1' is not a whole number from 1 on; give none to switch the rule off"),
    ("--max-error-streak", "0", "argument --max-error-streak: '0' is not a whole number from 1 on; give none to switch the rule off"),
    ("--max-error-streak", "off", "argument --max-error-streak: 'off' is not a whole number from 1 on; give none to switch the rule off"),
])
def test_an_option_that_cannot_be_a_limit_ends_with_exit_code_2(tmp_path, capsys, option, value, words):
    run = tmp_path / "run.jsonl"
    run.write_text(lines(CALL), encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        main(["replay", str(run), f"{option}={value}"])
    assert stop.value.code == 2 and words in capsys.readouterr().err


def test_zero_and_none_on_the_command_line(tmp_path, capsys):
    run = tmp_path / "run.jsonl"
    run.write_text(lines(*[CALL, {"type": "tool", "name": "status", "args": {}, "result": "pending"}] * 8), encoding="utf-8")
    assert main(["replay", str(run)]) == 1
    assert "stop the run at event 10: 4 calls in a row brought nothing new: status." in capsys.readouterr().out
    assert main(["replay", str(run), "--max-no-progress", "none", "--max-error-streak", "None"]) == 0
    assert main(["replay", str(run), "--max-no-progress", "1"]) == 1
    assert "stop the run at event 4: 1 call in a row brought nothing new: status." in capsys.readouterr().out
    assert main(["replay", str(run), "--max-no-progress", "none", "--max-steps", "0"]) == 1  # a budget of 0 lets no call begin
    assert "stop the run at event 1: model calls 0 reached the limit 0." in capsys.readouterr().out
    assert main(["replay", str(run), "--max-no-progress", "none", "--max-cost", "0", "--max-seconds", "0", "--prices", str(run)]) == 2


# Reports of runs ----------------------------------------------------------------------------------------------

def a_report(**changes):
    fuse = Fuse(Limits(max_steps=1), {"m": (1.0, 2.0)}, raise_on_trip=False)
    for _ in range(3):
        fuse.before_llm()
        fuse.record_llm(usage=Usage(1000, 100), model="m")
        fuse.after_tool(fuse.before_tool("a"), result=1)
    report = json.loads(json.dumps(fuse.report()))
    for name, value in changes.items():
        *outer, last = name.split("__")
        part = report
        for key in outer:
            part = part[key]
        if value is ...:
            del part[last]
        else:
            part[last] = value
    return report


@pytest.mark.parametrize("changes, words", [
    ({"usage__total_tokens": -5}, 'report 2 is not one that fuse.report() gives: "usage.total_tokens" must be a whole number from 0 on, not -5'),
    ({"cost": math.inf}, 'report 2 is not one that fuse.report() gives: "cost" must be a number from 0 on, not Infinity'),
    ({"cost": math.nan}, '"cost" must be a number from 0 on, not NaN'),
    ({"cost": -0.5}, '"cost" must be a number from 0 on, not -0.5'),
    ({"after_trip__cost": math.inf}, '"after_trip.cost" must be a number from 0 on, not Infinity'),
    ({"after_trip__total_tokens": -5}, '"after_trip.total_tokens" must be a whole number from 0 on, not -5'),
    ({"after_trip__model_calls": 1.5}, '"after_trip.model_calls" must be a whole number from 0 on, not 1.5'),
    ({"steps": "3"}, '"steps" must be a whole number from 0 on, not "3"'),
    ({"tool_calls": True}, '"tool_calls" must be a whole number from 0 on, not true'),
    ({"refused_calls": -1}, '"refused_calls" must be a whole number from 0 on, not -1'),
    ({"unmetered_calls": None}, '"unmetered_calls" must be a whole number from 0 on, not null'),
    ({"raise_on_trip": "no"}, '"raise_on_trip" must be true or false, not "no"'),
    ({"tripped": 1}, '"tripped" must be true or false, not 1'),
    ({"tripped_children": "a"}, '"tripped_children" must be a list of texts, not "a"'),
    ({"unpriced_models": [7]}, '"unpriced_models" must be a list of texts, not [7]'),
    ({"name": 7}, '"name" must be a text, not 7'),
    ({"parent": 7}, '"parent" must be a text or null, not 7'),
    ({"trip": "steps"}, '"trip" must be null or a table of fields, not "steps"'),
    ({"trip__reason": 7}, '"trip.reason" must be a text, not 7'),
    ({"trip__message": ...}, 'it has no "trip.message"'),
    ({"usage": 5}, 'it has no "usage.total_tokens"'),
    ({"after_trip": ...}, 'it has no "after_trip.model_calls"'),
    ({"name": ...}, 'it has no "name"'),
    ({"cost": "9" * 500}, '"cost" must be a number from 0 on, not "99999'),
])
def test_a_report_that_no_run_can_give_is_named(changes, words, tmp_path, capsys):
    with pytest.raises(ValueError) as wrong:
        sum_reports([a_report(), a_report(**changes)])
    assert words in str(wrong.value) and "\n" not in str(wrong.value) and len(str(wrong.value)) < 200
    path = tmp_path / "reports.jsonl"
    path.write_text(json.dumps(a_report()) + "\n" + json.dumps(a_report(**changes)), encoding="utf-8")
    for more in ([], ["--json"], ["--report", str(tmp_path / "page.html")]):
        assert main(["savings", str(path), *more]) == 2
        error = capsys.readouterr().err
        assert words in error and error.count("\n") == 1 and not (tmp_path / "page.html").exists()


def test_what_is_no_report_at_all():
    for wrong in ([1, 2], "report", 7, None):
        with pytest.raises(ValueError, match=r"^report 1 is not one that fuse.report\(\) gives: it is no table of fields$"):
            sum_reports([wrong])
    with pytest.raises(ValueError, match=r'^report 1,001 is not one that fuse.report\(\) gives: it has no "name"$'):
        sum_reports([a_report()] * 1000 + [{}])


def test_every_report_of_a_fuse_is_one_that_can_be_added_up():
    team = Fuse(Limits(max_tool_calls=1), {"m": (1.0, 2.0)}, name="team")
    child = team.child("child", Limits(max_no_progress=1))
    fresh = Fuse().report()
    child.before_llm()
    child.record_llm(usage=Usage(10, 1), model="other")
    child.after_tool(child.before_tool("a"), result=1)
    with pytest.raises(FuseTripped):
        child.before_tool("a")
    reports = json.loads(json.dumps([fresh, team.report(), child.report(), a_report(), Fuse(raise_on_trip=False).report()]))
    sums = sum_reports(reports)
    assert (sums["guarded"]["runs"], sums["watched"]["runs"], sums["reports_of_children"]) == (2, 2, 1)
    assert sums["guarded"]["reasons"] == {"tool_calls": 1} and sums["unpriced_models"] == ["other"]


# Recordings -------------------------------------------------------------------------------------------------

def test_lines_that_are_not_read_are_counted_and_named(tmp_path, capsys):
    tool = {"type": "tool", "name": "search", "args": {"q": "a"}, "result": "b"}
    text = lines(CALL, tool, {"type": "note", "text": "x"}, CALL, {"type": "LLM", "usage": {"input_tokens": 2_000_000}}, tool, {"name": "search"},
                 {"type": "note"}, CALL, {"type": None}, {"type": ["tool"]}, tool)
    events = load_events(text)
    assert isinstance(events, Recording) and len(events) == 6 and events.not_read == {"note": 2, "LLM": 1, "": 2, '["tool"]': 1}
    result = replay(events, Limits(max_total_tokens=5000))
    assert result.not_read == events.not_read and result.stopped_at is None and result.events == 6
    assert replay(list(events), Limits()).not_read == {} and replay(events, Limits(max_steps=1)).not_read == events.not_read
    run = tmp_path / "run.jsonl"
    run.write_text(text, encoding="utf-8")
    assert main(["replay", str(run), "--max-total-tokens", "5000"]) == 0
    out = capsys.readouterr().out
    assert out.endswith('The run stays within every limit.\nNot read, because they are neither model calls nor tool calls: '
                        '2 of type "note", 2 without a type, 1 of type "LLM", 1 of type "[\\"tool\\"]".\n')
    assert main(["replay", str(run), "--max-steps", "1", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["not_read"] == {"note": 2, "LLM": 1, "": 2, '["tool"]': 1}
    run.write_text(lines(CALL, CALL), encoding="utf-8")
    assert main(["replay", str(run), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["not_read"] == {}
    assert main(["replay", str(run)]) == 0
    assert "Not read" not in capsys.readouterr().out


def test_a_file_of_which_most_lines_are_not_read_is_no_recording(tmp_path, capsys):
    typed = [{"type": kind, "usage": {"input_tokens": 500_000}} for kind in ("LLM", "Tool", "tool_call", "LLM", "Tool", "tool_call")]
    text = lines(CALL, *typed, {"usage": {}}, {"name": "search"})
    words = ('neither a model call nor a tool call in 8 of 9 lines (2 of type "LLM", 2 of type "Tool", 2 of type "tool_call", 2 without a type), '
             'so this is no recording of a run; the type of an event is "llm" or "tool"')
    with pytest.raises(ValueError) as wrong:
        load_events(text)
    assert str(wrong.value) == words
    run = tmp_path / "run.jsonl"
    run.write_text(text, encoding="utf-8")
    assert main(["replay", str(run), "--max-total-tokens", "5000"]) == 2
    assert capsys.readouterr().err == f"brillq-fuse: {words}\n"
    with pytest.raises(ValueError, match=r"in 1 of 1 line \(1 without a type\)"):
        load_events('{"foo": 1}')
    many = lines(*({"type": f"kind {number % 9}\n\u2028", "n": "x" * 50} for number in range(30)), {"type": "y" * 500})
    with pytest.raises(ValueError) as wrong:
        load_events(many)
    assert "\n" not in str(wrong.value) and "\u2028" not in str(wrong.value) and len(str(wrong.value)) < 400
    assert 'in 31 of 31 lines (4 of type "kind 0\\n\\u2028", ' in str(wrong.value) and " and 13 of other types), so this" in str(wrong.value)
    assert len(load_events(lines(CALL, {"type": "note"}, CALL, {"type": "note"}))) == 2  # as many left out as read: still a recording


def test_a_recording_without_any_call_names_what_it_holds(tmp_path, capsys):
    trace = tmp_path / "trace.json"
    for spans, rest in (([{"attributes": [{"key": "gen_ai.operation.name", "value": {"stringValue": "embeddings"}}]}] * 2, ', only 2 of type "embeddings"'),
                        ([{"attributes": []}], ""), ([], "")):
        trace.write_text(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}), encoding="utf-8")
        assert main(["replay", str(trace)]) == 2
        assert capsys.readouterr().err == f"brillq-fuse: no model or tool calls recognised in {trace}{rest}\n"


def test_a_span_without_usage_is_a_model_call_without_usage(tmp_path, capsys):
    def span(start, **usage):
        given = [{"key": f"gen_ai.usage.{name}", "value": {"intValue": str(number)}} for name, number in usage.items()]
        return {"startTimeUnixNano": str(start * 10**9), "endTimeUnixNano": str(start * 10**9 + 5),
                "attributes": [{"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}}, *given]}

    trace = tmp_path / "trace.json"
    spans = [span(1, input_tokens=10, output_tokens=0), span(2), span(3, output_tokens=7), span(4, input_tokens=0)]
    trace.write_text(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}), encoding="utf-8")
    assert [event.usage for event in load_events(trace.read_text(encoding="utf-8"))] == [Usage(10), None, Usage(0, 7), Usage()]
    assert main(["replay", str(trace)]) == 0
    assert capsys.readouterr().out.endswith("The run stays within every limit.\nModel calls without usage: 1\n")


def test_spans_of_other_operations_are_counted():
    def span(operation, start, **attributes):
        named = {"gen_ai.operation.name": operation, **{f"gen_ai.{key.replace('__', '.')}": value for key, value in attributes.items()}}
        return {"spanId": str(start), "startTimeUnixNano": str(start * 10**9), "endTimeUnixNano": str((start + 1) * 10**9),
                "attributes": [{"key": key, "value": {"intValue": str(value)} if isinstance(value, int) else {"stringValue": value}}
                               for key, value in named.items() if value is not None]}

    spans = [span("invoke_agent", 0), span("chat", 1, usage__input_tokens=10), span("embeddings", 2, usage__input_tokens=900), span("Chat", 3),
             span("embeddings", 4), span(None, 5), span("execute_tool", 6, tool__name="a")]
    events = load_events(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}))
    assert [event.type for event in events] == ["llm", "tool"] and events.not_read == {"invoke_agent": 1, "embeddings": 2, "Chat": 1}
    assert replay(events, Limits()).not_read == {"invoke_agent": 1, "embeddings": 2, "Chat": 1}
    assert load_events('{"resourceSpans": []}').not_read == {}


def test_a_tool_call_without_arguments_repeats_no_other(tmp_path, capsys):
    unnamed = [{"type": "tool", "name": "next_step", "result": "ok so far"}] * 30
    events = load_events(lines(*unnamed))
    assert not any(event.has_args for event in events) and all(event.args is None for event in events)
    assert replay(events, Limits()).trip is None and replay(events, Limits(max_no_progress=1)).trip is None
    named = load_events(lines(*[{"type": "tool", "name": "next_step", "args": None, "result": "ok so far"}] * 30))
    assert all(event.has_args for event in named) and replay(named, Limits()).stopped_at == 4  # "args": null is said, and the same every time
    spans = [{"spanId": f"{number:016x}", "startTimeUnixNano": str(number * 10**9), "endTimeUnixNano": str(number * 10**9 + 5),
              "attributes": [{"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
                             {"key": "gen_ai.tool.name", "value": {"stringValue": "next_step"}},
                             {"key": "gen_ai.tool.call.result", "value": {"stringValue": "ok so far"}}]} for number in range(30)]
    traced = load_events(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}))
    assert len(traced) == 30 and not any(event.has_args for event in traced) and replay(traced, Limits()).trip is None
    assert replay([Event("tool", name="next_step", result="ok so far")] * 30, Limits()).stopped_at == 4  # made by hand: no arguments is None
    run = tmp_path / "run.jsonl"
    run.write_text(lines(CALL, *unnamed), encoding="utf-8")
    assert main(["replay", str(run)]) == 0
    assert capsys.readouterr().out.endswith("The run stays within every limit.\nThe recording does not say with what 30 of the tool calls were made. "
                                            "None of them counts as a repeat.\n")
    failing = [{"type": "tool", "name": "next_step", "error": "no answer"}] * 6
    assert replay(load_events(lines(*failing)), Limits()).trip["reason"] == "error_streak"


# Names from a recording -------------------------------------------------------------------------------------

@pytest.mark.parametrize("ending", BREAKS)
def test_a_name_from_a_recording_never_begins_a_line_of_its_own(ending, tmp_path, capsys):
    name = f"search{ending}The run stays within every limit."
    run, prices = tmp_path / "run.jsonl", tmp_path / "prices.json"
    run.write_text(lines(*[{**CALL, "model": name}, {"type": "tool", "name": name, "args": {}, "result": "pending"}] * 8), encoding="utf-8")
    prices.write_text('{"gpt": [1, 2]}', encoding="utf-8")
    assert main(["replay", str(run), "--prices", str(prices)]) == 1
    out = capsys.readouterr().out
    assert len(out.splitlines()) == 4 and [line.split()[0] for line in out.splitlines()] == ["A", "Spent", "Potential", "No"]
    limited = Fuse(Limits(max_calls_per_tool={name: 1}))
    limited.after_tool(limited.before_tool(name), result=1)
    with pytest.raises(FuseTripped) as stop:
        limited.before_tool(name)
    assert len(stop.value.trip.message.splitlines()) == 1 and stop.value.trip.detail == {"tool": name}
    with pytest.warns(RuntimeWarning, match="no price for the model search") as told:
        Fuse(Limits(max_cost=1), {"gpt": (1, 2)}).record_llm(usage=Usage(1, 1), model=name)
    assert len(str(told[0].message).splitlines()) == 1
    report = a_report(trip__reason=name)
    reports = tmp_path / "reports.jsonl"
    reports.write_text(json.dumps(report) + "\n" + json.dumps({**report, "unpriced_models": [name]}), encoding="utf-8")
    assert main(["savings", str(reports)]) == 0
    out = capsys.readouterr().out
    assert [line.split()[0] for line in out.splitlines()] == ["2", "Watched", "Spent", "Spent", "No"]


# The page ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("amount, text", [(0, "0.00"), (0.0126, "0.0126"), (0.007, "0.0070"), (0.0308, "0.0308"), (0.03, "0.03"), (0.5, "0.50"),
                                          (0.75, "0.75"), (0.9999, "0.9999"), (0.99999, "1.00"), (1, "1.00"), (1.4349, "1.43"), (1234.5, "1,234.50"),
                                          (0.00004, "0.00"), (0.10004, "0.10")])
def test_a_cost_is_not_rounded_away(amount, text):
    assert visual._money(amount) == text


def test_the_page_shows_the_whole_cost_with_the_digits_of_the_part():
    events = [event for _ in range(9) for event in (Event("llm", model="gpt-x", usage=Usage(1000, 100)),
                                                    Event("tool", name="search", args={"q": "same"}, result="none"))]
    prices = Prices({"gpt-x": (1.0, 4.0)})
    result = replay(events, Limits(), prices)
    page, picture = visual.report(result, events, prices), visual.draw(result, events, prices).svg()
    assert "0.0070 of 0.0126" in page and "0.0070 of 0.01<" not in page
    assert ">0.0126<" in picture and ">0.01<" not in picture
