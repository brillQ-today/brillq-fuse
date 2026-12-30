"""Edges of the limits, loop rules, usage shapes, and replay compared with a live run."""

from __future__ import annotations

import io
import json
import random
import warnings

import pytest

from brillq_fuse import (
    Fuse,
    FuseTripped,
    Limits,
    Price,
    Prices,
    Usage,
    load_events,
    read_usage,
    replay,
    signature,
)
from brillq_fuse.cli import main

OFF = {"max_identical_calls": None, "max_no_progress": None, "max_cycle_repeats": None, "max_error_streak": None}


def calls_until_trip(fuse, calls):
    """Run (name, args, result, error) calls; how many ran and why it stopped."""
    for index, (name, args, result, error) in enumerate(calls):
        try:
            fuse.before_tool(name, args)
        except FuseTripped as stop:
            return index, stop.trip.reason
        try:
            fuse.after_tool(name, args, result, error)
        except FuseTripped as stop:
            return index + 1, stop.trip.reason
    return len(calls), None


@pytest.mark.parametrize("limits, ran, reason", [
    ({"max_tool_calls": 3}, 3, "tool_calls"),
    ({"max_calls_per_tool": {"t": 3}}, 3, "calls_per_tool"),
    ({"max_identical_calls": 3}, 3, "identical_calls"),
    ({"max_no_progress": 3}, 3, "no_progress"),
    ({"max_no_progress": 25}, 25, "no_progress"),
    ({"max_error_streak": 30}, 40, None),
])
def test_exact_number_of_calls(limits, ran, reason):
    assert calls_until_trip(Fuse(Limits(**{**OFF, **limits})), [("t", {"a": 1}, "r", None)] * 40) == (ran, reason)


def test_budgets_allow_the_limit_and_stop_after_it():
    fuse = Fuse(Limits(max_total_tokens=1_000_000, max_cost=0.3), {"m": (0.1, 0.1)})
    fuse.record_llm(usage=Usage(999_999, 1), model="m")
    with pytest.raises(FuseTripped):
        fuse.before_llm()
    over = Fuse(Limits(max_total_tokens=1_000_000), raise_on_trip=False)
    over.record_llm(usage=Usage(1_000_001, 0))
    assert over.trip.message == "run: total tokens 1000001 reached the limit 1000000"
    exact = Fuse(Limits(max_cost=0.3), {"m": (0.1, 0.1)})
    for _ in range(3):  # 0.1 + 0.1 + 0.1 is 0.30000000000000004
        exact.record_llm(usage=Usage(1_000_000, 0), model="m")
    assert not exact.tripped


def test_identical_calls_far_apart_and_long_cycles():
    calls = [("poll" if n % 600 == 0 else "x", {"n": 0 if n % 600 == 0 else n}, n, None) for n in range(3000)]
    fuse = Fuse(Limits(**{**OFF, "max_identical_calls": 3}))
    assert calls_until_trip(fuse, calls) == (1800, "identical_calls")
    assert fuse.trip.message == "run: poll would run a 4th time with the same arguments"
    cycle = [("t", {"n": n % 300}, n, None) for n in range(1000)]
    long = Limits(**{**OFF, "max_cycle_repeats": 2, "max_cycle_length": 300})
    assert calls_until_trip(Fuse(long), cycle) == (599, "cycle")


def test_what_counts_as_the_same_call():
    assert signature("t", '{"b": 1, "a": 2}') == signature("t", {"a": 2, "b": 1})
    assert signature("t", "{not json") != signature("t", "{not json}")
    assert signature("t", {"q": "\ud83d"}) == signature("t", {"q": "\ud83d"})
    assert signature("t", {"s": {"a", "b", "c"}}) == signature("t", {"s": {"c", "b", "a"}})
    assert signature("t", {1: "a", "b": 2}) != signature("t", {1: "a", "b": 3})
    fuse = Fuse(Limits(**{**OFF, "max_identical_calls": 1}))

    @fuse.tool(name="find")
    def search(query, limit=10, **options):
        return query

    search("cats")
    search("cats", lang="pl")
    with pytest.raises(FuseTripped):
        search(query="cats", limit=10)
    with pytest.raises(TypeError):
        Fuse().tool(search.__wrapped__)()


def test_cycle_names_keep_colons():
    fuse = Fuse(raise_on_trip=False)
    for name in ["mcp:open", "mcp:close"] * 3:
        fuse.before_tool(name, {})
        fuse.after_tool(name, {})
    assert fuse.trip.detail["pattern"] == ["mcp:open", "mcp:close"]
    fuse.before_tool("other")  # keeps recording after the trip
    assert fuse.report()["trip"]["reason"] == "cycle"


def test_child_shows_the_shared_budget():
    team = Fuse(Limits(max_total_tokens=1000, max_steps=9), raise_on_trip=False)
    child = team.child("c", Limits(max_total_tokens=5000, max_tool_calls=2))
    assert child.remaining() == {"total_tokens": 1000, "steps": 9, "tool_calls": 2}
    assert "1,000 tokens, 9 model calls, 2 tool calls" in child.budget_note()
    team.child("other").record_llm(usage=Usage(2000, 0))
    assert child.tripped and child.trip is None and child.report()["trip"]["reason"] == "total_tokens"
    assert "No budget limits" in Fuse().budget_note()
    with Fuse() as fuse:
        fuse.check()


def test_a_budget_that_cannot_work_is_reported():
    with pytest.raises(ValueError, match="price table"):
        Fuse(Limits(max_cost=1))
    fuse = Fuse(Limits(max_cost=1), {"gpt": {"input": 1, "output": 2}, "x": Price(1, 2)})
    with pytest.warns(RuntimeWarning, match="no price for the model other"):
        fuse.record_llm({"model": "other", "usage": {"input_tokens": 5, "output_tokens": 5}})
    with pytest.warns(RuntimeWarning, match="no usage"):
        fuse.record_llm({"model": "gpt"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fuse.record_llm({"model": "other"})
        Fuse().record_llm(None)
    report = fuse.report()
    assert report["unmetered_calls"] == 2 and report["unpriced_models"] == ["other"] and report["steps"] == 3


@pytest.mark.parametrize("usage, expected", [
    ({"input_tokens": 1000, "output_tokens": 1, "cached_input_tokens": 400, "cache_write_tokens": 5,
      "reasoning_tokens": 1}, Usage(1000, 1, 400, 5, 1)),
    (Usage(7, 8, 1), Usage(7, 8, 1)),
    ({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 250,
      "completion_tokens_details": {"reasoning_tokens": 100}}, Usage(100, 150, 0, 0, 100)),
    ({"prompt_tokens": 100, "completion_tokens": 5, "prompt_cache_hit_tokens": 60}, Usage(100, 5, 60)),
    ({"prompt_tokens": 100, "completion_tokens": 5, "cache_read_input_tokens": 60,
      "cache_creation_input_tokens": 9}, Usage(100, 5, 60, 9)),
    ({"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": None}, Usage(10, 5)),
    ({"candidatesTokenCount": 20, "thoughtsTokenCount": 10, "totalTokenCount": 30}, Usage(0, 30, 0, 0, 10)),
    ({"input_tokens": float("inf"), "output_tokens": -5}, Usage(0, 0)),
    ({"input_tokens": "12", "output_tokens": "x"}, Usage(12, 0)),
])
def test_usage_shapes(usage, expected):
    assert read_usage({"usage": usage}) == expected


def test_usage_from_objects_that_dump_themselves():
    class Good:
        def model_dump(self):
            return {"model": "m", "usage": {"prompt_tokens": 1, "completion_tokens": 2}}

    class Bad:
        def __init__(self):
            self.usage = {"prompt_tokens": 1, "completion_tokens": 2}

        def to_dict(self):
            raise TypeError

    assert read_usage(Good()) == read_usage(Bad()) == Usage(1, 2)
    assert read_usage(None) is None


def jsonl(*events):
    return "\n".join(json.dumps(event, ensure_ascii=False) for event in events)


def test_replay_agrees_with_a_live_run():
    rnd = random.Random(7)
    for _ in range(300):
        limits = Limits(max_total_tokens=rnd.choice([None, 900]), max_cost=rnd.choice([None, 0.002]),
                        max_steps=rnd.choice([None, 8]), max_tool_calls=rnd.choice([None, 9]),
                        max_input_tokens_per_call=rnd.choice([None, 190]))
        prices = Prices({"m*": (1.0, 4.0, 0.1, 1.25)})
        events, reason, stopped, live = [], None, None, Fuse(limits, prices)
        for index in range(30):
            if rnd.random() < 0.5:
                sent = rnd.randint(1, 200)
                response = {"model": "m1", "usage": {"input_tokens": sent, "output_tokens": rnd.randint(0, 20),
                                                    "cache_read_input_tokens": rnd.randint(0, 9)}}
                events.append({"type": "llm", "response": response})
            else:
                events.append({"type": "tool", "name": rnd.choice("ab"), "args": {"n": rnd.randint(0, 1)},
                               "result": rnd.randint(0, 1), "error": rnd.choice([None, None, "e"])})
            if stopped is not None:
                continue
            event = events[-1]
            try:
                if event["type"] == "llm":
                    live.before_llm()
                    live.record_llm(event["response"])
                else:
                    live.before_tool(event["name"], event["args"])
                    live.after_tool(event["name"], event["args"], event["result"], event["error"])
            except FuseTripped as stop:
                stopped, reason = index, stop.trip.reason
        loaded = load_events(jsonl(*events))
        result = replay(loaded, limits, prices)
        assert (result.stopped_at, result.trip and result.trip["reason"]) == (stopped, reason)
        ours, theirs = live.report(), result.used
        assert {**ours, "elapsed_seconds": 0} == {**theirs, "elapsed_seconds": 0}
        everything = replay(loaded, Limits(**OFF), prices).used
        for key, used in (("model_calls", "steps"), ("tool_calls", "tool_calls"), ("cost", "cost")):
            assert result.saved.get(key, 0) + theirs[used] == pytest.approx(everything[used], abs=2e-6)


def test_recordings_with_gaps_do_not_look_like_loops():
    def trip(*events):
        return replay(load_events(jsonl(*events)), Limits()).trip

    assert trip(*[{"type": "tool", "name": "a", "args": {"i": 1}}] * 3) is None  # results not recorded
    assert trip(*[{"type": "tool", "name": "a"}] * 6) is None
    assert trip(*[{"type": "tool", "name": "a", "args": {"i": i}, "result": i, "error": False} for i in range(6)]) is None
    assert trip(*[{"type": "tool", "name": "a", "args": {"i": i}, "error": "x"} for i in range(5)])["reason"] == "error_streak"
    assert load_events('{"type": "tool", "name": "a", "args": {}, "result": "x\u2028y"}\n\n{"type": "note"}')[0].result == "x\u2028y"
    timed = [{"type": "tool", "name": "a", "time": t} for t in (1, 11)]
    assert replay(load_events(jsonl(*timed)), Limits(max_seconds=10)).trip["reason"] == "seconds"


@pytest.mark.parametrize("text, message", [('{"type": "llm"}\n{x', "line 2 is not valid JSON"), ("[1]", "line 1: an event must be")])
def test_a_broken_line_is_named(text, message):
    with pytest.raises(ValueError, match=message):
        load_events(text)


def span(operation, start, end, **attributes):
    def value(x):
        if isinstance(x, dict):
            return {"kvlistValue": {"values": [{"key": k, "value": value(v)} for k, v in x.items()]}}
        if isinstance(x, list):
            return {"arrayValue": {"values": [value(v) for v in x]}}
        return {"intValue": str(x)} if isinstance(x, int) else {"stringValue": x} if x is not None else {}

    named = {"gen_ai.operation.name": operation, **{f"gen_ai.{k.replace('__', '.')}": v for k, v in attributes.items()}}
    if "error" in attributes:
        named["error.type"] = named.pop("gen_ai.error")
    return {"spanId": f"{start}", "startTimeUnixNano": str(start * 10**9), "endTimeUnixNano": str(end * 10**9),
            "attributes": [{"key": k, "value": value(v)} for k, v in named.items()]}


def trace(*spans):
    return json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": list(spans)}]}]})


def chat(start, end, **more):
    return span("chat", start, end, request__model="m", usage__input_tokens=10, usage__output_tokens=1, **more)


def test_traces():
    text = trace(chat(100, 101), chat(109, 111), chat(112, 113))
    result = replay(load_events(text), Limits(max_seconds=10))
    assert result.used["steps"] == 2 and result.saved["model_calls"] == 1  # the second call began in time
    usage = load_events(trace(chat(0, 1, usage__cache_creation__input_tokens=7)))[0].usage
    assert usage == Usage(10, 1, 0, 7)
    usage = load_events(trace(chat(0, 1, usage__cache_read__input_tokens=90)))[0].usage
    assert usage == Usage(100, 1, 90)  # an exporter that reports cached tokens next to the input
    tool = span("execute_tool", 0, 1, tool__name="a", tool__call__arguments={"q": ["z", 1]}, error="timeout")
    event = load_events(trace(tool))[0]
    assert event.args == {"q": ["z", 1]} and event.error == "timeout" and not event.has_result
    plain = load_events(trace(span("execute_tool", 0, 1, tool__call__arguments="{x"), span("execute_tool", 1, 2)))
    assert [e.args for e in plain] == ["{x", {"_span": "1"}]
    assert len(load_events(trace(chat(0, 1)) + "\n" + trace(chat(2, 3)) + "\n")) == 2
    assert load_events(trace()) == []


def test_command_line(tmp_path, capsys, monkeypatch):
    call = {"type": "llm", "model": "m", "usage": {"input_tokens": 5, "output_tokens": 1}}
    run = tmp_path / "run.jsonl"
    prices = tmp_path / "prices.json"
    prices.write_text('{"gpt": [1, 2]}', encoding="utf-16")
    run.write_text(jsonl(call, {"type": "llm", "model": "m"}), encoding="utf-8-sig")
    assert main(["replay", str(run), "--prices", str(prices), "--max-cost", "1"]) == 0
    out = capsys.readouterr().out
    assert "cost 0.0000.\nThe run stays within every limit.\nNo price for: m\nModel calls without usage: 1" in out
    assert main(["replay", str(run), "--max-cost", "1"]) == 2
    assert "--max-cost needs --prices" in capsys.readouterr().err
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(jsonl(call).encode()), encoding="cp1250"))
    assert main(["replay", "-"]) == 0
    run.write_text('{"foo": 1}', encoding="utf-8")
    assert main(["replay", str(run)]) == 2
    assert "no model or tool calls recognised" in capsys.readouterr().err
