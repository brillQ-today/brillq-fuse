"""Calls that overlap: a replay counts them when they end, and only what had not begun at the stop counts as saved."""

from __future__ import annotations

import asyncio
import contextlib
import json
import random
import selectors

import pytest

from brillq_fuse import Fuse, FuseTripped, Limits, Prices, Usage, visual
from brillq_fuse.cli import main
from brillq_fuse.replay import Event, load_events, moments, replay

RULES_OFF = {"max_identical_calls": None, "max_no_progress": None, "max_cycle_repeats": None, "max_error_streak": None}
PRICES = Prices({"m": (1_000_000.0, 1_000_000.0)})  # one token costs one
LIMITS = {"tokens": Limits(max_total_tokens=100, **RULES_OFF), "cost": Limits(max_cost=100.0, **RULES_OFF),
          "time": Limits(max_seconds=4.0, **RULES_OFF)}


def call(start, end, tokens):
    return Event("llm", end, "m", Usage(tokens - 10, 10), start=start)


def as_lines(events):
    return "\n".join(json.dumps({"type": "llm", "model": e.model, "start": e.start, "time": e.time, "usage": {
        "input_tokens": e.usage.input_tokens, "output_tokens": e.usage.output_tokens}}) for e in events)


def as_trace(events):
    def value(key, content):
        return {"key": key, "value": {"intValue": str(content)} if isinstance(content, int) else {"stringValue": content}}

    spans = [{"spanId": f"{n}", "startTimeUnixNano": str(int(e.start * 1e9)), "endTimeUnixNano": str(int(e.time * 1e9)), "attributes": [
        value("gen_ai.operation.name", "chat"), value("gen_ai.request.model", e.model), value("gen_ai.usage.input_tokens", e.usage.input_tokens),
        value("gen_ai.usage.output_tokens", e.usage.output_tokens)]} for n, e in enumerate(events)]
    return json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]})


@pytest.mark.parametrize("written", [as_lines, as_trace])
@pytest.mark.parametrize("limit, stopped_at, after", [("tokens", 0, 10.0), ("cost", 0, 10.0), ("time", 1, 5.0)])
def test_a_call_that_ended_before_the_stop_is_not_saved(written, limit, stopped_at, after):
    # A runs from 0 to 10 s and takes 110 tokens, B from 2 to 5 s and takes 70: both have begun before any limit is passed.
    result = replay(load_events(written([call(0.0, 10.0, 110), call(2.0, 5.0, 70)])), LIMITS[limit], PRICES)
    assert (result.stopped_at, result.stopped_after) == (stopped_at, after)
    assert result.used["usage"]["total_tokens"] == 180 and result.used["cost"] == 180
    assert result.saved == {"model_calls": 0, "tool_calls": 0, "total_tokens": 0, "cost": 0, "seconds": 0}


@pytest.mark.parametrize("limit", LIMITS)
def test_a_call_under_way_at_the_stop_counts_as_spent(limit):
    events = [call(0.0, 10.0, 40), call(2.0, 5.0, 110), call(5.5, 7.0, 30), call(11.0, 14.0, 20)]
    result = replay(events, LIMITS[limit], PRICES)
    assert (result.stopped_at, result.stopped_after, result.under_way, result.avoided) == (1, 5.0, [0], [2, 3])
    assert result.used["usage"]["total_tokens"] == 150 and result.used["steps"] == 2
    assert result.saved == {"model_calls": 2, "tool_calls": 0, "total_tokens": 50, "cost": 50, "seconds": 4.0}


def test_calls_under_way_count_toward_the_limits_on_calls():
    events = [call(0.0, 10.0, 40), call(1.0, 9.0, 40), call(2.0, 3.0, 40)]
    result = replay(events, Limits(max_steps=2, **RULES_OFF))
    assert (result.trip["reason"], result.stopped_after, result.under_way, result.avoided) == ("steps", 2.0, [0, 1], [2])
    tools = [Event("tool", 9.0, name="a", args={"n": n}, result=n, start=float(n)) for n in range(4)]
    result = replay(tools, Limits(max_calls_per_tool={"a": 3}, **RULES_OFF))
    assert (result.trip["reason"], result.used["tool_calls"], result.saved["tool_calls"]) == ("calls_per_tool", 3, 1)
    result = replay([Event("tool", 9.0, name="a", args={}, result=n, start=float(n)) for n in range(4)], Limits(max_identical_calls=3))
    assert (result.trip["reason"], result.stopped_after) == ("identical_calls", 3.0)


def test_an_agent_called_as_a_tool():
    # The tool ends last, so its end must not stop calls that were made inside it.
    inside = [call(1.0, 5.0, 60), call(6.0, 12.0, 60), call(13.0, 19.0, 60)]
    result = replay([Event("tool", 20.0, name="research", args={}, result="…", start=0.0), *inside], Limits(max_seconds=10))
    assert (result.stopped_at, result.stopped_after, result.under_way, result.avoided) == (2, 12.0, [0], [3])


def test_moments_at_the_same_second():
    one_after_another = [call(0.0, 5.0, 60), call(5.0, 5.0, 60), call(5.0, 9.0, 60)]
    assert [(index, ended) for _, index, ended in moments(one_after_another)] == [
        (0, False), (0, True), (1, False), (1, True), (2, False), (2, True)]
    assert replay(one_after_another, LIMITS["tokens"]).avoided == [2]
    assert moments([call(3.0, 1.0, 20)]) == [(1.0, 0, False), (1.0, 0, True)]  # a clock that went back


def test_recordings_without_a_beginning_are_replayed_one_after_another():
    ended = [Event("tool", second, name="a", args={"n": second}, result=second) for second in (1.0, 11.0, 12.0)]
    result = replay(ended, Limits(max_seconds=10))
    assert (result.stopped_at, result.stopped_after, result.avoided) == (1, 11.0, [2])  # the second call began in time
    out_of_order = [Event("llm", second, "m", Usage(60, 0)) for second in (9.0, 4.0)]
    assert replay(out_of_order, LIMITS["tokens"]).used["usage"]["total_tokens"] == 120
    untimed = replay([Event("llm", None, "m", Usage(60, 0))] * 4, LIMITS["tokens"])
    assert (untimed.avoided, untimed.stopped_after, untimed.saved["seconds"]) == ([2, 3], None, None)


@pytest.mark.parametrize("wrong", ['"soon"', "[1]", "1e999"])
def test_a_time_that_is_no_number_is_named(wrong):
    with pytest.raises(ValueError, match='line 2: "start" must be a number of seconds since the start of the run'):
        load_events(f'{{"type": "llm", "time": "3.5"}}\n{{"type": "tool", "start": {wrong}}}')


def parallel_run(rnd):
    """Up to six agents at the same time, each with calls one after another."""
    events = []
    for _ in range(rnd.randint(1, 6)):
        clock = rnd.uniform(0, 5)
        for _ in range(rnd.randint(1, 8)):
            took = rnd.uniform(0.1, 9)
            events.append(call(clock, clock + took, rnd.randint(11, 90)))
            clock += took + rnd.uniform(0.01, 2)
    return sorted(events, key=lambda event: event.start)


def random_limits(rnd):
    total, seconds = rnd.choice([None, rnd.randint(50, 900)]), rnd.choice([None, rnd.uniform(1, 40)])
    in_cost = rnd.random() < 0.5
    return Limits(max_total_tokens=None if in_cost else total, max_cost=total if in_cost else None, max_seconds=seconds, **RULES_OFF)


def by_hand(events, limits):
    """The stop and the calls it saves, worked out from the whole list again at every moment."""
    budget = limits.max_total_tokens or limits.max_cost
    for moment, begins in sorted([(e.time, False) for e in events] + [(e.start, True) for e in events]):
        spent = sum(e.usage.total_tokens for e in events if e.time <= moment)
        for value, limit in ((spent, budget), (moment, limits.max_seconds)):
            if limit is not None and (value > limit or (begins and value >= limit)):
                return moment, [n for n, e in enumerate(events) if e.start >= moment]
    return None, []


def test_random_parallel_runs_agree_with_a_count_by_hand():
    rnd, stops, kept_going = random.Random(824), 0, 0
    for _ in range(400):
        events, limits = parallel_run(rnd), random_limits(rnd)
        result = replay(events, limits, PRICES)
        stop, avoided = by_hand(events, limits)
        assert result.stopped_after == (None if stop is None else pytest.approx(stop, abs=6e-4)) and result.avoided == avoided
        assert result.under_way == [n for n, e in enumerate(events) if stop is not None and e.start < stop < e.time]
        whole = sum(e.usage.total_tokens for e in events)
        assert result.used["usage"]["total_tokens"] + result.saved.get("total_tokens", 0) == whole
        assert result.used["cost"] + result.saved.get("cost", 0) == pytest.approx(whole)
        stops, kept_going = stops + (stop is not None), kept_going + bool(result.under_way)
    assert stops > 200 and kept_going > 100  # the cases that matter do occur


class _Jump(selectors.DefaultSelector):
    """Lets the clock of a loop jump to the next timer instead of waiting for it."""

    loop: _VirtualTime

    def select(self, timeout=None):
        self.loop.now += timeout or 0.0
        return super().select(0)


class _VirtualTime(asyncio.SelectorEventLoop):
    def __init__(self):
        self.now = 0.0
        selector = _Jump()
        selector.loop = self
        super().__init__(selector)

    def time(self):
        return self.now


async def live(events, fuse):
    """The same calls in a live program, as asyncio tasks that share the fuse. Returns the calls it refused."""
    refused = []

    async def one(index, event):
        await asyncio.sleep(event.start)
        try:
            fuse.before_llm()
        except FuseTripped:
            refused.append(index)
            return
        await asyncio.sleep(event.time - event.start)
        with contextlib.suppress(FuseTripped):
            fuse.record_llm(usage=event.usage, model=event.model)

    await asyncio.gather(*(one(index, event) for index, event in enumerate(events)))
    return sorted(refused)


def test_random_parallel_runs_agree_with_a_live_fuse():
    rnd, stops = random.Random(77), 0
    for number in range(150):
        events, limits = parallel_run(rnd), random_limits(rnd)
        if number % 3 == 0:
            limits = Limits(max_steps=rnd.randint(1, 12), **RULES_OFF)
        loop = _VirtualTime()
        try:
            fuse = Fuse(limits, PRICES, clock=loop.time)
            refused = loop.run_until_complete(live(events, fuse))
        finally:
            loop.close()
        result, ours = replay(events, limits, PRICES), fuse.report()
        assert result.avoided == refused
        assert (result.trip and result.trip["reason"]) == (ours["trip"] and ours["trip"]["reason"])
        assert {key: result.used[key] for key in ("usage", "cost", "steps", "per_model")} == {
            key: ours[key] for key in ("usage", "cost", "steps", "per_model")}
        stops += ours["tripped"]
    assert stops > 75


def test_the_picture_and_the_report_say_what_is_potential(tmp_path, capsys):
    events = [call(0.0, 10.0, 40), call(2.0, 5.0, 110), call(11.0, 14.0, 30), call(15.0, 19.0, 20)]
    path = tmp_path / "run.jsonl"
    path.write_text(as_lines(events), encoding="utf-8")
    assert main(["replay", str(path), "--max-total-tokens", "100", "--report", str(tmp_path / "r.html")]) == 1
    said = capsys.readouterr().out
    assert "would stop the run at event 2, after 5.0 s: total tokens 110 reached the limit 100." in said
    assert "Spent with the fuse: 2 model calls, 0 tool calls, 150 tokens, cost 0.0000.\nThat includes 1 under way at the stop: event 1." in said
    assert "Potential saving: 2 model calls, 0 tool calls, 50 tokens, cost 0.0000." in said
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    for words in ("would save 25% of the tokens", "a potential saving", "1 call under way: 40 more", "In production the saving also depends",
                  "under way at the stop, counts as spent", "would not begin", "150 of 200"):
        assert words in page
    result = replay(events, Limits(max_total_tokens=1000))
    page = visual.report(result, events)
    assert "replay of a recorded run" in page and "potential" not in page.partition("<desc>")[0] + page.partition("</desc>")[2]
