"""Cases at the edge: patterns that run on, attributes without a value, and usage that is already read."""

import json

import pytest

from brillq_fuse import Fuse, FuseTripped, Limits, Prices, Usage
from brillq_fuse.fuse import find_cycle
from brillq_fuse.replay import Event, load_events, replay
from brillq_fuse.usage import read_usage


def test_a_cycle_is_counted_as_far_back_as_it_goes():
    assert find_cycle(["x"] + ["a", "b"] * 5, max_length=4, repeats=3) == (["a", "b"], 5)
    assert find_cycle(["a", "b"] * 2, max_length=4, repeats=3) is None
    assert find_cycle(["a"] * 12, max_length=4, repeats=3) is None  # the same call again is another rule


def test_an_awaitable_result_of_a_plain_function_is_guarded_too():
    import asyncio

    fuse = Fuse(Limits(max_no_progress=2, max_identical_calls=None))

    async def answer():
        return "pending"

    @fuse.tool
    def status(order):  # not an async function, but it returns something to await
        return answer()

    async def run():
        assert await status(1) == "pending"
        with pytest.raises(FuseTripped, match="same result"):
            await status(1)

    asyncio.run(run())
    assert fuse.report()["tool_calls"] == 2


def test_usage_that_is_already_read_passes_through():
    usage = Usage(10, 5)
    assert read_usage(usage) is usage

    class Response:
        def model_dump(self):
            return usage

    assert read_usage(Response()) is usage


def test_an_attribute_without_a_value_and_other_kinds_of_spans():
    def span(name, start, **attributes):
        return {"name": name, "spanId": name, "startTimeUnixNano": str(start), "endTimeUnixNano": str(start + 5),
                "attributes": [{"key": key, "value": value} for key, value in attributes.items()]}

    trace = {"resourceSpans": [{"scopeSpans": [{"spans": [
        span("agent", 1, **{"gen_ai.operation.name": {"stringValue": "invoke_agent"}}),
        span("chat", 2, **{"gen_ai.operation.name": {"stringValue": "chat"}, "gen_ai.request.model": {},
                           "gen_ai.usage.input_tokens": {"intValue": "7"}}),
    ]}]}]}
    events = load_events(json.dumps(trace))
    assert [event.type for event in events] == ["llm"]  # the span around the agent is not a model call
    assert events[0].model is None and events[0].usage.input_tokens == 7


def test_a_recording_that_only_mentions_spans_is_read_line_by_line():
    lines = [{"type": "tool", "name": "search", "args": {"q": "resourceSpans"}, "result": "none"},
             {"type": "llm", "model": "m", "usage": {"input_tokens": 1, "output_tokens": 1}}]
    events = load_events("\n".join(json.dumps(line) for line in lines))
    assert [event.type for event in events] == ["tool", "llm"]


def test_what_was_saved_counts_calls_tokens_and_cost_after_the_stop():
    call = [Event("tool", name="poll", args={"id": 1}, result="pending", has_result=True),
            Event("llm", model="m", usage=Usage(1_000_000, 0)), Event("llm", model="unknown", usage=None)]
    result = replay(call * 4, Limits(max_no_progress=2, max_identical_calls=None), Prices({"m": (1.0, 2.0)}))
    assert result.stopped_at == 3
    assert result.saved["tool_calls"] == 2 and result.saved["model_calls"] == 6
    assert result.saved["cost"] == pytest.approx(3.0)
