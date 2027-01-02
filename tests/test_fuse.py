import json

import pytest

from brillq_fuse import Fuse, FuseTripped, Limits, Price, Prices, Usage, read_usage
from brillq_fuse.cli import main


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


OPENAI_CHAT = {"model": "gpt-x", "usage": {"prompt_tokens": 1000, "completion_tokens": 200,
               "total_tokens": 1200, "prompt_tokens_details": {"cached_tokens": 400},
               "completion_tokens_details": {"reasoning_tokens": 50}}}
OPENAI_RESPONSES = {"model": "gpt-x", "usage": {"input_tokens": 900, "output_tokens": 100,
                    "total_tokens": 1000, "input_tokens_details": {"cached_tokens": 300},
                    "output_tokens_details": {"reasoning_tokens": 20}}}
ANTHROPIC = {"model": "claude-x", "usage": {"input_tokens": 50, "output_tokens": 300,
             "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 100}}
GEMINI = {"model_version": "gemini-x", "usage_metadata": {"prompt_token_count": 700,
          "candidates_token_count": 80, "thoughts_token_count": 40, "cached_content_token_count": 200,
          "total_token_count": 820}}
BEDROCK = {"usage": {"inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 90,
           "cacheWriteInputTokens": 0, "totalTokens": 105}}


def test_usage_from_each_provider():
    assert read_usage(OPENAI_CHAT) == Usage(1000, 200, 400, 0, 50)
    assert read_usage(OPENAI_RESPONSES) == Usage(900, 100, 300, 0, 20)
    assert read_usage(ANTHROPIC) == Usage(2150, 300, 2000, 100, 0)
    assert read_usage(GEMINI) == Usage(700, 120, 200, 0, 40)
    assert read_usage(BEDROCK) == Usage(100, 5, 90, 0, 0)
    assert read_usage({"nothing": 1}) is None


def test_usage_from_sdk_like_objects():
    class Details:
        cached_tokens = 10

    class UsageObj:
        prompt_tokens = 100
        completion_tokens = 7
        prompt_tokens_details = Details()
        completion_tokens_details = None

    class Response:
        model = "m"
        usage = UsageObj()

    assert read_usage(Response()) == Usage(100, 7, 10, 0, 0)


def test_cost_uses_cached_and_cache_write_prices():
    price = Price(input=2.0, output=10.0, cached_input=0.5, cache_write=2.5)
    usage = Usage(input_tokens=1_000_000, output_tokens=100_000, cached_input_tokens=400_000,
                  cache_write_tokens=100_000)
    assert price.cost(usage) == pytest.approx((500_000 * 2 + 400_000 * 0.5 + 100_000 * 2.5 + 100_000 * 10) / 1e6)
    prices = Prices({"gpt-*": (1, 2), "gpt-x*": (3, 4), "*": (9, 9)})
    assert prices.find("gpt-x-mini").input == 3
    assert prices.find("gpt-4").input == 1
    assert prices.find("other").input == 9


def test_token_and_cost_budgets_trip():
    fuse = Fuse(Limits(max_total_tokens=3000), Prices({"*": (1, 1)}))
    fuse.record_llm(OPENAI_CHAT)
    with pytest.raises(FuseTripped) as caught:
        fuse.record_llm(OPENAI_CHAT)
        fuse.record_llm(OPENAI_CHAT)
    assert caught.value.trip.reason == "total_tokens"
    assert fuse.tripped
    with pytest.raises(FuseTripped):
        fuse.check()
    costly = Fuse(Limits(max_cost=0.002), {"gpt-x": (1.0, 1.0)})
    costly.record_llm(OPENAI_CHAT)
    with pytest.raises(FuseTripped) as caught:
        costly.before_llm()
        costly.record_llm(OPENAI_CHAT)
    assert caught.value.trip.reason == "cost"


def test_steps_are_checked_before_the_call():
    fuse = Fuse(Limits(max_steps=2))
    calls = []

    @fuse.watch
    def ask(prompt, model="gpt-x"):
        calls.append(prompt)
        return OPENAI_RESPONSES

    ask("a")
    ask("b")
    with pytest.raises(FuseTripped):
        ask("c")
    assert calls == ["a", "b"]


def test_time_budget_with_clock():
    clock = FakeClock()
    fuse = Fuse(Limits(max_seconds=10), clock=clock)
    fuse.before_tool("search", {"q": 1})
    clock.now = 11
    with pytest.raises(FuseTripped) as caught:
        fuse.before_tool("search", {"q": 2})
    assert caught.value.trip.reason == "seconds"


def test_calls_that_bring_nothing_new_trip():
    fuse = Fuse(Limits(max_no_progress=3))
    ran = []

    @fuse.tool
    def search(query):
        ran.append(query)
        return f"results for {query}"

    search(query="cats")
    search(query="dogs")
    search(query="cats")
    search(query="birds")  # something else in between: the row begins anew
    search(query="cats")
    search(query="dogs")
    with pytest.raises(FuseTripped) as caught:
        search(query="cats")
    assert caught.value.trip.reason == "no_progress"
    assert ran == ["cats", "dogs", "cats", "birds", "cats", "dogs", "cats"]
    with pytest.raises(FuseTripped):
        search(query="fish")
    assert ran[-1] == "cats"  # refused before it runs


def test_no_progress_and_error_streak_by_hand():
    fuse = Fuse(Limits(max_no_progress=3))
    for _ in range(3):
        fuse.before_tool("status", {"job": 1})
        fuse.after_tool("status", {"job": 1}, {"state": "pending"})
    fuse.before_tool("status", {"job": 1})
    with pytest.raises(FuseTripped) as caught:
        fuse.after_tool("status", {"job": 1}, {"state": "pending"})
    assert caught.value.trip.reason == "no_progress"

    errors = Fuse(Limits(max_error_streak=3))
    for n in range(2):
        errors.after_tool("fetch", {"url": n}, error=TimeoutError("slow"))
    with pytest.raises(FuseTripped) as caught:
        errors.after_tool("fetch", {"url": 9}, error="timeout")
    assert caught.value.trip.reason == "error_streak"


def test_flag_mode_records_without_raising():
    trips = []
    fuse = Fuse(Limits(max_steps=1), raise_on_trip=False, on_trip=trips.append)
    fuse.record_llm(usage=Usage(10, 10))
    fuse.record_llm(usage=Usage(10, 10))
    assert fuse.tripped and trips[0].reason == "steps"
    assert fuse.report()["trip"]["reason"] == "steps"


def test_warning_callback_fires_once():
    seen = []
    fuse = Fuse(Limits(max_total_tokens=1000, warn_at=0.5), on_warn=lambda *a: seen.append(a))
    fuse.record_llm(usage=Usage(400, 200))
    fuse.record_llm(usage=Usage(100, 50))
    assert seen == [("total_tokens", 600, 1000)]


def test_child_fuses_share_the_parent_budget():
    team = Fuse(Limits(max_total_tokens=1000))
    writer = team.child("writer", Limits(max_total_tokens=800))
    critic = team.child("critic")
    writer.record_llm(usage=Usage(300, 300))
    with pytest.raises(FuseTripped) as caught:
        critic.record_llm(usage=Usage(300, 200))
    assert team.tripped and caught.value.trip.reason == "total_tokens"
    assert team.report()["steps"] == 2 and critic.report()["steps"] == 1


def test_per_call_input_limit_and_per_tool_limit():
    fuse = Fuse(Limits(max_input_tokens_per_call=500, max_calls_per_tool={"send_email": 1}))
    with pytest.raises(FuseTripped):
        fuse.record_llm(usage=Usage(600, 1))
    other = Fuse(Limits(max_calls_per_tool={"send_email": 1}))
    other.before_tool("send_email", {"to": "a"})
    other.after_tool("send_email", {"to": "a"}, "sent")
    with pytest.raises(FuseTripped):
        other.before_tool("send_email", {"to": "b"})


def test_budget_note_and_remaining():
    fuse = Fuse(Limits(max_total_tokens=10_000, max_tool_calls=5))
    fuse.record_llm(usage=Usage(1000, 500))
    assert fuse.remaining() == {"total_tokens": 8500, "tool_calls": 5}
    assert fuse.budget_note() == "Remaining budget for this task: 8,500 tokens, 5 tool calls. Plan to finish within it."


def test_replay_cli_jsonl(tmp_path, capsys):
    events = [{"type": "llm", "model": "gpt-x", "usage": {"input_tokens": 1000, "output_tokens": 100}}]
    for _ in range(6):
        events.append({"type": "tool", "name": "search", "args": {"q": "same"}, "result": "none"})
        events.append({"type": "llm", "model": "gpt-x", "usage": {"input_tokens": 1000, "output_tokens": 100}})
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"gpt-x": [1.0, 4.0]}), encoding="utf-8")
    assert main(["replay", str(path), "--prices", str(prices)]) == 1
    out = capsys.readouterr().out
    assert "would stop the run at event 10: 4 calls in a row brought nothing new: search." in out
    assert "Potential saving: 2 model calls, 1 tool call, 2,200 tokens" in out
    assert main(["replay", str(path), "--max-no-progress", "none"]) == 0


def test_replay_otlp_trace(tmp_path, capsys):
    def span(name, start, attrs, status=None):
        out = {"name": name, "spanId": f"{start:016x}", "startTimeUnixNano": str(start * 10**9),
               "endTimeUnixNano": str(start * 10**9 + 5 * 10**8),
               "attributes": [{"key": k, "value": {"intValue": str(v)} if isinstance(v, int) else {"stringValue": v}}
                              for k, v in attrs.items()]}
        if status:
            out["status"] = {"code": 2}
        return out

    spans = [span("chat m", 0, {"gen_ai.operation.name": "chat", "gen_ai.request.model": "m",
                                "gen_ai.usage.input_tokens": 5000, "gen_ai.usage.output_tokens": 500})]
    for second in range(1, 4):
        spans.append(span("execute_tool fetch", second, {"gen_ai.operation.name": "execute_tool",
                                                        "gen_ai.tool.name": "fetch", "error.type": "timeout"}, True))
    trace = {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(trace), encoding="utf-8")
    assert main(["replay", str(path), "--max-error-streak", "3", "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["trip"]["reason"] == "error_streak" and data["used"]["usage"]["input_tokens"] == 5000


def test_one_thing_is_told_as_one(tmp_path, capsys):
    fuse = Fuse(Limits(max_total_tokens=1, max_steps=1, max_tool_calls=1, max_seconds=1), clock=FakeClock())
    assert fuse.budget_note() == "Remaining budget for this task: 1 token, 1 second, 1 model call, 1 tool call. Plan to finish within it."
    once = Fuse(Limits(max_calls_per_tool={"pay": 1}))
    once.after_tool(once.before_tool("pay"), result="paid")
    with pytest.raises(FuseTripped, match=r"pay would run more than once$"):
        once.before_tool("pay")
    path = tmp_path / "run.jsonl"
    path.write_text('{"type": "llm", "model": "m", "usage": {"input_tokens": 1, "output_tokens": 0}}\n', encoding="utf-8")
    assert main(["replay", str(path)]) == 0
    assert capsys.readouterr().out.startswith("1 event: 1 model call, 0 tool calls, 1 token, cost 0.0000.")
