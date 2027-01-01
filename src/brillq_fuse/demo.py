"""The built-in tour: a recorded run of an agent that polls an order forever, replayed with a fuse."""

from __future__ import annotations

import json

from . import __version__
from ._console import (
    bad,
    bar,
    heading,
    ok,
    paint,
    save_report,
    say,
    table,
    title,
    try_it,
    verdict,
    welcome,
)
from .fuse import Limits, Prices
from .replay import load_events, replay

NAME = "brillQ Fuse"
TAGLINE = "A circuit breaker for agents that loop or overspend."
COMMANDS = [
    ("brillq-fuse demo", "a short tour on built-in sample data, no setup needed"),
    ("brillq-fuse replay run.jsonl", "what the default limits could have saved on a past run"),
    ("brillq-fuse replay trace.json --max-cost 1.5 --prices prices.json", "the same on an OTLP trace, with a budget"),
    ("brillq-fuse savings reports.jsonl", "what many runs in production spent after the trip"),
    ("brillq-fuse --help", "every command and option"),
]
PRICES = {"model-a": [3.0, 15.0, 0.3]}  # example prices per 1M tokens: input, output, cached input
POLLS = 40


def recorded_run() -> str:
    """A run in which the agent checks the same order again and again while its context grows."""
    events = [
        {"type": "llm", "model": "model-a", "usage": {"input_tokens": 1800, "output_tokens": 220}},
        {"type": "tool", "name": "search_orders", "args": {"customer": "C-1042"}, "result": "orders: 77812, 77815, 77830"},
    ]
    for number in range(POLLS):
        events.append({"type": "llm", "model": "model-a",
                       "usage": {"input_tokens": 2300 + 450 * number, "output_tokens": 160}})
        events.append({"type": "tool", "name": "get_order_status", "args": {"order_id": "77830"},
                       "result": "status: pending"})
    return "\n".join(json.dumps(event) for event in events)


def intro() -> int:
    return welcome(NAME, __version__, TAGLINE, COMMANDS)


def run(report: str | None = None) -> int:
    title(NAME, TAGLINE, "demo")
    say("A support agent was asked when order 77830 ships. The order is pending, so the agent")
    say(f"asks again. And again. {POLLS} times, each call re-reading a longer conversation.")
    events = load_events(recorded_run())
    prices = Prices.from_json(json.dumps(PRICES))
    free = replay(events, Limits(max_no_progress=None), prices)
    fused = replay(events, Limits(), prices)
    total_tokens = free.used["usage"]["total_tokens"]
    total_cost = free.used["cost"]

    heading("The recorded run, as it happened")
    bad(f"{free.used['steps']} model calls, {free.used['tool_calls']} tool calls, {total_tokens:,} tokens, "
        f"cost {total_cost:.2f} USD, no answer")

    heading("The same run replayed with the default limits")
    used, saved = fused.used, fused.saved
    assert fused.stopped_at is not None and fused.trip is not None
    ok(f"would stop at event {fused.stopped_at + 1} of {fused.events}: {fused.trip['message'].removeprefix('run: ')}")
    rows = [
        ("tokens", bar(used["usage"]["total_tokens"], total_tokens, good_high=False), f"{used['usage']['total_tokens']:,} of {total_tokens:,}"),
        ("cost", bar(used["cost"], total_cost, good_high=False), f"{used['cost']:.2f} of {total_cost:.2f} USD"),
        ("model calls", bar(used["steps"], free.used["steps"], good_high=False), f"{used['steps']} of {free.used['steps']}"),
    ]
    table(rows)
    share = saved["cost"] / total_cost if total_cost else 0.0
    verdict(f"A potential saving of {share:.0%} of the cost: {saved['model_calls']} model calls and {saved['total_tokens']:,} tokens.")
    say(paint("Computed by replaying the recorded run through the fuse; prices are example values.", "dim"))
    say("In a live agent the same rule raises FuseTripped and lets no further call begin, and so do")
    say("budgets for tokens, cost, time and calls. An order that changes its status would trip nothing.")
    if report:
        from . import visual

        save_report(report, visual.draw(fused, events, prices), visual.report(fused, events, prices))
    try_it("brillq-fuse replay your-run.jsonl --max-cost 2 --prices prices.json",
           lead="Replay one of your own runs (JSON lines or an OTLP trace):")
    return 0
