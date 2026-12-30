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
    ("brillq-fuse replay run.jsonl --max-no-progress 3", "what a limit would have saved on a past run"),
    ("brillq-fuse replay trace.json --max-cost 1.5 --prices prices.json", "the same on an OTLP trace"),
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
    no_rules = Limits(max_identical_calls=None, max_no_progress=None, max_cycle_repeats=None, max_error_streak=None)
    free = replay(events, no_rules, prices)
    fused = replay(events, Limits(max_identical_calls=None, max_no_progress=3, max_cycle_repeats=None,
                                  max_error_streak=None), prices)
    total_tokens = free.used["usage"]["total_tokens"]
    total_cost = free.used["cost"]

    heading("The recorded run, as it happened")
    bad(f"{free.used['steps']} model calls, {free.used['tool_calls']} tool calls, {total_tokens:,} tokens, "
        f"cost {total_cost:.2f} USD, no answer")

    heading("The same run with one rule: stop when a call returns the same result 3 times in a row")
    used, saved = fused.used, fused.saved
    if fused.stopped_at is None or fused.trip is None:
        return 1
    ok(f"stopped at event {fused.stopped_at + 1} of {fused.events}: {fused.trip['message'].removeprefix('run: ')}")
    rows = [
        ("tokens", bar(used["usage"]["total_tokens"], total_tokens, good_high=False), f"{used['usage']['total_tokens']:,} of {total_tokens:,}"),
        ("cost", bar(used["cost"], total_cost, good_high=False), f"{used['cost']:.2f} of {total_cost:.2f} USD"),
        ("model calls", bar(used["steps"], free.used["steps"], good_high=False), f"{used['steps']} of {free.used['steps']}"),
    ]
    table(rows)
    share = saved["cost"] / total_cost if total_cost else 0.0
    verdict(f"{share:.0%} of the cost avoided: {saved['model_calls']} model calls and {saved['total_tokens']:,} tokens never spent.")
    say(paint("Computed by replaying the recorded events through the fuse; prices are example values.", "dim"))
    say("In a live agent the same rule raises FuseTripped before the wasted call is made, next to")
    say("budgets for tokens, cost, time and steps, and checks for cycles and error streaks.")
    if report:
        from . import visual

        save_report(report, visual.draw(fused, events, prices), visual.report(fused, events, prices))
    try_it("brillq-fuse replay your-run.jsonl --max-no-progress 3 --max-cost 2 --prices prices.json",
           lead="Replay one of your own runs (JSON lines or an OTLP trace):")
    return 0
