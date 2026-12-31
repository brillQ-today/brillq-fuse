"""Command line interface: ``brillq-fuse replay`` a recorded run against budgets."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

from . import __version__
from ._console import echo, report_option, run_cli, save_report
from .fuse import Limits, Prices
from .replay import load_events, replay


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brillq-fuse",
        description="Replay a recorded agent run (JSON Lines events or OTLP JSON traces) "
        "against budgets and loop rules, and show where it would have stopped and what that could have saved.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    report_option(sub.add_parser("demo", help="a short tour on built-in sample data, no setup needed"))
    cmd = sub.add_parser("replay", help="replay a recorded run")
    cmd.add_argument("events", help="events file (.jsonl) or OTLP JSON trace, or - for stdin")
    cmd.add_argument("--prices", help="JSON file: {\"model or pattern\": [input, output, cached_input]}")
    cmd.add_argument("--max-total-tokens", type=int)
    cmd.add_argument("--max-input-tokens", type=int)
    cmd.add_argument("--max-output-tokens", type=int)
    cmd.add_argument("--max-cost", type=float)
    cmd.add_argument("--max-seconds", type=float)
    cmd.add_argument("--max-steps", type=int)
    cmd.add_argument("--max-tool-calls", type=int)
    cmd.add_argument("--max-input-tokens-per-call", type=int)
    cmd.add_argument("--max-identical-calls", type=int, default=4)
    cmd.add_argument("--max-no-progress", type=int, default=3)
    cmd.add_argument("--max-cycle-repeats", type=int, default=3)
    cmd.add_argument("--max-error-streak", type=int, default=5)
    cmd.add_argument("--json", action="store_true", help="print JSON")
    report_option(cmd)
    return parser


def _main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw = sys.stdin.buffer.read() if args.events == "-" else Path(args.events).read_bytes()
    prices = Prices(json.loads(Path(args.prices).read_bytes())) if args.prices else None
    events = load_events(raw.decode(json.detect_encoding(raw)))
    if not events:
        raise ValueError(f"no model or tool calls recognised in {args.events}")
    if args.max_cost is not None and prices is None:
        raise ValueError("--max-cost needs --prices")
    limits = Limits(
        max_total_tokens=args.max_total_tokens, max_input_tokens=args.max_input_tokens,
        max_output_tokens=args.max_output_tokens, max_cost=args.max_cost,
        max_seconds=args.max_seconds, max_steps=args.max_steps, max_tool_calls=args.max_tool_calls,
        max_input_tokens_per_call=args.max_input_tokens_per_call,
        max_identical_calls=args.max_identical_calls or None,
        max_no_progress=args.max_no_progress or None,
        max_cycle_repeats=args.max_cycle_repeats or None,
        max_error_streak=args.max_error_streak or None,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # what they say is printed below
        result = replay(events, limits, prices)
    if args.report:
        from . import visual

        save_report(args.report, visual.draw(result, events, prices), visual.report(result, events, prices))
    if args.json:
        echo(json.dumps(result.__dict__, indent=2, default=str))
        return 1 if result.stopped_at is not None else 0
    used = result.used
    spent = _calls(used["steps"], used["tool_calls"], used["usage"]["total_tokens"], used["cost"])
    if result.stopped_at is None or result.trip is None:
        echo(f"{result.events} events: {spent}.")
        echo("The run stays within every limit.")
    else:
        saved = result.saved
        after = "" if result.stopped_after is None else f", after {result.stopped_after:,.1f} s"
        echo(f"A replay of {result.events} events. The fuse would stop the run at event {result.stopped_at + 1}{after}: "
             f"{result.trip['message'].removeprefix('run: ')}.")
        echo(f"Spent with the fuse: {spent}.")
        if result.under_way:
            echo(f"That includes {len(result.under_way)} under way at the stop: event "
                 + ", ".join(str(index + 1) for index in result.under_way) + ".")
        echo("Potential saving: "
             + _calls(saved["model_calls"], saved["tool_calls"], saved["total_tokens"], saved["cost"]) + ".")
    if used["unpriced_models"]:
        echo("No price for: " + ", ".join(used["unpriced_models"]))
    if used["unmetered_calls"]:
        echo(f"Model calls without usage: {used['unmetered_calls']}")
    return 0 if result.stopped_at is None else 1


def _calls(models: int, tools: int, tokens: int, cost: float) -> str:
    return f"{models} model calls, {tools} tool calls, {tokens:,} tokens, cost {cost:.4f}"


def main(argv: list[str] | None = None) -> int:
    """Entry point: welcome screen without arguments, the demo, and messages instead of tracebacks."""
    from . import demo

    return run_cli(_main, "brillq-fuse", argv, intro=demo.intro, demo=demo.run)
