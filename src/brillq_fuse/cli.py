"""Command line interface: ``brillq-fuse replay`` a recorded run against limits, or add up the ``savings`` of many runs."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import __version__
from ._console import echo, report_option, run_cli, save_report
from .fuse import Limits, Prices, counted
from .replay import load_events, replay
from .savings import load_reports, sum_reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brillq-fuse",
        description="Replay a recorded agent run (JSON Lines events or OTLP JSON traces) "
        "against budgets and loop rules, and show where it would have stopped and what that could have saved. "
        "Or add up the reports of runs in production.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    report_option(sub.add_parser("demo", help="a short tour on built-in sample data, no setup needed"))
    cmd = sub.add_parser("replay", help="replay a recorded run")
    cmd.add_argument("events", help="events file (.jsonl) or OTLP JSON trace, or - for stdin")
    cmd.add_argument("--prices", help="JSON file: {\"model or pattern\": [input, output, cached_input]}")
    cmd.add_argument("--max-total-tokens", type=int, help="tokens of the whole run, input and output together")
    cmd.add_argument("--max-input-tokens", type=int, help="input tokens of the whole run")
    cmd.add_argument("--max-output-tokens", type=int, help="output tokens of the whole run")
    cmd.add_argument("--max-cost", type=float, help="cost of the whole run, in the currency of --prices")
    cmd.add_argument("--max-seconds", type=float, help="running time in seconds")
    cmd.add_argument("--max-steps", type=int, help="model calls")
    cmd.add_argument("--max-tool-calls", type=int, help="tool calls")
    cmd.add_argument("--max-input-tokens-per-call", type=int, help="input tokens of a single model call")
    cmd.add_argument("--max-no-progress", type=int, default=4, help="calls in a row that bring nothing new (4; 0 for no limit)")
    cmd.add_argument("--max-error-streak", type=int, default=5, help="calls in a row that fail (5; 0 for no limit)")
    cmd.add_argument("--may-repeat", action="append", default=[], metavar="TOOL",
                     help="a tool that may repeat itself, such as one that waits for a job; can be given several times")
    cmd.add_argument("--json", action="store_true", help="print JSON")
    report_option(cmd)
    cmd = sub.add_parser("savings", help="add up the reports of many runs in production")
    cmd.add_argument("reports", help="file with what fuse.report() gave for each run, one per line (.jsonl), or - for stdin")
    cmd.add_argument("--json", action="store_true", help="print JSON")
    report_option(cmd)
    return parser


def _main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return _savings(args) if args.command == "savings" else _replay(args)


def _read(path: str) -> str:
    raw = sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes()
    return raw.decode(json.detect_encoding(raw))


def _replay(args: argparse.Namespace) -> int:
    prices = Prices(json.loads(Path(args.prices).read_bytes())) if args.prices else None
    events = load_events(_read(args.events))
    if not events:
        raise ValueError(f"no model or tool calls recognised in {args.events}")
    if args.max_cost is not None and prices is None:
        raise ValueError("--max-cost needs --prices")
    limits = Limits(
        max_total_tokens=args.max_total_tokens, max_input_tokens=args.max_input_tokens,
        max_output_tokens=args.max_output_tokens, max_cost=args.max_cost,
        max_seconds=args.max_seconds, max_steps=args.max_steps, max_tool_calls=args.max_tool_calls,
        max_input_tokens_per_call=args.max_input_tokens_per_call,
        max_no_progress=args.max_no_progress or None,
        max_error_streak=args.max_error_streak or None,
        may_repeat=args.may_repeat,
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
        echo(f"{counted(result.events, 'event')}: {spent}.")
        echo("The run stays within every limit.")
    else:
        saved = result.saved
        after = "" if result.stopped_after is None else f", after {result.stopped_after:,.1f} s"
        echo(f"A replay of {counted(result.events, 'event')}. The fuse would stop the run at event {result.stopped_at + 1}{after}: "
             f"{result.trip['message'].removeprefix('run: ')}.")
        echo(f"Spent with the fuse: {spent}.")
        if result.under_way:
            echo(f"That includes {len(result.under_way)} under way at the stop: event "
                 + ", ".join(str(index + 1) for index in result.under_way) + ".")
        echo(f"Potential saving: {_spent(saved)}.")
        unknown = sum(event.type == "tool" and not event.has_result and event.error is None for event in events)
        if unknown and result.trip["reason"] == "no_progress":
            echo(f"The recording does not say what {unknown} of the tool calls returned. They are compared by their arguments alone.")
    _gaps(used)
    return 0 if result.stopped_at is None else 1


def _savings(args: argparse.Namespace) -> int:
    reports = load_reports(_read(args.reports))
    sums = sum_reports(reports)
    watched, guarded = sums["watched"], sums["guarded"]
    if not watched["runs"] + guarded["runs"]:
        raise ValueError(f"no report of a run in {args.reports}" + (", only reports of child fuses" if reports else ""))
    if args.report:
        from . import visual

        save_report(args.report, visual.draw_savings(sums, reports), visual.report_savings(sums, reports))
    if args.json:
        echo(json.dumps(sums, indent=2))
        return 0
    echo(f"{counted(watched['runs'] + guarded['runs'], 'run')}. Costs are in the currency of your price list.")
    if watched["runs"]:
        echo(f"Watched (the fuse takes notes, the run goes on): {watched['tripped']} of {watched['runs']} runs tripped{_reasons(watched)}.")
        echo(f"  Spent after the trip, measured: {_spent(watched['spent_after_trip'])}.")
        echo(f"  Spent in all watched runs: {_spent(watched['spent'])}.")
    if guarded["runs"]:
        echo(f"Guarded (the fuse stops the run): {guarded['tripped']} of {guarded['runs']} runs tripped{_reasons(guarded)}.")
        echo(f"  Spent in the runs that tripped: {_spent(guarded['spent_in_tripped_runs'])}.")
        echo(f"  Calls refused: {guarded['refused_calls']:,}. What they would have cost is not known.")
        if any(guarded["spent_after_trip"].values()):
            echo(f"  Spent after the trip all the same: {_spent(guarded['spent_after_trip'])}. "
                 "A call that is only recorded, without before_llm or before_tool, cannot be refused.")
    if sums["reports_of_children"]:
        echo(f"Reports of child fuses left out, because their team's report holds what they spent: {sums['reports_of_children']}")
    _gaps(sums)
    return 0


def _spent(amounts: Mapping[str, float]) -> str:
    return _calls(amounts["model_calls"], amounts["tool_calls"], amounts["total_tokens"], amounts["cost"])


def _calls(models: float, tools: float, tokens: float, cost: float) -> str:
    return f"{counted(models, 'model call')}, {counted(tools, 'tool call')}, {counted(f'{tokens:,}', 'token')}, cost {cost:.4f}"


def _reasons(group: Mapping[str, Any]) -> str:
    found = ", ".join(f"{reason} {count}" for reason, count in sorted(group["reasons"].items(), key=lambda item: -item[1]))
    return f" ({found})" if found else ""


def _gaps(used: Mapping[str, Any]) -> None:
    """Names what is missing in the costs."""
    if used["unpriced_models"]:
        echo("No price for: " + ", ".join(used["unpriced_models"]))
    if used["unmetered_calls"]:
        echo(f"Model calls without usage: {used['unmetered_calls']}")


def main(argv: list[str] | None = None) -> int:
    """Entry point: welcome screen without arguments, the demo, and messages instead of tracebacks."""
    from . import demo

    return run_cli(_main, "brillq-fuse", argv, intro=demo.intro, demo=demo.run)
