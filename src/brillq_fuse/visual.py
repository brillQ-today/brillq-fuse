"""The picture and the report of a replayed run: what was spent, where the fuse blew, what was never spent."""

from __future__ import annotations

from collections.abc import Sequence

from ._stage import Stage, cell, grid, page, section
from .fuse import Prices
from .replay import Event, ReplayResult


def _money(value: float) -> str:
    return f"{value:,.2f}" if value >= 0.01 else f"{value:.4f}"


def _spending(events: Sequence[Event], prices: Prices | None, use_cost: bool) -> list[float]:
    """What the run had spent after each event."""
    total, spent = 0.0, []
    for event in events:
        if event.type == "llm" and event.usage is not None:
            price = prices.find(event.model) if use_cost and prices else None
            total += price.cost(event.usage) if price else 0.0 if use_cost else event.usage.total_tokens
        spent.append(total)
    return spent


def _reason(result: ReplayResult) -> str:
    return str((result.trip or {}).get("message", "")).removeprefix("run: ")


def _count(value: float) -> str:
    """A number of tokens, shortened from ten million on so that it fits next to the axis."""
    for size, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if value >= max(size, 1e7):
            return f"{value / size:,.1f}{unit}"
    return f"{value:,.0f}"


def draw(result: ReplayResult, events: Sequence[Event], prices: Prices | None = None) -> Stage:
    """Draw the replay: the recorded spending as a pencil line, the part the fuse allows in gold."""
    in_cost = bool(prices) and _spending(events, prices, True)[-1:] > [0.0]
    spent = _spending(events, prices, in_cost) or [0.0]
    whole = spent[-1] or 1.0
    stop = result.stopped_at
    saved = float(result.saved.get("cost" if in_cost else "total_tokens", 0.0)) if stop is not None else 0.0
    kept = whole - saved
    share = f"{saved / whole:.0%}"
    if stop is None:
        verdict, marked = f"All {result.events} events stay within every limit.", "within every limit"
    else:
        marked = f"{share} of the {'cost' if in_cost else 'tokens'}"
        verdict = f"Stopped at event {stop + 1} of {result.events}. {marked} never spent."
    stage = Stage(1200, 640, f"brillQ Fuse: {verdict}", "Spending over the events of the run, and the point where the fuse stopped it.")
    top = stage.heading("Fuse", verdict, marked, _reason(result))
    left, right, floor, ceiling = 118.0, 1040.0, 556.0, max(top + 34, 214.0)

    def at(index: float, value: float) -> tuple[float, float]:
        return left + (right - left) * index / max(1, len(spent) - 1), floor - (floor - ceiling) * value / whole

    line = [at(i, value) for i, value in enumerate(spent)]
    unit = (lambda v: f"{_money(v)}") if in_cost else _count
    if stop is not None:
        past = line[stop:]
        stage.area([*past, (right, floor), (past[0][0], floor)], "redwash", 1.5)
    stage.line((left, floor), (right + 26, floor), "ink", 2.2, 0.2, twice=True)
    stage.line((left, floor), (left, ceiling - 14), "ink", 2.2, 0.2, twice=True)
    stage.text(left - 12, floor + 5, "0", 15, "mono", "soft", "end", 0.4)
    stage.text(left - 12, ceiling + 5, unit(whole), 15, "mono", "soft", "end", 0.4)
    stage.text(left, ceiling - 26, "cost" if in_cost else "tokens", 15, "title", "soft", "start", 0.4)
    stage.text(right + 26, floor + 42, "events of the run", 15, "title", "soft", "end", 0.4)
    for index, event in enumerate(events):
        if len(events) <= 240:
            x = at(index, 0)[0]
            stage.dot((x, floor + 12), 2.6, "ink" if event.type == "tool" else "gold", 0.5 + 0.6 * index / len(events))
    if stop is None:
        stage.curve(line, "gold", 4.5, 0.8, 1.6)
        stage.tick(line[-1][0] + 14, line[-1][1], 26, "gold", 2.3)
        stage.note(left + 40, ceiling + 40, ["nothing to stop here"], 27, at=2.4)
        return stage
    stage.curve(line[stop:], "red", 2.6, 1.5, 1.4, "7 8")
    stage.curve(line[: stop + 1], "gold", 5, 0.7, 0.8)
    x = line[stop][0]
    stage.line((x, floor + 4), (x, ceiling - 8), "ink", 2.4, 1.3, twice=True)
    _blown_fuse(stage, x, (ceiling + floor) / 2 - 30, 1.7)
    near = x < 620
    side = 1 if near else -1
    anchor = "start" if near else "end"
    stage.note(x + side * 66, ceiling + 22, [f"the fuse blew here, at {unit(kept)}"], 28, at=2.0, anchor=anchor)
    stage.arrow((x + side * 60, ceiling + 18), (x + side * 24, (ceiling + floor) / 2 - 52), at=2.2, bend=0.25 * side)
    middle = at(stop + (len(spent) - 1 - stop) * 0.72, 0)
    if right - x > 330:
        stage.note(middle[0] - 40, floor - 74, [f"{unit(saved)} never spent"], 32, "red", 2.4)
    stage.dot(line[-1], 6, "red", 2.6)
    stage.text(right + 14, line[-1][1] - 12, "without", 16, "title", "red", "start", 2.6)
    stage.text(right + 14, line[-1][1] + 8, "the fuse", 16, "title", "red", "start", 2.6)
    return stage


def _blown_fuse(stage: Stage, x: float, y: float, at: float) -> None:
    """A glass fuse with a snapped wire, drawn over the line where the run was stopped."""
    stage.box(x - 17, y, 34, 78, "ink", "card", 2, at)
    stage.box(x - 20, y - 12, 40, 14, "ink", "gold", 2, at)
    stage.box(x - 20, y + 76, 40, 14, "ink", "gold", 2, at)
    stage.path(f"M{x:.1f} {y + 4:.1f}q-7 12 0 20l-5 7", "red", 2.6, at + 0.4, 0.3)
    stage.path(f"M{x:.1f} {y + 74:.1f}q7 -12 0 -19l5 -8", "red", 2.6, at + 0.4, 0.3)


def report(result: ReplayResult, events: Sequence[Event], prices: Prices | None = None) -> str:
    """The HTML report: the picture, the figures and every event with what it had spent."""
    used, saved = result.used, result.saved
    facts: list[tuple[str, object]] = [
        ("Model calls made", used["steps"]), ("Tool calls made", used["tool_calls"]),
        ("Tokens spent", f"{used['usage']['total_tokens']:,}"), ("Cost", _money(used["cost"]) if prices else "no prices given")]
    if result.stopped_at is not None:
        facts += [("Tokens never spent", f"{saved['total_tokens']:,}"), ("Calls never made", saved["model_calls"] + saved["tool_calls"])]
    tokens = _spending(events, prices, False)
    rows = []
    stop = result.stopped_at
    for index, event in enumerate(events):
        if stop is not None and index > stop + 5:
            break
        what = event.model or "model" if event.type == "llm" else event.name
        detail = f"{event.usage.total_tokens:,} tokens" if event.usage is not None else str(event.error or event.result or "")[:160]
        state = (cell("stopped", "bad") if index == stop else cell("avoided", "soft") if stop is not None and index > stop
                 else cell("failed", "warn") if event.error else cell("ran", "good"))
        rows.append([cell(index + 1), cell("model call" if event.type == "llm" else "tool call"), cell(what, "code"), cell(detail),
                     cell(f"{tokens[index]:,.0f}"), state])
    note = ""
    if len(rows) < len(events):
        note = f"<p>{cell(f'{len(events) - len(rows)} more recorded events after these, all avoided.', 'soft')}</p>"
    table = grid(["#", "Event", "Name", "Result", "Tokens so far", "With the fuse"], rows)
    return page(draw(result, events, prices), facts, [section("Event by event", table + note)], "brillq-fuse")
