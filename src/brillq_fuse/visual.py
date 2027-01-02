"""The pictures and the reports: a replayed run with the place where a fuse would stop it, and the savings of many runs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import accumulate
from typing import Any

from ._stage import Stage, cell, grid, page, section
from .fuse import Prices, counted
from .replay import Event, ReplayResult, moments

MEANING = ("This is a replay. The recorded run went on to its end, and all of it was spent. The saving is a potential one: what "
           "these limits would have spared if the program had ended the run at the stop. Calls that had begun by then count as "
           "spent. In production the saving also depends on what the program does after the stop, because another attempt has a "
           "cost of its own. To measure it, let a fuse watch real runs without stopping them: its report says what they spent "
           "after the trip.")
TWO_KINDS = ("These are two kinds of runs, and their figures are never added together. In a watched run the fuse trips, takes a note and "
             "lets the run go on, so what comes after the trip was really spent. A fuse that stops would have refused these calls; "
             "what the program had done instead has a cost of its own. In a guarded run the fuse stops the run and refuses every "
             "further call. What these calls would have cost is not known, so no figure is given for them.")


def _money(value: float) -> str:
    """Two digits after the point from 1 on. Below it four, unless two say the same: 0.0126 is not 0.01."""
    return f"{value:,.2f}" if value >= 1 or round(value, 2) == round(value, 4) else f"{value:.4f}"


def _count(value: float) -> str:
    """A number of tokens, shortened from ten million on so that it fits next to the axis."""
    for size, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if value >= max(size, 1e7):
            return f"{value / size:,.1f}{unit}"
    return f"{value:,.0f}"


def _share(part: float, whole: float) -> str:
    percent = 100 * part / whole
    return "less than 1%" if percent < 0.5 else "more than 99%" if 99.5 <= percent < 100 else f"{percent:.0f}%"


def _calls(count: int) -> str:
    return counted(f"{count:,}", "call")


def _spent(event: Event, prices: Prices | None) -> float:
    """What the event cost, or without prices its tokens."""
    if event.type != "llm" or event.usage is None:
        return 0.0
    if prices is None:
        return event.usage.total_tokens
    price = prices.find(event.model)
    return price.cost(event.usage) if price else 0.0


def _reason(result: ReplayResult) -> str:
    return str((result.trip or {}).get("message", "")).removeprefix("run: ")


def _by_end(events: Sequence[Event]) -> list[int]:
    return [index for _, index, ended in moments(events) if ended]


def draw(result: ReplayResult, events: Sequence[Event], prices: Prices | None = None) -> Stage:
    """Draw the replay over the calls in the order in which they ended: the recorded spending as a dashed red line,
    the spending with the fuse in gold, and between them what could be saved."""
    if prices is not None and not any(_spent(event, prices) for event in events):
        prices = None
    order, avoided = _by_end(events), set(result.avoided)
    recorded = [0.0, *accumulate(_spent(events[index], prices) for index in order)]
    fused = [0.0, *accumulate(0.0 if index in avoided else _spent(events[index], prices) for index in order)]
    whole, saved = recorded[-1], recorded[-1] - fused[-1]
    unit = _count if prices is None else _money
    what = "tokens" if prices is None else "cost"
    if result.stopped_at is None:
        marked = "within every limit"
        verdict = f"{'The only event stays' if result.events == 1 else f'All {result.events} events stay'} {marked}."
    else:
        marked = f"{_share(saved, whole)} of the {what}" if saved else _calls(len(avoided)) if avoided else "nothing"
        verdict = f"A stop at event {result.stopped_at + 1} of {result.events} would save {marked}."
    lanes = _lanes(events) if len(events) <= 240 else []
    deep = 11 * min(8, max((lane for *_, lane in lanes), default=0))
    stage = Stage(1200, 640 + deep, f"brillQ Fuse: {verdict}", "A replay of a recorded run: its spending call by call, the point "
                  "where the fuse would stop it, and the spending with the fuse. The saving is a potential one.")
    top = stage.heading("Fuse", verdict, marked, _reason(result))
    stage.text(1140, 62, "replay of a recorded run" + (": a potential saving" if avoided else ""), 17, colour="goldtext",
               anchor="end", at=0.3)
    left, right, floor, ceiling = 118.0, 1010.0, 556.0, max(top + 34, 214.0)

    def at(position: float, value: float) -> tuple[float, float]:
        return left + (right - left) * position / max(1, len(order)), floor - (floor - ceiling) * value / (whole or 1.0)

    stop = len(order) if result.stopped_at is None else len(order) - len(result.under_way) - len(avoided)
    past = [at(position, value) for position, value in enumerate(recorded)][stop:]
    gold = [at(position, value) for position, value in enumerate(fused)]
    if saved:
        stage.area([*past, *reversed(gold[stop:])], "redwash", 1.5)
    stage.line((left, floor), (right + 26, floor), "ink", 2.2, 0.2, twice=True)
    stage.line((left, floor), (left, ceiling - 14), "ink", 2.2, 0.2, twice=True)
    stage.text(left - 12, floor + 5, "0", 15, "mono", "soft", "end", 0.4)
    stage.text(left - 12, ceiling + 5, unit(whole), 15, "mono", "soft", "end", 0.4)
    stage.text(left, ceiling - 26, what, 15, "title", "soft", "start", 0.4)
    stage.text(right + 26, floor + 42 + deep, "calls of the run" + (", in the order in which they ended" if deep else ""), 15,
               colour="soft", anchor="end", at=0.4)
    for index, began, ended, lane in lanes:
        colour = "faint" if index in avoided else "ink" if events[index].type == "tool" else "gold"
        moment, y = 0.5 + 0.6 * ended / len(events), floor + 13 + 11 * min(8, lane)
        if deep:
            stage.curve([(at(began, 0)[0] + 2, y), (at(ended, 0)[0] - 2, y)], colour, 5, moment, 0.3)
        else:
            stage.dot((at(ended, 0)[0], y), 2.6, colour, moment)
    if result.stopped_at is None:
        stage.curve(gold, "gold", 4.5, 0.8, 1.6)
        stage.tick(gold[-1][0] + 14, gold[-1][1], 26, "gold", 2.3)
        stage.note(left + 40, ceiling + 40, ["nothing to stop here"], 27, at=2.4)
        return stage
    stage.curve(past, "red", 2.6, 1.5, 1.4, "7 8")
    stage.curve(gold[: stop + 1], "gold", 5, 0.7, 0.8)
    stage.curve(gold[stop:], "gold", 3, 1.7, 0.8)
    x, level = gold[stop]
    middle = (ceiling + floor) / 2
    fuse = middle - 30 if abs(level - middle) > 75 else level + 40 if level < middle else level - 118  # beside the curve
    stage.line((x, floor + 4 + deep), (x, ceiling - 8), "ink", 2.4, 1.3, twice=True)
    _blown_fuse(stage, x, fuse, 1.7)
    side, anchor = (1, "start") if x < 560 else (-1, "end")
    words = [f"the fuse would blow here, at {unit(fused[stop])}"]
    if result.under_way:
        words.append(f"{_calls(len(result.under_way))} under way: {unit(fused[-1] - fused[stop])} more")
    if side < 0 and level < ceiling + 90:  # the curve is up there, the room is below it
        stage.note(x - 66, floor - 20 - 26 * len(words), words, 28, at=2.0, anchor=anchor)
        stage.arrow((x - 60, floor - 24 - 26 * len(words)), (x - 26, fuse + 96), at=2.2, bend=0.2)
    else:
        stage.note(x + side * 66, ceiling + 22, words, 28, at=2.0, anchor=anchor)
        stage.arrow((x + side * 60, ceiling + 18), (x + side * 24, fuse - 22), at=2.2, bend=0.25 * side)
    place = stop + round((len(order) - stop) * 0.74)
    high, low = at(place, recorded[place])[1], at(place, fused[place])[1]
    if right - x > 330 and low - high > 60:
        stage.note(at(place, 0)[0], (high + low) / 2 + 14, [f"{unit(saved)} could be saved"], 32, "red", 2.4, anchor="middle")
    top, bottom = past[-1][1], gold[-1][1]
    for y, name, value, colour, ink in ((top, "as recorded", whole, "red", "red"),
                                        (min(max(bottom, top + 48), floor - 26), "with the fuse", fused[-1], "gold", "goldtext")):
        stage.dot((right, top if colour == "red" else bottom), 6, colour, 2.6)
        stage.text(right + 16, y - 4, name, 16, colour=ink, at=2.6)
        stage.text(right + 16, y + 16, unit(value), 16, "mono", ink, at=2.6)
    return stage


def _lanes(events: Sequence[Event]) -> list[tuple[int, int, int, int]]:
    """For every event how many others had ended when it began, how many with it when it ended, and a lane in which it
    overlaps with no other. All are in lane 0 when every call waited for the one before."""
    ended, found = 0, []
    began: dict[int, int] = {}
    lanes: dict[int, int] = {}
    busy: list[bool] = []
    for _, index, ends in moments(events):
        if ends:
            ended += 1
            found.append((index, began[index], ended, lanes[index]))
            busy[lanes[index]] = False
        else:
            began[index] = ended
            lane = busy.index(False) if False in busy else len(busy)
            busy[lane:lane + 1] = [True]
            lanes[index] = lane
    return found


def _blown_fuse(stage: Stage, x: float, y: float, at: float) -> None:
    """A glass fuse with a snapped wire, drawn over the line where the run would stop."""
    stage.box(x - 17, y, 34, 78, "ink", "card", 2, at)
    stage.box(x - 20, y - 12, 40, 14, "ink", "gold", 2, at)
    stage.box(x - 20, y + 76, 40, 14, "ink", "gold", 2, at)
    stage.path(f"M{x:.1f} {y + 4:.1f}q-7 12 0 20l-5 7", "red", 2.6, at + 0.4, 0.3)
    stage.path(f"M{x:.1f} {y + 74:.1f}q7 -12 0 -19l5 -8", "red", 2.6, at + 0.4, 0.3)


def report(result: ReplayResult, events: Sequence[Event], prices: Prices | None = None) -> str:
    """The HTML report: the picture, the figures and every event with what the run had spent by then."""
    order, avoided, under_way = _by_end(events), set(result.avoided), set(result.under_way)
    used, saved = result.used, result.saved
    tokens = sum(_spent(event, None) for event in events)
    models = sum(event.type == "llm" for event in events)
    spent = sum(_spent(event, prices) for event in events) if prices else 0.0
    facts: list[tuple[str, object]]
    if result.stopped_at is None:
        facts = [("Model calls", f"{models:,}"), ("Tool calls", f"{len(events) - models:,}"), ("Tokens", f"{tokens:,.0f}"),
                 ("Cost", _money(spent) if prices else "no prices given")]
    else:
        facts = [("Model calls with the fuse", f"{used['steps']:,} of {models:,}"),
                 ("Tool calls with the fuse", f"{used['tool_calls']:,} of {len(events) - models:,}"),
                 ("Tokens with the fuse", f"{used['usage']['total_tokens']:,} of {tokens:,.0f}"),
                 ("Cost with the fuse", f"{_money(used['cost'])} of {_money(spent)}" if prices else "no prices given"),
                 ("Potential saving", counted(f"{saved['total_tokens']:,}", "token"))]
        if saved["seconds"]:
            facts.append(("Time after the stop", f"{saved['seconds']:,.1f} s"))
    rows, total, hidden, shown = [], 0.0, 0, 0
    timed = any(event.time is not None or event.start is not None for event in events)
    times = {(index, ended): seconds for seconds, index, ended in moments(events)}
    for index in order:
        event = events[index]
        total += _spent(event, None)
        shown += index in avoided
        if index in avoided and shown > 5:
            hidden += 1
            continue
        detail = counted(f"{event.usage.total_tokens:,}", "token") if event.usage is not None else str(event.error or event.result or "")[:160]
        state = (cell("would not begin", "soft") if index in avoided else cell("trips the fuse", "bad") if index == result.stopped_at
                 else cell("under way at the stop, counts as spent", "warn") if index in under_way
                 else cell("failed", "warn") if event.error else cell("runs", "good"))
        rows.append([cell(index + 1), cell("model call" if event.type == "llm" else "tool call"),
                     cell(event.model or "model" if event.type == "llm" else event.name, "code"), cell(detail),
                     *([cell(f"{times[index, False]:,.1f} – {times[index, True]:,.1f} s")] if timed else []),
                     cell(f"{total:,.0f}"), state])
    note = f"<p>{cell(f'{hidden:,} more recorded events would not begin.', 'soft')}</p>" if hidden else ""
    table = grid(["#", "Event", "Name", "Result", *(["Time"] if timed else []), "Tokens so far", "With the fuse"], rows)
    meaning = [section("What the saving says", f"<p>{cell(MEANING)}</p>")] if result.stopped_at is not None else []
    return page(draw(result, events, prices), facts, [*meaning, section("Event by event", table + note)], "brillq-fuse")


def _runs(reports: Sequence[Mapping[str, Any]], guarded: bool) -> list[tuple[str, Mapping[str, Any]]]:
    """The reports of whole runs of one kind with their names."""
    return [(report["name"] if report["name"] != "run" else f"run {number}", report) for number, report in enumerate(reports, 1)
            if report["parent"] is None and report["raise_on_trip"] is guarded]


def _amounts(sums: Mapping[str, Any]) -> tuple[str, str, Callable[[float], str]]:
    """What to show: the cost, or the tokens if nothing has a price. The key, the word for it and how to write it."""
    priced = sums["watched"]["spent"]["cost"] + sums["guarded"]["spent"]["cost"] > 0
    return ("cost", "", _money) if priced else ("total_tokens", " tokens", _count)


def _whole(report: Mapping[str, Any], key: str) -> float:
    return float(report["cost"] if key == "cost" else report["usage"]["total_tokens"])


def draw_savings(sums: Mapping[str, Any], reports: Sequence[Mapping[str, Any]]) -> Stage:
    """Draw the runs that tripped in two panels: watched ones with what they really spent after the trip, and guarded
    ones with the calls that were refused."""
    key, word, unit = _amounts(sums)
    watched, guarded = sums["watched"], sums["guarded"]
    after = watched["spent_after_trip"][key]
    if watched["tripped"]:
        marked = f"{'used' if word else 'cost'} {unit(after)}{word}"
        verdict = f"{watched['tripped']} of {watched['runs']} watched runs tripped and {marked} after that."
    elif guarded["tripped"]:
        marked = f"stopped {guarded['tripped']} of {guarded['runs']}"
        verdict = f"The fuse {marked} guarded runs."
    else:
        marked = "no trip"
        verdict = f"There was {marked} in {counted(watched['runs'] + guarded['runs'], 'run')}."
    stage = Stage(1200, 640, f"brillQ Fuse: {verdict}", "Reports of many runs in two kinds that are not added together: watched runs "
                  "with what they spent after the trip, and guarded runs with the calls that the fuse refused.")
    top = stage.heading("Fuse", verdict, marked, "Measured in the runs, not estimated."
                        + (" Costs in the currency of the price list." if key == "cost" else "")
                        + (" Calls without price or usage are left out." if sums["unpriced_models"] or sums["unmetered_calls"] else ""))
    shown = [sorted((pair for pair in _runs(reports, kind) if pair[1]["tripped"] or pair[1]["tripped_children"]),
                    key=lambda pair: (-pair[1]["after_trip"][key], -_whole(pair[1], key)))[:6] for kind in (False, True)]
    most = max((_whole(report, key) for runs in shown for _, report in runs), default=0) or 1.0
    floor = top + 124 + 42 * max(1, *map(len, shown))
    stage.height = round(floor + 104)
    stage.line((600, top + 24), (600, floor + 74), "faint", 2, 0.3, dashed="6 8")
    for left, name, what, group, runs in ((60.0, "Watched", "the fuse takes notes, the run goes on", watched, shown[0]),
                                          (640.0, "Guarded", "the fuse stops the run", guarded, shown[1])):
        stage.text(left, top + 48, f"{name}: {group['tripped']} of {group['runs']} runs tripped" if group["runs"] else f"{name}: no runs", 21, at=0.4)
        stage.text(left, top + 74, what, 15, colour="soft", at=0.4)
        for number, (label, report) in enumerate(runs):
            at, y, spent, late = 0.6 + 0.15 * number, top + 104 + 42 * number, _whole(report, key), report["after_trip"][key]
            until, end = left + 130 + 270 * (spent - late) / most, left + 130 + 270 * spent / most
            stage.text(left, y + 16, label, 15, colour="soft", limit=118, at=at)
            stage.box(left + 130, y, max(2.0, until - left - 130), 20, "ink", "gold", 1.6, at)
            if group is watched:
                stage.box(until, y, max(2.0, end - until), 20, "red", "redwash", 1.6, at + 0.5)
                stage.text(end + 12, y + 16, f"{unit(late)} after", 15, "mono", "red", at=at + 0.6)
            else:
                stage.cross(until + 16, y + 10, 15, "red", at + 0.4)
                stage.text(until + 32, y + 16, f"{report['refused_calls']:,} refused", 15, "mono", at=at + 0.5)
        if group["tripped"] > len(runs):
            stage.text(left + 130, floor + 2, f"and {group['tripped'] - len(runs)} more", 15, colour="soft", at=1.6)
        if not group["runs"]:
            continue
        if not group["tripped"]:
            stage.tick(left + 6, top + 120, 26, "gold", 0.8)
            stage.note(left + 42, top + 124, "nothing to report", 27, at=1.0)
        elif group is watched:
            stage.note(left, floor + 56, [f"{unit(after)}{word} after the trip, really spent"], 30, "red", 2.0, -2)
        else:
            stage.note(left, floor + 42, [f"{_calls(group['refused_calls'])} refused:", "what the rest would have cost, nobody knows"], 30, at=2.2, turn=-2)
    return stage


def report_savings(sums: Mapping[str, Any], reports: Sequence[Mapping[str, Any]]) -> str:
    """The HTML report: the picture, the figures of both kinds and every run."""
    key, word, unit = _amounts(sums)
    watched, guarded = sums["watched"], sums["guarded"]
    facts = [("Watched runs that tripped", f"{watched['tripped']:,} of {watched['runs']:,}"),
             ("Spent after the trip", f"{unit(watched['spent_after_trip'][key])} of {unit(watched['spent'][key])}{word}"),
             ("Guarded runs that tripped", f"{guarded['tripped']:,} of {guarded['runs']:,}"),
             ("Spent in those", f"{unit(guarded['spent_in_tripped_runs'][key])} of {unit(guarded['spent'][key])}{word}"),
             ("Calls refused", f"{guarded['refused_calls']:,}")]
    if sums["unpriced_models"]:
        facts.append(("No price for", ", ".join(sums["unpriced_models"])))
    if sums["unmetered_calls"]:
        facts.append(("Model calls without usage", f"{sums['unmetered_calls']:,}"))
    rows = []
    for kind, runs in (("watched", _runs(reports, False)), ("guarded", _runs(reports, True))):
        for name, report in runs:
            why = report["trip"]["message"] if report["trip"] else ", ".join(report["tripped_children"])
            rows.append([cell(name), cell(kind), cell(why, "bad") if why else cell("no trip", "good"), cell(f"{report['steps']:,}"),
                         cell(f"{report['tool_calls']:,}"), cell(f"{unit(_whole(report, key))}{word}"),
                         cell(f"{unit(report['after_trip'][key])}{word}" if kind == "watched" else "–"),
                         cell(f"{report['refused_calls']:,}" if kind == "guarded" else "–")])
    table = grid(["Run", "Kind", "Trip", "Model calls", "Tool calls", "Spent", "After the trip", "Refused calls"], rows)
    return page(draw_savings(sums, reports), facts, [section("What the figures say", f"<p>{cell(TWO_KINDS)}</p>"), section("Run by run", table)],
                "brillq-fuse")
