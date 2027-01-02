"""What the reports of many runs say about a fuse in production.

A fuse that only watches lets the run go on, so its report holds what was really spent after the trip. A fuse that
stops the run refuses calls, but nobody knows what they would have cost. The two kinds are never added together."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from ._console import clip, one_line

# What is read from a report: the fields, what they have to be, and how that is seen.
KINDS: list[tuple[tuple[str, ...], str, Callable[[Any], bool]]] = [
    (("name",), "a text", lambda value: isinstance(value, str)),
    (("parent",), "a text or null", lambda value: value is None or isinstance(value, str)),
    (("raise_on_trip", "tripped"), "true or false", lambda value: isinstance(value, bool)),
    (("steps", "tool_calls", "refused_calls", "unmetered_calls", "usage.total_tokens", "after_trip.model_calls", "after_trip.tool_calls",
      "after_trip.total_tokens"), "a whole number from 0 on", lambda value: isinstance(value, int) and not isinstance(value, bool) and value >= 0),
    (("cost", "after_trip.cost"), "a number from 0 on",
     lambda value: isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0),
    (("tripped_children", "unpriced_models"), "a list of texts", lambda value: isinstance(value, list) and all(isinstance(each, str) for each in value)),
    (("trip",), "null or a table of fields", lambda value: value is None or isinstance(value, Mapping)),
    (("trip.reason", "trip.message"), "a text", lambda value: isinstance(value, str)),
]


def sum_reports(reports: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Adds up the reports of many runs, each given by :meth:`Fuse.report` at the end of its run.

    ``"watched"`` holds the runs with ``raise_on_trip=False``, ``"guarded"`` the others. Both say how many runs there
    are, how many tripped and why, what was spent in all of them, in those that tripped, and after the trip, and how
    many calls were refused. Costs are in the currency of your price table. Reports of child fuses are left out,
    because the report of their team holds what they spent.
    """
    watched, guarded = _group(), _group()
    unpriced, unmetered, children = set[str](), 0, 0
    for number, report in enumerate(reports, 1):
        wrong = _wrong(report)
        if wrong:
            raise ValueError(f"report {number:,} is not one that fuse.report() gives: {wrong}")
        if report["parent"] is not None:
            children += 1
            continue
        spent = {"model_calls": report["steps"], "tool_calls": report["tool_calls"],
                 "total_tokens": report["usage"]["total_tokens"], "cost": report["cost"]}
        group = guarded if report["raise_on_trip"] else watched
        group["runs"] += 1
        _add(group["spent"], spent)
        if report["tripped"] or report["tripped_children"]:
            group["tripped"] += 1
            group["reasons"][report["trip"]["reason"] if report["trip"] else "in a sub-agent"] += 1
            _add(group["spent_in_tripped_runs"], spent)
            _add(group["spent_after_trip"], report["after_trip"])
            group["refused_calls"] += report["refused_calls"]
        unpriced.update(report["unpriced_models"])
        unmetered += report["unmetered_calls"]
    return {"watched": watched, "guarded": guarded, "reports_of_children": children, "unpriced_models": sorted(unpriced),
            "unmetered_calls": unmetered}


def _wrong(report: Any) -> str | None:
    """The first field of a report that is missing or cannot be what :meth:`Fuse.report` gives, in words; None if all
    that is read from a report is there. Figures that no run can have, such as a cost below 0, would make the sums wrong."""
    if not isinstance(report, Mapping):
        return "it is no table of fields"
    for names, what, fits in KINDS:
        for name in names:
            value: Any = report
            for key in name.split("."):
                value = value[key] if isinstance(value, Mapping) and key in value else KINDS
            if value is KINDS and not (name.startswith("trip.") and report["trip"] is None):
                return f'it has no "{name}"'
            if value is not KINDS and not fits(value):
                return f'"{name}" must be {what}, not {clip(one_line(json.dumps(value, ensure_ascii=False, default=str)), 60)}'
    return None


def _group() -> dict[str, Any]:
    nothing = {"model_calls": 0, "tool_calls": 0, "total_tokens": 0, "cost": 0.0}
    return {"runs": 0, "tripped": 0, "reasons": Counter(), "spent": {**nothing}, "spent_in_tripped_runs": {**nothing},
            "spent_after_trip": {**nothing}, "refused_calls": 0}


def _add(total: dict[str, float], amounts: Mapping[str, float]) -> None:
    for key in total:
        total[key] = round(total[key] + amounts[key], 6)


def load_reports(text: str) -> list[dict[str, Any]]:
    """Reads JSON Lines with one report per line."""
    reports = []
    for number, line in enumerate(text.removeprefix("\ufeff").split("\n"), 1):
        if line.strip():
            try:
                reports.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"line {number} is not valid JSON ({error.msg} at column {error.colno}); "
                                 "give one report per line") from None
    return reports
