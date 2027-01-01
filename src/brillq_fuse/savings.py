"""What the reports of many runs say about a fuse in production.

A fuse that only watches lets the run go on, so its report holds what was really spent after the trip. A fuse that
stops the run refuses calls, but nobody knows what they would have cost. The two kinds are never added together."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any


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
        try:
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
        except (KeyError, TypeError):
            raise ValueError(f"report {number} is not one that fuse.report() gives") from None
    return {"watched": watched, "guarded": guarded, "reports_of_children": children, "unpriced_models": sorted(unpriced),
            "unmetered_calls": unmetered}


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
