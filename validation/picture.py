"""Draws the measured figures for the README, docs/measured-light.svg and docs/measured-dark.svg, from results.json.

    python validation/picture.py

The library has to be installed (pip install -e .). A test compares the pictures in docs with what this file draws.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import NamedTuple

from brillq_fuse._stage import Stage, text_width, wrap

ROOT = Path(__file__).resolve().parent.parent
RESULTS = json.loads((ROOT / "validation" / "results.json").read_text(encoding="utf-8"))


class Bar(NamedTuple):
    """A share in percent with its 95% confidence interval. The bars of others, for comparison, are grey."""

    label: str
    percent: float
    low: float
    high: float
    own: bool = True


class Group(NamedTuple):
    title: str
    about: str
    bars: list[Bar]


def share(hits: int, cases: int) -> tuple[float, float, float]:
    """So many hits among so many cases, in percent, with the interval by Wilson's formula."""
    z, part = 1.959964, hits / cases
    middle, spread = part + z * z / (2 * cases), z * math.sqrt(part * (1 - part) / cases + z * z / (4 * cases * cases))
    low, high = (100 * (middle + side * spread) / (1 + z * z / cases) for side in (-1, 1))
    return 100 * part, max(0.0, low), min(100.0, high)


NAME = "Fuse"
FIGURES = RESULTS["figures"]["all"]
OUTCOMES = FIGURES["the three sources with an outcome, together"]


def saved(rule: str) -> tuple[float, float, float]:
    found = FIGURES["tau2-bench"][f"work of all failed runs after the stop, {rule}"]["total_tokens"]
    return found["percent"], *found["interval"]


def stopped(kind: str, rule: str) -> tuple[float, float, float]:
    found = OUTCOMES[f"{kind} runs stopped"][rule]
    return share(found["hits"], found["n"])


def cases(source: str, kind: str) -> int:
    return int(FIGURES[source][f"{kind} runs stopped"]["fuse"]["n"])


GROUPS = [
    Group("Tokens of failed runs after the stop", f"{cases('tau2-bench', 'failed'):,} runs of customer service agents", [
        Bar("brillQ Fuse, default limits", *saved("fuse")),
        Bar("three equal calls in a row", *saved("three in a row"), own=False),
    ]),
    Group("Failed runs stopped", f"{OUTCOMES['failed runs stopped']['fuse']['n']:,} runs from three collections", [
        Bar("brillQ Fuse, default limits", *stopped("failed", "fuse")),
        Bar("three equal calls in a row", *stopped("failed", "three in a row"), own=False),
    ]),
    Group("Successful runs stopped by mistake", f"{OUTCOMES['successful runs stopped']['fuse']['n']:,} runs from the same collections", [
        Bar("brillQ Fuse, default limits", *stopped("successful", "fuse")),
        Bar("three equal calls in a row", *stopped("successful", "three in a row"), own=False),
    ]),
]
MARKED = f"{GROUPS[0].bars[0].percent:.0f} of 100 tokens"
VERDICT = f"{MARKED} of failed runs come after its stop."
STOPPED = FIGURES["tau2-bench"]["failed runs stopped"]["fuse"]["percent"]
WHOSE = f"In the runs of tau2-bench the fuse stops {STOPPED:.0f} of 100 failed ones, and those are the expensive ones."
WEAK = "Missed:"
MISSED = "runs that fail without going in circles, and repeats that are not exact."
SOURCE = "Data and outcomes: tau-bench, tau2-bench, AgentDojo. Measured by brillQ."


def draw() -> Stage:
    """The verdict in large type, then a bar for every figure with its confidence interval."""
    stage = Stage(1200, 0, f"{NAME}: {VERDICT}", describe())
    y = stage.heading(NAME, VERDICT, MARKED, WHOSE) + 46
    left, full, at = 470.0, 530.0, 0.5
    for group in GROUPS:
        stage.text(60, y, group.title, 24, at=at)
        stage.text(60 + text_width(group.title, 24) + 14, y, group.about, 17, colour="soft", at=at)
        y += 40
        for bar in group.bars:
            colour = "ink" if bar.own else "soft"
            stage.text(left - 18, y + 7, bar.label, 19, colour=colour, anchor="end", at=at)
            stage.line((left, y), (left + full, y), "faint", 1.4, at)
            width, paint = full * bar.percent / 100, "mark" if bar.own else "faint"
            if width > 30:
                stage.highlight(left + 4, y - 12, width - 8, 24, paint, at + 0.2)
            elif width:
                stage.area([(left, y - 12), (left + width, y - 12), (left + width, y + 12), (left, y + 12)], paint, at + 0.2)
            stage.path(f"M{left + full * bar.low / 100:.1f} {y:.1f}H{left + full * bar.high / 100:.1f}", colour, 2.2, at + 0.6, 0.3)
            for edge in (bar.low, bar.high):
                stage.path(f"M{left + full * edge / 100:.1f} {y - 6:.1f}v12", colour, 2.2, at + 0.8, 0.1)
            stage.text(left + full + 24, y + 8, f"{bar.percent:.1f}%", 24 if bar.own else 21, colour=colour, at=at + 0.7)
            y, at = y + 42, at + 0.22
        y += 32
    stage.line((60, y - 24), (1140, y - 24), "faint", 1.4, at)
    margin = 60 + text_width(WEAK, 29, "hand") + 12
    stage.text(60, y + 14, WEAK, 29, "hand", "red", at=at + 0.2)
    for line in wrap(MISSED, 1140 - margin, 29, "hand"):
        stage.text(margin, y + 14, line, 29, "hand", at=at + 0.3)
        y += 32
    stage.text(60, y + 18, f"{SOURCE} The thin lines are 95% confidence intervals.", 16, colour="soft", at=at + 0.4)
    stage.height = round(y + 50)
    return stage


def describe() -> str:
    """The figures in words, for people who do not see the picture."""
    return " ".join(f"{group.title} ({group.about}): " + ", ".join(f"{bar.label} {bar.percent:.1f}%" for bar in group.bars) + "."
                    for group in GROUPS) + f" {WEAK} {MISSED}"


if __name__ == "__main__":
    for theme in ("light", "dark"):
        (ROOT / "docs" / f"measured-{theme}.svg").write_text(draw().svg(theme), encoding="utf-8", newline="\n")
    print(describe())
