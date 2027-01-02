"""validation/README.md names the figures of validation/results.json, and no others. ``run.py --check`` measures those again."""

import json
import re
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parent.parent / "validation"
WAYS = ("fuse", "DetectLoops", "three in a row", "step limit")
SOURCES = ("tau-bench", "tau2-bench", "AgentDojo")
TOGETHER = "the three sources with an outcome, together"
WORDS = ("no", "one", "two", "three", "four", "five", "six")


def share(value):
    low, high = value["interval"]
    return f"{value['percent']:.1f}% [{low:.1f}, {high:.1f}]"


def part(value):
    return f"{value['hits']} of {value['n']}"


def row(title, *cells):
    return " | ".join([f"\n| {title}", *cells]) + " |\n"


def tokens(figures, source, way):
    return figures[source][f"work of all failed runs after the stop, {way}"]["total_tokens"]


def tables(found):
    for title, better in (("Successful runs stopped", "fewer"), ("Failed runs stopped", "more")):
        for source in (TOGETHER, *SOURCES):
            stopped = found[source][title.lower()]
            yield row(f"**{title}** ({better} is better)" if source == TOGETHER else f"– {source}",
                      *(share(stopped[way]) for way in WAYS), f"{stopped['fuse']['n']:,}")
    for source in SOURCES:
        yield row(f"– {source}, {'estimated' if found[source]['tokens are estimated'] else 'recorded'}",
                  *(share(tokens(found, source, way)) for way in WAYS), f"{found[source]['failed runs stopped']['fuse']['n']:,}")
    for source in ("TRAIL", "MAST"):
        yield row(f"{source}: stopped runs that are marked", *(part(found[source][way]["precision"]) for way in WAYS))
        yield row(f"{source}: marked runs that are stopped", *(part(found[source][way]["recall"]) for way in WAYS))
    ways = ("fuse", "DetectLoops", "50 model calls", "fuse, for each message", "DetectLoops, for each message")
    for title in ("Successful runs stopped", "Failed runs stopped"):
        yield row(title, *(share(found[TOGETHER][title.lower()][way]) for way in ways))
    yield row("Tokens of failed runs after the stop, tau2-bench", *(share(tokens(found, "tau2-bench", way)) for way in ways))


def sentences(seen, found):
    kinds = ("successful", "failed")
    for source in SOURCES:
        yield f": {sum(half[source][f'{kind} runs stopped']['fuse']['n'] for half in (seen, found) for kind in kinds):,} runs of "
    for source in ("TRAIL", "MAST"):
        labels = [half[source]["runs with a loop, by the label"] for half in (seen, found)]
        yield f": {sum(label['n'] for label in labels)} runs, {sum(label['hits'] for label in labels)} of them marked "
    yield f"There are {found['TRAIL']['fuse']['recall']['n']} such runs in TRAIL and {found['MAST']['fuse']['recall']['n']} in MAST"
    by_numbers = sum(half["all five sources, together"]["runs stopped by the rule for calls that differ only in numbers"]["hits"] for half in (seen, found))
    yield f"The rule for calls that differ only in numbers tripped in {WORDS[by_numbers]} run."

    both, groups = found[TOGETHER], {kind: found["tau2-bench"][f"{kind} runs stopped by the fuse, by group"] for kind in kinds}
    turns = both["runs stopped by a row of calls that brought nothing new, by the number of different calls in it"]
    yield (f"in {sum(turns.values()) - turns['1']} of the {sum(turns.values())} runs that were stopped because nothing new came, "
           f"the row held two to {WORDS[max(map(int, turns))]} different calls.")
    pairs, stopped = both["runs stopped by the fuse and by DetectLoops"], sum(both[f"{kind} runs stopped"]["fuse"]["hits"] for kind in kinds)
    yield f"`DetectLoops` stops {pairs['by both']} of the {stopped} runs that Fuse stops, and {pairs['by DetectLoops alone']} more."
    lower, higher = ([share(both[f"{kind} runs stopped, other limits"][f"max_no_progress={limit}"]) for kind in kinds] for limit in (2, 8))
    yield f"stops {lower[1]} of the failed and {lower[0]} of the successful runs."
    yield f"with `max_no_progress=8` {higher[0]} of the successful and {higher[1]} of the failed ones."

    mini, other = ({kind: groups[kind][f"{model}/telecom"] for kind in kinds} for model in ("gpt-4.1-mini-2025-04-14", "o4-mini-2025-04-16"))
    rest = [{key: both[f"{kind} runs stopped"]["fuse"][key] - mini[kind][key] - other[kind][key] for key in ("hits", "n")} for kind in kinds]
    yield f"{stopped - rest[0]['hits'] - rest[1]['hits']} of the {stopped} stops in the first table"
    yield f"{rest[0]['hits']} of {rest[0]['n']:,} successful ones and {rest[1]['hits']} of {rest[1]['n']:,} failed ones."
    yield f"{share(mini['successful'])} of its successful runs there are stopped and {share(mini['failed'])} of its failed ones."
    yield f"{share(other['successful'])} of its successful runs and {share(other['failed'])} of its failed ones."

    loop, search = seen["runs that README.md tells of"].values()
    yield (f"{loop['times its most repeated calls were made'][2]} times over. "
           f"Fuse stops it before {loop['model calls after the stop']} of its {loop['model calls']} model calls.")
    yield f"One searched for the same flight {WORDS[search['times its most repeated calls were made'][0]]} times"
    yield f"All {seen[TOGETHER]['successful runs stopped']['fuse']['hits']} successful runs that were stopped in the half that was read"

    never, failed = both["failed runs that never make the same call twice"], both["failed runs stopped"]["fuse"]
    yield f"{never['hits']:,} of the {never['n']:,} never make the same call twice, and {failed['n'] - failed['hits']:,} are not stopped."
    recall, missed = found["TRAIL"]["fuse"]["recall"], found["TRAIL"]["missed runs with a loop, by the times their most repeated call was made"]
    yield f"{recall['n'] - recall['hits']} of the {recall['n']} marked runs of TRAIL are not stopped. In {missed['1']} of them"
    yield f"In the half that was read {tokens(seen, 'AgentDojo', 'fuse')['percent']}% of them come after the stop, here {tokens(found, 'AgentDojo', 'fuse')['percent']}%."


@pytest.mark.skipif(not FOLDER.is_dir(), reason="the source archive has no measurement")
def test_the_page_names_the_measured_figures():
    page = (FOLDER / "README.md").read_text(encoding="utf-8")
    figures = json.loads((FOLDER / "results.json").read_text(encoding="utf-8"))["figures"]
    parts = [*tables(figures["published"]), *sentences(figures["development"], figures["published"])]
    assert [each for each in parts if each not in page] == []
    figure = re.compile(r"\d[\d,]* of (?:the |its )?\d[\d,]*|\d+\.\d+%")
    assert set(figure.findall(page)) <= set(figure.findall(" ".join(parts)))
