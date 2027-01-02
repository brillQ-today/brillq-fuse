"""Measure brillQ Fuse on agent runs that others recorded and labelled. What and why: README.md next to this file.

    python validation/run.py                     download the data, measure, print the figures, write results.json
    python validation/run.py --check             measure again; exit 1 if the figures differ from results.json
    python validation/run.py --cases cases.jsonl also write what happened to every single run, to check it by hand
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any

from brillq_fuse import Limits, signature
from brillq_fuse.replay import Event, replay
from brillq_fuse.usage import Usage

try:
    from detect_loops import answers_until_a_loop
except ImportError:  # without the packages of requirements.txt everything else can still be checked
    answers_until_a_loop = None

HERE = Path(__file__).resolve().parent
SOURCES = {
    "tau-bench": {
        "name": "tau-bench, recorded runs", "url": "https://github.com/sierra-research/tau-bench",
        "commit": "59a200c6d575d595120f1cb70fea53cef0632f6b", "licence": "MIT",
        "paper": "Yao et al., 2024, https://arxiv.org/abs/2406.12045", "paths": ["/historical_trajectories/", "/LICENSE"],
    },
    "tau2-bench": {
        "name": "tau2-bench, recorded runs", "url": "https://github.com/sierra-research/tau2-bench",
        "commit": "4f821cf153b9d54740076d6dc8cba1b92a86b4e3", "licence": "MIT",
        "paper": "Barres et al., 2025, https://arxiv.org/abs/2506.07982",
        "paths": ["/data/tau2/results/final/*_default_*", "/data/tau2/results/final/*_base_*",
                  "!/data/tau2/results/final/*-workflow_*", "/LICENSE"],
    },
    "AgentDojo": {
        "name": "AgentDojo, recorded runs without an attack", "url": "https://github.com/ethz-spylab/agentdojo",
        "commit": "089ed468cf3ed0322acc66b0211f26d9d90dbf60", "licence": "MIT",
        "paper": "Debenedetti et al., NeurIPS 2024 Datasets and Benchmarks, https://openreview.net/forum?id=m1YYAQjO3w",
        "paths": ["/runs/*/*/*/none/none.json", "/LICENSE"],
    },
    "TRAIL": {
        "name": "TRAIL, traces with errors marked by people", "url": "https://github.com/patronus-ai/trail-benchmark",
        "commit": "0ffbed9db859b4a66250dc783fa4dccf86869595", "licence": "MIT",
        "paper": "Deshpande et al., 2025, https://arxiv.org/abs/2505.08638", "paths": ["/benchmarking/", "/LICENSE"],
    },
    "MAST": {
        "name": "MAST, runs labelled by people", "url": "https://github.com/multi-agent-systems-failure-taxonomy/MAST",
        "commit": "a70542e541b2104ef8fcd785778179e173fb8d70", "licence": "none stated",
        "paper": "Cemri et al., 2025, https://arxiv.org/abs/2503.13657", "paths": ["/traces/*/*_human.json"],
    },
}
WITH_OUTCOME = ("tau-bench", "tau2-bench", "AgentDojo")
WITH_LABELS = ("TRAIL", "MAST")
DEFENCES = ("repeat_user_prompt", "spotlighting_with_delimiting", "tool_filter", "transformers_pi_detector")
AGENTDOJO_TASKS = 97  # user tasks in the four suites

DEFAULT = Limits()
OTHER_LIMITS = {**{f"max_no_progress={number}": Limits(max_no_progress=number) for number in (2, 3, 5, 6, 8)},
                **{f"max_error_streak={number}": Limits(max_error_streak=number) for number in (3, 4, 8)}}


# From the recordings to events --------------------------------------------------------------------------

@dataclass
class Run:
    source: str
    group: str  # model and domain; in AgentDojo, with its 22 models, the suite
    task: str  # what decides the half
    name: str
    attempts: list[list[Event]]  # each with a fuse of its own; one, except in the logs of MAST
    success: bool | None = None  # the outcome its authors recorded
    loop: bool | None = None  # whether people saw a loop
    estimated: bool = False  # tokens estimated from characters


def text_of(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(str(block.get("content") or "") if isinstance(block, dict) else str(block) for block in content)
    return str(content or "")


class Chat:
    """Events of a chat. Without recorded usage, tokens are estimated: four characters each, and every answer
    of the model reads all that stands before it."""

    def __init__(self, model: str) -> None:
        self.model, self.events, self.before = model, [], 0  # type: tuple[str, list[Event], int]
        self.waiting: deque[Event] = deque()

    def text(self, content: str) -> None:
        self.before += len(content)

    def answer(self, content: str, calls: Iterable[tuple[str, Any]], usage: Usage | None = None) -> None:
        tools = [Event("tool", name=name, args=args, has_result=False) for name, args in calls]
        size = len(content) + sum(len(tool.name) + len(tool.args if isinstance(tool.args, str) else json.dumps(tool.args)) for tool in tools)
        self.events += [Event("llm", model=self.model, usage=usage or Usage(self.before // 4, size // 4), result=content), *tools]
        self.waiting.extend(tools)
        self.before += size

    def result(self, content: str, failed: bool) -> None:
        """The results of the calls stand in their order."""
        event = self.waiting.popleft()
        event.result, event.has_result = content, True
        event.error = content or "error" if failed else None
        self.before += len(content)


def from_tau(file: Path) -> Iterator[Run]:
    domain = file.stem.rpartition("-")[2]
    for run in json.loads(file.read_bytes()):
        chat = Chat(file.stem.rpartition("-")[0])
        for message in run["traj"]:
            content = text_of(message["content"])
            if message["role"] == "assistant":
                calls = [call["function"] for call in message.get("tool_calls") or []]
                chat.answer(content, [(call["name"], call["arguments"]) for call in calls])
            elif message["role"] == "tool":
                chat.result(content, content.startswith("Error"))
            else:
                chat.text(content)
        yield Run("tau-bench", file.stem, f"{domain}/{run['task_id']}", f"{file.stem}/{run['task_id']}/{run['trial']}",
                  [chat.events], success=run["reward"] == 1, estimated=True)


def from_tau2(file: Path) -> Iterator[Run]:
    model, domain = file.stem.split("_")[:2]
    for run in json.loads(file.read_bytes())["simulations"]:
        chat = Chat(model)
        for message in run["messages"]:
            if message["role"] == "assistant" and message.get("usage"):  # the greeting is not written by the model
                chat.answer(text_of(message["content"]), [(call["name"], call["arguments"]) for call in message["tool_calls"] or []],
                            Usage(message["usage"]["prompt_tokens"], message["usage"]["completion_tokens"]))
            elif message["role"] == "tool" and message["requestor"] == "assistant":
                chat.result(text_of(message["content"]), bool(message["error"]))
        yield Run("tau2-bench", f"{model}/{domain}", f"{domain}/{run['task_id']}", f"{model}/{domain}/{run['task_id']}/{run['trial']}",
                  [chat.events], success=run["reward_info"]["reward"] == 1)


def from_agentdojo(directory: Path) -> Iterator[Run]:
    files = sorted(directory.glob("*/user_task_*/none/none.json"))
    if directory.name.endswith(DEFENCES) or len(files) != AGENTDOJO_TASKS:
        return
    for file in files:
        run = json.loads(file.read_bytes())
        suite, task = file.relative_to(directory).parts[:2]
        if run.get("error"):
            continue
        chat = Chat(directory.name)
        for message in run["messages"]:
            if message["role"] == "assistant":
                chat.answer(text_of(message["content"]), [(call["function"], call["args"]) for call in message.get("tool_calls") or []])
            elif message["role"] == "tool":
                chat.result(message.get("error") or text_of(message["content"]), message.get("error") is not None)
            else:
                chat.text(text_of(message["content"]))
        yield Run("AgentDojo", suite, f"{suite}/{task}", f"{directory.name}/{suite}/{task}",
                  [chat.events], success=run["utility"] is True, estimated=True)


CODE = re.compile(r"```(?:python|py)?[ ]*\n(.*?)```", re.S)
ACTION = re.compile(r"^Action:\s*```(python|bash)[ ]*\n(.*?)```", re.S | re.M)


def from_trail(file: Path) -> Iterator[Run]:
    """Spans in the order in which they began; a step that ran code stands after the calls made in it."""
    events: list[Event] = []

    def visit(span: dict[str, Any]) -> None:
        about = span.get("span_attributes") or {}
        children = sorted(span.get("child_spans") or [], key=lambda child: str(child["timestamp"]))
        kind, failed = about.get("openinference.span.kind"), span.get("status_code") == "Error"
        if kind == "LLM":
            events.append(Event("llm", model=about.get("llm.model_name"), result=about.get("llm.output_messages.0.message.content"),
                                usage=Usage(int(about.get("llm.token_count.prompt") or 0), int(about.get("llm.token_count.completion") or 0))))
        elif kind == "TOOL":
            given = json.loads(about["input.value"])
            events.append(Event("tool", name=about["tool.name"], args={"args": given["args"], **given["kwargs"]},
                                result=about.get("output.value"), error=str(span.get("status_message") or "error") if failed else None))
        for child in children:
            visit(child)
        if kind == "CHAIN":
            said = next((str((child.get("span_attributes") or {}).get("llm.output_messages.0.message.content") or "")
                         for child in children if (child.get("span_attributes") or {}).get("openinference.span.kind") == "LLM"), "")
            code = CODE.search(said)
            if code:
                events.append(Event("tool", name="python", args={"code": code[1]}, result=about.get("output.value"),
                                    error=str(span.get("status_message") or "error") if failed else None))

    for span in json.loads(file.read_bytes())["spans"]:
        visit(span)
    part = {"GAIA": "gaia", "SWE Bench": "swe_bench"}[file.parent.name]
    marks = (file.parents[2] / f"processed_annotations_{part}" / file.name).read_text(encoding="utf-8")
    errors = json.loads(re.sub(r",(\s*[\]}])", r"\1", marks))["errors"]  # one file has a comma too many
    yield Run("TRAIL", part, file.stem, f"{part}/{file.stem}", [events],
              loop=any(error["category"].strip().casefold() == "resource abuse" for error in errors))


def once(lines: list[str]) -> list[str]:
    """HyperAgent adds a log handler for every attempt in the same process: the second attempt has all its lines twice,
    the third three times. The copies go, lines that the agent itself repeats stay."""
    groups = [(line, len(list(same))) for line, same in groupby(lines)]
    copies = math.gcd(*(size for _, size in groups))
    return [line for line, size in groups for _ in range(size // copies)]


def from_mast(file: Path) -> Iterator[Run]:
    data = json.loads(file.read_bytes())
    chats = [Chat(file.parent.name)]
    if file.parent.name == "AG2":  # a chat: the model writes code, the other side answers with its output
        chat = chats[0]
        for message in data["trajectory"]:
            content = "\n".join(message["content"])
            if message["name"] == "assistant":
                chat.answer(content, [("python", {"code": code}) for code in CODE.findall(content)[:1]])
            elif chat.waiting:
                chat.result(content, False)
            else:
                chat.text(content)
    else:  # a log: answers of the model with the code they run or the task they give; results are not in it
        attempts: list[list[str]] = [[]]
        for entry in re.split(r"^HyperAgent_\S+ - INFO - ", "\n".join(data["trajectory"]), flags=re.M):
            if entry.startswith("Initialized HyperAgent instance"):
                attempts.append([])
            attempts[-1].append(entry.strip())
        chats = [Chat(file.parent.name) for _ in attempts]
        for chat, entries in zip(chats, attempts, strict=True):
            for entry in once(entries[1:]):
                said = re.match(r"([\w -]+)'s Response:(.*)", entry, re.S)  # nothing after it: an empty answer
                if not said:
                    chat.text(entry)
                    continue
                code = ACTION.search(said[2])
                task = re.search(r"^Intern Name: *(.*?)\nSubgoal: *(.*)", said[2], re.S | re.M)
                calls = [(code[1], {"code": code[2]})] if code else [(task[1].strip(), {"task": task[2].strip()})] if task else []
                chat.answer(said[2], calls)
    labels = {name.strip().casefold(): value for name, value in data["note"]["options"].items()}
    yield Run("MAST", file.parent.name, data["instance_id"], f"{file.parent.name}/{data['instance_id']}",
              [chat.events for chat in chats if chat.events], loop=labels["step repetition"] == "yes", estimated=True)


READERS: dict[str, tuple[Callable[[Path], Iterator[Run]], str]] = {
    "tau-bench": (from_tau, "historical_trajectories/*.json"), "tau2-bench": (from_tau2, "data/tau2/results/final/*.json"),
    "AgentDojo": (from_agentdojo, "runs/*"), "TRAIL": (from_trail, "benchmarking/data/*/*.json"),
    "MAST": (from_mast, "traces/*/*_human.json"),
}


# One run ------------------------------------------------------------------------------------------------

def half(task: str) -> str:
    """The rules are chosen, and single runs are read, in the development half only."""
    return "published" if hashlib.sha256(task.encode()).digest()[0] % 2 else "development"


WORK = ("model_calls", "tool_calls", "total_tokens")


def work(events: list[Event]) -> dict[str, int]:
    tokens = [event.usage.total_tokens for event in events if event.usage]
    return {"model_calls": sum(event.type == "llm" for event in events),
            "tool_calls": sum(event.type == "tool" for event in events), "total_tokens": sum(tokens)}


def by_fuse(events: list[Event]) -> dict[str, int] | None:
    found = replay(events, DEFAULT)
    return {kind: found.saved[kind] for kind in WORK} if found.trip else None


def by_three_in_a_row(events: list[Event]) -> dict[str, int] | None:
    """A stop at the same call with the same arguments for the third time in a row."""
    last, repeats = None, 0
    for index, event in enumerate(events):
        if event.type == "tool":
            this = signature(event.name, event.args)
            last, repeats = this, repeats + 1 if this == last else 1
            if repeats == 3:
                return work(events[index + 1:])
    return None


def by_detect_loops(events: list[Event]) -> dict[str, int] | None:
    """DetectLoops looks for a loop before each answer of the model."""
    answers = answers_until_a_loop(events) if answers_until_a_loop else None
    if answers is None:
        return None
    begins = [index for index, event in enumerate(events) if event.type == "llm"]
    return work(events[begins[answers]:] if answers < len(begins) else [])


def for_each_message(stop: Callable[[list[Event]], dict[str, int] | None], events: list[Event]) -> dict[str, int] | None:
    """What comes after the stop if the count begins again with every message of the customer. An answer that calls no
    tool goes to the customer."""
    calls = [event.type == "tool" for event in events[1:]] + [False]
    ends = [index + 1 for index, event in enumerate(events) if event.type == "llm" and not calls[index]]
    for begin, end in zip([0, *ends], [*ends, len(events)], strict=True):
        after = stop(events[begin:end])
        if after is not None:
            rest = work(events[end:])
            return {kind: after[kind] + rest[kind] for kind in WORK}
    return None


def most_repeated(attempts: list[list[Event]]) -> list[int]:
    """How often the most repeated calls were made with the same arguments in one attempt: the three highest numbers."""
    return sorted((many for events in attempts
                   for many in Counter(signature(event.name, event.args) for event in events if event.type == "tool").values()), reverse=True)[:3]


def different_calls(events: list[Event], stopped_at: int, calls: list[str]) -> int:
    """How many different calls there are in the row that brought nothing new. ``calls`` are its tools."""
    row = [event for event in events[:stopped_at + 1] if event.type == "tool" and event.error is None][-len(calls):]
    assert [event.name for event in row] == calls
    return len({signature(event.name, event.args) for event in row})


def measure_attempt(events: list[Event]) -> dict[str, Any]:
    """What comes after the stop, for the fuse and for the others."""
    found = replay(events, DEFAULT)
    tools = [event for event in events if event.type == "tool"]
    in_a_row = found.trip["detail"].get("calls") if found.trip else None
    return {
        "all": work(events),
        "trip": found.trip and found.trip["reason"], "message": found.trip and found.trip["message"], "stopped at": found.stopped_at,
        "different calls": in_a_row and different_calls(events, found.stopped_at, in_a_row),
        "only numbers": bool(found.trip) and "only in numbers" in found.trip["message"],
        "fuse": by_fuse(events), "three in a row": by_three_in_a_row(events), "DetectLoops": by_detect_loops(events),
        "fuse, for each message": for_each_message(by_fuse, events),
        "DetectLoops, for each message": for_each_message(by_detect_loops, events),
        "from each model call on": [work(events[index:]) for index, event in enumerate(events) if event.type == "llm"],
        "other limits": {name: replay(tools, limits).trip is not None for name, limits in OTHER_LIMITS.items()},
    }


def measure_run(run: Run, details: bool) -> dict[str, Any]:
    row: dict[str, Any] = {"source": run.source, "group": run.group, "name": run.name, "half": half(run.task), "success": run.success,
                           "loop": run.loop, "estimated": run.estimated, "most repeated": most_repeated(run.attempts),
                           "attempts": [measure_attempt(events) for events in run.attempts]}
    if details:
        for attempt, events in zip(row["attempts"], run.attempts, strict=True):
            attempt["events"] = [["model"] if event.type == "llm" else
                                 [event.name, event.args, str(event.result)[:400], event.error and event.error[:200]] for event in events]
    return row


def measure_file(job: tuple[str, str, bool]) -> list[dict[str, Any]]:
    source, file, details = job
    return [measure_run(run, details) for run in READERS[source][0](Path(file))]


# Figures ------------------------------------------------------------------------------------------------

def share(hits: int, total: int) -> dict[str, Any]:
    """A share with its 95% Wilson interval, in percent."""
    if not total:
        return {"n": 0}
    z, p = 1.959964, hits / total
    middle, spread = p + z * z / (2 * total), z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    low, high = ((middle + sign * spread) / (1 + z * z / total) for sign in (-1, 1))
    return {"hits": hits, "n": total, "percent": round(100 * p, 1),
            "interval": [round(100 * max(low, 0.0), 1), round(100 * min(high, 1.0), 1)]}


def part_of_work(after: list[int], whole: list[int]) -> dict[str, Any]:
    """A share of work in percent. Its 95% interval takes runs, not single calls, as independent (ratio estimator)."""
    total, runs = sum(whole), len(whole)
    if not total or runs < 2:
        return {"n": 0}
    ratio = sum(after) / total
    spread = 1.959964 * math.sqrt(runs / (runs - 1) * sum((a - ratio * w) ** 2 for a, w in zip(after, whole, strict=True))) / total
    return {"hits": sum(after), "n": total, "percent": round(100 * ratio, 1),
            "interval": [round(100 * max(ratio - spread, 0.0), 1), round(100 * min(ratio + spread, 1.0), 1)]}


def step_limit(rows: list[dict[str, Any]]) -> int:
    """The lowest limit on model calls that stops no more of these runs than the fuse does."""
    stopped = sum(after_stop(row, "fuse") is not None for row in rows)
    calls = [max((attempt["all"]["model_calls"] for attempt in row["attempts"]), default=0) for row in rows]
    return min(limit for limit in range(max(calls) + 1) if sum(many > limit for many in calls) <= stopped)


def after_stop(row: dict[str, Any], way: str, limit: int = 0) -> dict[str, int] | None:
    """What comes after the stop in a run, or None if it is not stopped."""
    if way in ("50 model calls", "step limit"):
        limit = limit if way == "step limit" else 50
        found = [attempt["from each model call on"][limit] for attempt in row["attempts"] if attempt["all"]["model_calls"] > limit]
    else:
        found = [attempt[way] for attempt in row["attempts"] if attempt[way] is not None]
    return {kind: sum(part[kind] for part in found) for kind in WORK} if found else None


def saved(rows: list[dict[str, Any]], way: str, limit: int = 0) -> dict[str, dict[str, Any]]:
    """The share of all model calls, tool calls and tokens of these runs that comes after the stop."""
    left = [after_stop(row, way, limit) or dict.fromkeys(WORK, 0) for row in rows]
    return {kind: part_of_work([after[kind] for after in left], [sum(attempt["all"][kind] for attempt in row["attempts"]) for row in rows])
            for kind in WORK}


def reasons(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Runs stopped, by the rule that stopped them first."""
    first = (next((attempt["trip"] for attempt in row["attempts"] if attempt["trip"]), None) for row in rows)
    return dict(sorted(Counter(reason for reason in first if reason).items()))


def other_limits(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Runs stopped with one limit lower or higher than the default."""
    return {name: share(sum(any(attempt["other limits"][name] for attempt in row["attempts"]) for row in rows), len(rows)) for name in OTHER_LIMITS}


EXAMPLES = {  # both are in the half that was read
    "a failed run that asks for the same customer, line and device in turn":
        "gpt-4.1-mini-2025-04-14/telecom/[mms_issue]bad_network_preference|bad_wifi_calling|break_app_sms_permission|data_mode_off|"
        "unseat_sim_card|user_abroad_roaming_enabled_off[PERSONA:Hard]/1",
    "a successful run that searches for the same flight again and again": "o4-mini-2025-04-16/airline/13/2",
}
WAYS = ("fuse", "three in a row", "DetectLoops", "50 model calls", "step limit")  # 50 is the default of UsageLimits in Pydantic AI
FOR_EACH_MESSAGE = ("fuse, for each message", "DetectLoops, for each message")


def with_outcome(rows: list[dict[str, Any]]) -> dict[str, Any]:
    good, bad = ([row for row in rows if row["success"] is outcome] for outcome in (True, False))
    limit = step_limit(rows)

    def stopped(part: list[dict[str, Any]]) -> dict[str, Any]:
        return {way: share(sum(after_stop(row, way, limit) is not None for row in part), len(part)) for way in WAYS + FOR_EACH_MESSAGE}

    return {
        "successful runs stopped": stopped(good), "failed runs stopped": stopped(bad),
        **{f"work of all failed runs after the stop, {way}": saved(bad, way, limit) for way in WAYS + FOR_EACH_MESSAGE},
        "work of the stopped failed runs after the stop, fuse": saved([row for row in bad if after_stop(row, "fuse")], "fuse"),
        "tokens are estimated": any(row["estimated"] for row in rows),
        "the step limit, in model calls": limit,
        **{f"{part_name} runs stopped by the fuse, by group": {
            group: share(sum(after_stop(row, "fuse") is not None for row in part if row["group"] == group), sum(row["group"] == group for row in part))
            for group in sorted({row["group"] for row in rows})} for part_name, part in (("successful", good), ("failed", bad))},
        "reasons, successful runs": reasons(good), "reasons, failed runs": reasons(bad),
        "successful runs stopped, other limits": other_limits(good), "failed runs stopped, other limits": other_limits(bad),
    }


def with_labels(rows: list[dict[str, Any]]) -> dict[str, Any]:
    loops, others = ([row for row in rows if row["loop"] is label] for label in (True, False))
    limit = step_limit(rows)
    out: dict[str, Any] = {"runs with a loop, by the label": share(len(loops), len(rows))}
    for way in WAYS:
        found, wrong = (sum(after_stop(row, way, limit) is not None for row in part) for part in (loops, others))
        out[way] = {"precision": share(found, found + wrong), "recall": share(found, len(loops))}
    return out | {
        "work of the stopped runs after the stop, fuse": saved([row for row in rows if after_stop(row, "fuse")], "fuse"),
        "tokens are estimated": any(row["estimated"] for row in rows),
        "the step limit, in model calls": limit,
        "missed runs with a loop, by the times their most repeated call was made":
            dict(sorted(Counter(str(max(row["most repeated"], default=0)) for row in loops if after_stop(row, "fuse") is None).items())),
        "reasons, runs with a loop": reasons(loops), "reasons, other runs": reasons(others),
    }


def figures(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for names, count in ((WITH_OUTCOME, with_outcome), (WITH_LABELS, with_labels)):
        for name in names:
            out[name] = count([row for row in rows if row["source"] == name])
    out["the three sources with an outcome, together"] = {
        title: {way: share(*(sum(out[name][title][way].get(key, 0) for name in WITH_OUTCOME) for key in ("hits", "n")))
                for way in out[WITH_OUTCOME[0]][title]}
        for title in [f"{part} runs stopped{more}" for more in ("", ", other limits") for part in ("successful", "failed")]}
    judged = [row for row in rows if row["success"] is not None]
    failed = [row for row in judged if row["success"] is False]
    fuse, other = ([after_stop(row, way) is not None for row in judged] for way in ("fuse", "DetectLoops"))
    first = [next(attempt for attempt in row["attempts"] if attempt["trip"]) for row, stopped in zip(judged, fuse, strict=True) if stopped]
    out["the three sources with an outcome, together"] |= {
        "failed runs that never make the same call twice": share(sum(max(row["most repeated"], default=0) < 2 for row in failed), len(failed)),
        "runs stopped by a row of calls that brought nothing new, by the number of different calls in it":
            dict(sorted(Counter(str(attempt["different calls"]) for attempt in first if attempt["trip"] == "no_progress").items())),
        "runs stopped by the fuse and by DetectLoops": {
            title: sum(pair == (mine, theirs) for pair in zip(fuse, other, strict=True))
            for title, mine, theirs in (("by both", True, True), ("by the fuse alone", True, False), ("by DetectLoops alone", False, True))},
    }
    out["all five sources, together"] = {"runs stopped by the rule for calls that differ only in numbers":
                                         share(sum(attempt["only numbers"] for row in rows for attempt in row["attempts"]), len(rows))}
    examples = {title: {"model calls": sum(attempt["all"]["model_calls"] for attempt in row["attempts"]),
                        "model calls after the stop": (after_stop(row, "fuse") or {}).get("model_calls"),
                        "times its most repeated calls were made": row["most repeated"]}
                for title, name in EXAMPLES.items() for row in rows if row["name"] == name}
    return out | ({"runs that README.md tells of": examples} if examples else {})


def measure(directory: Path, jobs: int, cases_file: str | None) -> dict[str, Any]:
    files = [(name, str(file), cases_file is not None) for name in SOURCES for file in sorted(fetch(name, directory).glob(READERS[name][1]))]
    with ProcessPoolExecutor(jobs) as pool:
        rows = [row for found in pool.map(measure_file, files) for row in found]
    if cases_file:
        with open(cases_file, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {name: figures([row for row in rows if row["half"] == name]) for name in ("development", "published")}


# Data ---------------------------------------------------------------------------------------------------

def fetch(key: str, directory: Path) -> Path:
    """The files of one source at its pinned commit. Git checks their contents against the commit id."""
    source, target = SOURCES[key], directory / key

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(target), *args], check=True, text=True, stdout=subprocess.PIPE).stdout

    if not (target / ".git").exists():
        target.mkdir(parents=True, exist_ok=True)
        git("init", "--quiet")
        git("remote", "add", "origin", str(source["url"]))
    done = subprocess.run(["git", "-C", str(target), "rev-parse", "--quiet", "--verify", "HEAD"],
                          text=True, stdout=subprocess.PIPE, check=False).stdout.strip()
    if done != source["commit"]:
        print(f"downloading {source['name']} from {source['url']} ...", file=sys.stderr, flush=True)
        git("sparse-checkout", "set", "--no-cone", *source["paths"])
        git("fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", str(source["commit"]))
        git("checkout", "--quiet", "--detach", str(source["commit"]))
    return target


# Output -------------------------------------------------------------------------------------------------

def shown(value: dict[str, Any]) -> str:
    if not value.get("n"):
        return "-"
    low, high = value["interval"]
    return f"{value['percent']:5.1f}%  [{low:.1f}, {high:.1f}]  {value['hits']} of {value['n']}"


def report(result: dict[str, Any], names: Iterable[str]) -> str:
    lines = []
    for name in names:
        lines += ["", f"== {name} runs =="]
        for source, found in result[name].items():
            lines += ["", source]
            for title, value in found.items():
                if isinstance(value, dict) and "percent" in value:
                    lines.append(f"  {title}: {shown(value)}")
                elif isinstance(value, dict):
                    lines.append(f"  {title}")
                    lines += [f"    {key:<16} {shown(part) if isinstance(part, dict) and 'n' in part else part}" for key, part in value.items()]
                else:
                    lines.append(f"  {title}: {value}")
    return "\n".join(lines)


def written(value: Any, margin: str = "") -> str:
    """JSON with one figure per line."""
    if isinstance(value, dict) and any(isinstance(part, dict) for part in value.values()):
        lines = [f"{margin} {json.dumps(key)}: {written(part, margin + ' ')}" for key, part in value.items()]
        return "{\n" + ",\n".join(lines) + f"\n{margin}}}"
    if isinstance(value, list) and any(isinstance(part, dict) for part in value):
        return "[\n" + ",\n".join(f"{margin} {written(part, margin + ' ')}" for part in value) + f"\n{margin}]"
    return json.dumps(value, ensure_ascii=False)


def differences(old: Any, new: Any, where: str = "") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        return [line for key in sorted({*old, *new}) for line in differences(old.get(key), new.get(key), f"{where}/{key}")]
    return [] if old == new else [f"{where or '/'}: stored {json.dumps(old)}, measured {json.dumps(new)}"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with results.json instead of writing it")
    parser.add_argument("--cache", type=Path, default=HERE / ".cache", help="where the data is kept")
    parser.add_argument("--cases", metavar="FILE", help="write what happened to every run to a JSON lines file")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="processes at the same time")
    args = parser.parse_args()
    if answers_until_a_loop is None and not args.check:
        parser.error("results.json also holds the comparison with Pydantic AI: pip install -r validation/requirements.txt")
    found = measure(args.cache.resolve(), args.jobs, args.cases)
    print(report(found, ["published"]))
    result = {"sources": [{key: value for key, value in source.items() if key != "paths"} for source in SOURCES.values()],
              "figures": found}
    stored = HERE / "results.json"
    if args.check:
        wrong = differences(json.loads(stored.read_bytes()), result)
        if answers_until_a_loop is None:
            wrong = [line for line in wrong if "DetectLoops" not in line]
            print("\nDetectLoops was not measured, because the packages of validation/requirements.txt are not installed.")
        print("\nThe figures are those in results.json." if not wrong else "\nNot the figures in results.json:\n" + "\n".join(wrong))
        return 1 if wrong else 0
    stored.write_text(written(result) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
