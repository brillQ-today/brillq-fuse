"""Replaying a recorded run through a fuse: where would it have stopped, and what would it have saved?

Two input formats are read:

* JSON Lines, one event per line: ``{"type": "llm", "model": ..., "usage": {...}}``
  (or ``"response": {...}`` with a provider response) and
  ``{"type": "tool", "name": ..., "args": {...}, "result": ..., "error": ...}``.
  An optional ``"time"`` gives seconds since the start of the run.
* OpenTelemetry traces as OTLP JSON, using the GenAI semantic conventions
  (``gen_ai.operation.name``, ``gen_ai.usage.input_tokens``, ``gen_ai.tool.name``,
  ``gen_ai.tool.call.arguments``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from .fuse import Fuse, FuseTripped, Limits, Prices
from .usage import Usage, read_usage

INFERENCE = {"chat", "text_completion", "generate_content", "responses", "completion"}


@dataclass
class Event:
    type: str
    time: float | None = None
    model: str | None = None
    usage: Usage | None = None
    name: str = ""
    args: Any = None
    result: Any = None
    error: str | None = None


def _value(attr: dict[str, Any]) -> Any:
    value = attr.get("value", {})
    for key in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if key in value:
            return int(value[key]) if key == "intValue" else value[key]
    return None


def events_from_otlp(data: dict[str, Any]) -> list[Event]:
    spans = []
    for resource in data.get("resourceSpans", []):
        for scope in resource.get("scopeSpans", []):
            spans.extend(scope.get("spans", []))
    spans.sort(key=lambda s: int(s.get("startTimeUnixNano", 0)))
    if not spans:
        return []
    origin = int(spans[0].get("startTimeUnixNano", 0))
    events = []
    for span in spans:
        attrs = {a["key"]: _value(a) for a in span.get("attributes", [])}
        op = attrs.get("gen_ai.operation.name")
        when = (int(span.get("endTimeUnixNano", span.get("startTimeUnixNano", 0))) - origin) / 1e9
        failed = span.get("status", {}).get("code") in (2, "STATUS_CODE_ERROR")
        if op in INFERENCE:
            usage = Usage(int(attrs.get("gen_ai.usage.input_tokens") or 0),
                          int(attrs.get("gen_ai.usage.output_tokens") or 0),
                          int(attrs.get("gen_ai.usage.cache_read.input_tokens") or 0),
                          int(attrs.get("gen_ai.usage.cache_write.input_tokens") or 0),
                          int(attrs.get("gen_ai.usage.reasoning.output_tokens") or 0))
            model = attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model")
            events.append(Event("llm", when, model, usage))
        elif op == "execute_tool":
            raw = attrs.get("gen_ai.tool.call.arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                args = raw
            if args is None:
                args = {"_span": span.get("spanId")}
            error = attrs.get("error.type") if failed else None
            events.append(Event("tool", when, name=str(attrs.get("gen_ai.tool.name", "tool")),
                                args=args, result=attrs.get("gen_ai.tool.call.result"),
                                error=str(error or "error") if failed else None))
    return events


def events_from_jsonl(lines: Iterable[str]) -> Iterator[Event]:
    for line in lines:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        kind = item.get("type")
        if kind == "llm":
            usage = read_usage(item.get("usage") if "usage" in item else item.get("response"))
            yield Event("llm", item.get("time"), item.get("model"), usage or Usage())
        elif kind == "tool":
            yield Event("tool", item.get("time"), name=item.get("name", "tool"), args=item.get("args"),
                        result=item.get("result"), error=item.get("error"))


def load_events(text: str) -> list[Event]:
    stripped = text.lstrip()
    if stripped.startswith("{") and "resourceSpans" in stripped[:2000]:
        return events_from_otlp(json.loads(text))
    return list(events_from_jsonl(text.splitlines()))


@dataclass
class ReplayResult:
    events: int
    stopped_at: int | None
    trip: dict[str, Any] | None
    used: dict[str, Any]
    saved: dict[str, Any] = field(default_factory=dict)


def replay(events: list[Event], limits: Limits, prices: Prices | None = None) -> ReplayResult:
    """Run the recorded events through a fuse and report the first trip."""
    now = [0.0]
    fuse = Fuse(limits, prices, clock=lambda: now[0])
    stopped = None
    first_avoided = len(events)
    for index, event in enumerate(events):
        if event.time is not None:
            now[0] = float(event.time)
        ran = False
        try:
            if event.type == "llm":
                fuse.before_llm()
                ran = True
                fuse.record_llm(usage=event.usage, model=event.model)
            else:
                fuse.before_tool(event.name, event.args)
                ran = True
                fuse.after_tool(event.name, event.args, event.result, event.error)
        except FuseTripped:
            stopped = index
            first_avoided = index + 1 if ran else index
            break
    used = fuse.report()
    saved: dict[str, Any] = {}
    if stopped is not None:
        rest_usage = Usage()
        rest_cost = 0.0
        rest_tools = 0
        rest_llm = 0
        for event in events[first_avoided:]:
            if event.type == "llm" and event.usage is not None:
                rest_usage = rest_usage + event.usage
                rest_llm += 1
                price = prices.find(event.model) if prices else None
                rest_cost += price.cost(event.usage) if price else 0.0
            elif event.type == "tool":
                rest_tools += 1
        saved = {"model_calls": rest_llm, "tool_calls": rest_tools,
                 "total_tokens": rest_usage.total_tokens, "cost": round(rest_cost, 6)}
    return ReplayResult(len(events), stopped, used["trip"], used, saved)
