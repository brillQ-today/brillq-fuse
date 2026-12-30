"""Replaying a recorded run through a fuse: where would it have stopped, and what would it have saved?

Two input formats are read:

* JSON Lines, one event per line: ``{"type": "llm", "model": ..., "usage": {...}}``
  (or ``"response": {...}`` with a provider response) and
  ``{"type": "tool", "name": ..., "args": {...}, "result": ..., "error": ...}``.
  An optional ``"time"`` gives seconds since the start of the run. A tool event
  without ``"args"`` or ``"result"`` takes no part in the rules that compare them.
* OpenTelemetry traces as OTLP JSON, using the GenAI semantic conventions
  (``gen_ai.operation.name``, ``gen_ai.usage.input_tokens``, ``gen_ai.tool.name``,
  ``gen_ai.tool.call.arguments``), as one document or one document per line.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from .fuse import Fuse, FuseTripped, Limits, Prices
from .usage import Usage, _int, read_model, read_usage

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
    start: float | None = None  # when the call began, if ``time`` is when it ended
    has_result: bool = True  # False if the recording does not say what the tool returned


def _value(attr: dict[str, Any]) -> Any:
    value = attr.get("value") or {}
    if "kvlistValue" in value:
        return {item["key"]: _value(item) for item in value["kvlistValue"].get("values", [])}
    if "arrayValue" in value:
        return [_value({"value": item}) for item in value["arrayValue"].get("values", [])]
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
        began = (int(span.get("startTimeUnixNano", 0)) - origin) / 1e9
        when = (int(span.get("endTimeUnixNano", span.get("startTimeUnixNano", 0))) - origin) / 1e9
        error = attrs.get("error.type")
        if span.get("status", {}).get("code") in (2, "STATUS_CODE_ERROR"):
            error = error or "error"
        if op in INFERENCE:
            sent = _int(attrs.get("gen_ai.usage.input_tokens"))
            read = _int(attrs.get("gen_ai.usage.cache_read.input_tokens"))
            written = _int(attrs.get("gen_ai.usage.cache_creation.input_tokens")
                           or attrs.get("gen_ai.usage.cache_write.input_tokens"))
            if read + written > sent:  # the conventions count cached tokens as input; some exporters do not
                sent += read + written
            usage = Usage(sent, _int(attrs.get("gen_ai.usage.output_tokens")), read, written,
                          _int(attrs.get("gen_ai.usage.reasoning.output_tokens")))
            model = attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model")
            events.append(Event("llm", when, model, usage, start=began))
        elif op == "execute_tool":
            raw = attrs.get("gen_ai.tool.call.arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                args = raw
            if args is None:
                args = {"_span": span.get("spanId")}
            result = attrs.get("gen_ai.tool.call.result")
            events.append(Event("tool", when, name=str(attrs.get("gen_ai.tool.name", "tool")),
                                args=args, result=result, error=str(error) if error else None,
                                start=began, has_result=result is not None))
    return events


def events_from_jsonl(lines: Iterable[str]) -> Iterator[Event]:
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"line {number} is not valid JSON ({error.msg} at column {error.colno})") from None
        if not isinstance(item, dict):
            raise ValueError(f"line {number}: an event must be a JSON object")
        kind = item.get("type")
        if kind == "llm":
            usage = read_usage(item.get("usage") if "usage" in item else item.get("response"))
            yield Event("llm", item.get("time"), item.get("model") or read_model(item.get("response")), usage)
        elif kind == "tool":
            yield Event("tool", item.get("time"), name=str(item.get("name", "tool")),
                        args=item.get("args", {"_line": number}),
                        result=item.get("result"), error=item.get("error") or None, has_result="result" in item)


def load_events(text: str) -> list[Event]:
    # Only line feeds end a line: JSON strings may hold other separators, such as U+2028.
    lines = text.removeprefix("\ufeff").split("\n")
    if "resourceSpans" in text:
        try:
            documents = [json.loads(text.removeprefix("\ufeff"))]
        except ValueError:
            documents = [json.loads(line) for line in lines if line.strip()]
        if all(isinstance(document, dict) and "resourceSpans" in document for document in documents):
            return events_from_otlp({"resourceSpans": [r for d in documents for r in d["resourceSpans"]]})
    return list(events_from_jsonl(lines))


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
        began = event.time if event.start is None else event.start
        if began is not None:
            now[0] = float(began)
        ran = False
        try:
            if event.type == "llm":
                fuse.before_llm()
                ran = True
                if event.time is not None:
                    now[0] = float(event.time)
                fuse.record_llm(usage=event.usage, model=event.model)
            else:
                fuse.before_tool(event.name, event.args)
                ran = True
                if event.time is not None:
                    now[0] = float(event.time)
                result = event.result if event.has_result else {"_event": index}
                fuse.after_tool(event.name, event.args, result, event.error)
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
            if event.type == "llm":
                usage = event.usage or Usage()
                rest_usage = rest_usage + usage
                rest_llm += 1
                price = prices.find(event.model) if prices else None
                rest_cost += price.cost(usage) if price else 0.0
            elif event.type == "tool":
                rest_tools += 1
        saved = {"model_calls": rest_llm, "tool_calls": rest_tools,
                 "total_tokens": rest_usage.total_tokens, "cost": round(rest_cost, 6)}
    return ReplayResult(len(events), stopped, used["trip"], used, saved)
