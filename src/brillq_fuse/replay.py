"""Replaying a recorded run through a fuse: where would it have stopped, and what could that have saved?

Two input formats are read:

* JSON Lines, one event per line: ``{"type": "llm", "model": ..., "usage": {...}}``
  (or ``"response": {...}`` with a provider response) and
  ``{"type": "tool", "name": ..., "args": {...}, "result": ..., "error": ...}``.
  Optional are ``"start"`` and ``"time"``, when the call began and when it ended,
  in seconds since the start of the run. A recording without ``"start"`` is
  replayed as if every call had waited for the one before it, so give it when
  calls ran at the same time. A tool event without ``"args"`` or ``"result"``
  takes no part in the rules that compare them.
* OpenTelemetry traces as OTLP JSON, using the GenAI semantic conventions
  (``gen_ai.operation.name``, ``gen_ai.usage.input_tokens``, ``gen_ai.tool.name``,
  ``gen_ai.tool.call.arguments``), as one document or one document per line.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from .fuse import Fuse, FuseTripped, Limits, Prices
from .usage import Usage, _int, read_model, read_usage

INFERENCE = {"chat", "text_completion", "generate_content", "responses", "completion"}


@dataclass
class Event:
    type: str
    time: float | None = None  # when the call ended, in seconds since the start of the run
    model: str | None = None
    usage: Usage | None = None
    name: str = ""
    args: Any = None
    result: Any = None
    error: str | None = None
    start: float | None = None  # when the call began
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
        began, ended = (_seconds(item.get(key), key, number) for key in ("start", "time"))
        if kind == "llm":
            usage = read_usage(item.get("usage") if "usage" in item else item.get("response"))
            yield Event("llm", ended, item.get("model") or read_model(item.get("response")), usage, start=began)
        elif kind == "tool":
            yield Event("tool", ended, name=str(item.get("name", "tool")),
                        args=item.get("args", {"_line": number}),
                        result=item.get("result"), error=item.get("error") or None, start=began, has_result="result" in item)


def _seconds(value: Any, key: str, number: int) -> float | None:
    try:
        seconds = None if value is None else float(value)
    except (TypeError, ValueError):
        seconds = math.nan
    if seconds is not None and not math.isfinite(seconds):
        raise ValueError(f'line {number}: "{key}" must be a number of seconds since the start of the run')
    return seconds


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
    """What a fuse would have done with a recorded run.

    The recorded run went on to its end, so ``saved`` is a potential saving. It holds only calls that would have begun
    after the stop. Calls that were already under way at the stop are part of ``used``: they had been sent and are paid
    for. ``used`` and ``saved`` together are the whole recorded run.
    """

    events: int
    stopped_at: int | None  # the event at whose end, or just before whose beginning, the fuse trips
    trip: dict[str, Any] | None
    used: dict[str, Any]
    saved: dict[str, Any] = field(default_factory=dict)
    stopped_after: float | None = None  # seconds from the start of the run to the stop, if the recording has times
    under_way: list[int] = field(default_factory=list)  # events that had begun and not ended at the stop
    avoided: list[int] = field(default_factory=list)  # events that would have begun later


class _Call:
    """Stands for the task that waits for one recorded model call: until the call ends, it counts toward the limits."""

    def done(self) -> bool:
        return False


def moments(events: Sequence[Event]) -> list[tuple[float, int, bool]]:
    """Every beginning and every end in the order in which they happened: seconds, index of the event, whether it ended.

    An event without a beginning is taken to begin when the one before it ended, and an event without any time to take
    none. What ends at the same second as something else begins comes first.
    """
    found: list[tuple[float, bool, int, bool]] = []
    last = 0.0
    for index, event in enumerate(events):
        began = event.start
        ended = event.time if event.time is not None else began if began is not None else last
        began = min(last, ended) if began is None else min(began, ended)
        found += [(began, True, index, False), (ended, began == ended, index, True)]
        last = ended
    return [(seconds, index, ended) for seconds, _, index, ended in sorted(found)]


def replay(events: Sequence[Event], limits: Limits, prices: Prices | None = None) -> ReplayResult:
    """Run recorded events through a fuse and report the first trip.

    Every beginning and every end takes place at its own time, so calls may overlap: the fuse checks a call when it
    begins and counts it when it ends. After the trip nothing begins, and what is under way still ends, as in a live run.
    """
    now = [0.0]
    fuse = Fuse(limits, prices, clock=lambda: now[0])
    order = moments(events)
    running: dict[int, _Call] = {}
    stop: tuple[int, float] | None = None
    under_way: list[int] = []
    avoided: list[int] = []
    for seconds, index, ended in order:
        if not ended and stop is not None:
            avoided.append(index)
            continue
        if ended and index not in running:  # it never began
            continue
        event, now[0] = events[index], seconds
        try:
            if ended:
                _end(fuse, event, index, running.pop(index))
            else:
                call = _Call()
                _begin(fuse, event, call)
                running[index] = call
        except FuseTripped:
            if stop is None:
                stop = index, seconds
                under_way = sorted(running)
                if not ended:
                    avoided.append(index)
    report = fuse.report()
    if stop is None:
        return ReplayResult(len(events), None, None, report)
    timed = any(event.start is not None or event.time is not None for event in events)
    saved = {**_total([events[index] for index in avoided], prices),
             "seconds": round(order[-1][0] - now[0], 3) if timed else None}
    return ReplayResult(len(events), stop[0], report["trip"], report, saved, round(stop[1], 3) if timed else None,
                        under_way, sorted(avoided))


def _begin(fuse: Fuse, event: Event, call: _Call) -> None:
    if event.type == "llm":
        fuse._llm_begins(call)
    else:
        fuse.before_tool(event.name, event.args)


def _end(fuse: Fuse, event: Event, index: int, call: _Call) -> None:
    if event.type == "llm":
        fuse._llm_ended(call)
        fuse.record_llm(usage=event.usage, model=event.model)
    else:
        fuse.after_tool(event.name, event.args, event.result if event.has_result else {"_event": index}, event.error)


def _total(events: Sequence[Event], prices: Prices | None) -> dict[str, Any]:
    """The calls, tokens and cost of the events."""
    models = [event for event in events if event.type == "llm"]
    usage = sum((event.usage or Usage() for event in models), Usage())
    priced = [(prices.find(event.model), event.usage) for event in models] if prices else []
    return {"model_calls": len(models), "tool_calls": len(events) - len(models), "total_tokens": usage.total_tokens,
            "cost": round(sum(price.cost(used) for price, used in priced if price and used), 6)}
