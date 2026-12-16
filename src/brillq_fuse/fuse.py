"""The breaker: budgets, loop detection and the trip."""

from __future__ import annotations

import fnmatch
import functools
import hashlib
import json
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, TypeVar

from .usage import Usage, read_model, read_usage

F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class Limits:
    """Budgets and loop rules for one run. ``None`` switches a rule off."""

    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None
    max_cost: float | None = None
    max_seconds: float | None = None
    max_steps: int | None = None
    max_tool_calls: int | None = None
    max_calls_per_tool: Mapping[str, int] = field(default_factory=dict)
    max_input_tokens_per_call: int | None = None
    max_identical_calls: int | None = 4
    max_no_progress: int | None = 3
    max_cycle_repeats: int | None = 3
    max_cycle_length: int = 6
    max_error_streak: int | None = 5
    warn_at: float = 0.8


@dataclass(frozen=True)
class Price:
    """Price per one million tokens, in the currency of your price list."""

    input: float
    output: float
    cached_input: float | None = None
    cache_write: float | None = None

    def cost(self, usage: Usage) -> float:
        cached = usage.cached_input_tokens
        written = usage.cache_write_tokens
        fresh = max(0, usage.input_tokens - cached - written)
        return (
            fresh * self.input
            + cached * (self.input if self.cached_input is None else self.cached_input)
            + written * (self.input if self.cache_write is None else self.cache_write)
            + usage.output_tokens * self.output
        ) / 1_000_000


class Prices:
    """Price table keyed by model name or glob pattern such as ``"gpt-5*"``.

    No prices are built in: they change often, so they come from your
    provider's price list. The longest matching pattern wins.
    """

    def __init__(self, table: Mapping[str, Any] | None = None) -> None:
        self.table: dict[str, Price] = {}
        for pattern, value in (table or {}).items():
            if isinstance(value, Price):
                price = value
            elif isinstance(value, Mapping):
                price = Price(**value)
            else:
                price = Price(*value)
            self.table[pattern] = price

    def find(self, model: str | None) -> Price | None:
        if model and model in self.table:
            return self.table[model]
        matches = [p for p in self.table if model and fnmatch.fnmatchcase(model, p)]
        if matches:
            return self.table[max(matches, key=len)]
        return self.table.get("*")

    @classmethod
    def from_json(cls, text: str) -> Prices:
        return cls(json.loads(text))


@dataclass
class Trip:
    reason: str
    message: str
    value: float | None = None
    limit: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)


class FuseTripped(RuntimeError):
    """Raised when a budget is used up or a loop is detected."""

    def __init__(self, trip: Trip) -> None:
        super().__init__(trip.message)
        self.trip = trip


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(value)


def signature(name: str, args: Any) -> str:
    digest = hashlib.sha256(_canonical(args).encode("utf-8")).hexdigest()[:16]
    return f"{name}:{digest}"


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()[:16]


def find_cycle(calls: list[str], max_length: int, repeats: int) -> tuple[list[str], int] | None:
    """A pattern of two or more different calls that the end of ``calls`` repeats ``repeats`` times."""
    for length in range(2, max_length + 1):
        need = length * repeats
        if len(calls) < need:
            break
        tail = calls[-need:]
        pattern = tail[:length]
        if len(set(pattern)) < 2:
            continue
        if all(tail[i] == pattern[i % length] for i in range(need)):
            count = repeats
            while (
                len(calls) >= length * (count + 1)
                and calls[len(calls) - length * (count + 1) : len(calls) - length * count] == pattern
            ):
                count += 1
            return pattern, count
    return None


class Fuse:
    """Tracks one agent run and stops it when a limit is reached.

    Record model calls with :meth:`record_llm` (or guard them with
    :meth:`before_llm` and the :meth:`watch` decorator) and tool calls with
    :meth:`before_tool` / :meth:`after_tool` (or the :meth:`tool` decorator).
    When a limit is crossed the fuse trips: it raises :class:`FuseTripped`
    (``raise_on_trip=True``, the default) or only records the trip.

    A child fuse (:meth:`child`) has its own limits and loop rules, and its
    usage also counts toward the budgets of its parent, so a team of agents
    shares one budget.
    """

    def __init__(
        self,
        limits: Limits | None = None,
        prices: Prices | Mapping[str, Any] | None = None,
        *,
        name: str = "run",
        raise_on_trip: bool = True,
        on_warn: Callable[[str, float, float], None] | None = None,
        on_trip: Callable[[Trip], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        parent: Fuse | None = None,
    ) -> None:
        self.limits = limits or Limits()
        self.prices = prices if isinstance(prices, Prices) or prices is None else Prices(prices)
        self.name = name
        self.raise_on_trip = raise_on_trip
        self.on_warn = on_warn
        self.on_trip = on_trip
        self.clock = clock
        self.parent = parent
        self.started = clock()
        self.usage = Usage()
        self.cost = 0.0
        self.unpriced_models: set[str] = set()
        self.steps = 0
        self.tool_calls = 0
        self.per_tool: Counter[str] = Counter()
        self.per_model: dict[str, Usage] = {}
        self.calls: deque[str] = deque(maxlen=500)
        self.results: dict[str, deque[str]] = {}
        self.error_streak = 0
        self.trip: Trip | None = None
        self.warned: set[str] = set()
        self._lock = threading.RLock()

    def child(self, name: str, limits: Limits | None = None) -> Fuse:
        """A fuse for a sub-agent whose usage also counts for this fuse."""
        return Fuse(limits, self.prices, name=f"{self.name}/{name}", raise_on_trip=self.raise_on_trip,
                    on_warn=self.on_warn, on_trip=self.on_trip, clock=self.clock, parent=self)

    def _chain(self) -> list[Fuse]:
        chain, node = [], self
        while node is not None:
            chain.append(node)
            node = node.parent
        return chain

    @property
    def tripped(self) -> bool:
        return self.trip is not None

    @property
    def elapsed(self) -> float:
        return self.clock() - self.started

    def __enter__(self) -> Fuse:
        self.started = self.clock()
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    # ------------------------------------------------------------------ trips

    def _fire(self, trip: Trip) -> None:
        if self.trip is None:
            self.trip = trip
            if self.on_trip:
                self.on_trip(trip)
        if self.raise_on_trip:
            raise FuseTripped(self.trip)

    def _over(self, key: str, value: float, limit: float | None, what: str, planned: bool) -> None:
        if limit is None:
            return
        if value > limit or (planned and value >= limit):
            self._fire(Trip(key, f"{self.name}: {what} {value:g} reached the limit {limit:g}", value, limit))
        elif self.on_warn and key not in self.warned and value >= self.limits.warn_at * limit:
            self.warned.add(key)
            self.on_warn(key, value, limit)

    def _budgets(self, planned_llm: bool = False, planned_tool: bool = False) -> None:
        if self.trip is not None:
            self._fire(self.trip)
            return
        lim = self.limits
        self._over("seconds", round(self.elapsed, 3), lim.max_seconds, "running time in seconds", planned_llm or planned_tool)
        self._over("input_tokens", self.usage.input_tokens, lim.max_input_tokens, "input tokens", planned_llm)
        self._over("output_tokens", self.usage.output_tokens, lim.max_output_tokens, "output tokens", planned_llm)
        self._over("total_tokens", self.usage.total_tokens, lim.max_total_tokens, "total tokens", planned_llm)
        self._over("cost", round(self.cost, 6), lim.max_cost, "cost", planned_llm)
        self._over("steps", self.steps, lim.max_steps, "model calls", planned_llm)
        self._over("tool_calls", self.tool_calls, lim.max_tool_calls, "tool calls", planned_tool)

    def check(self) -> None:
        """Check every budget, including running time, on this fuse and its parents."""
        for node in self._chain():
            with node._lock:
                node._budgets()

    # ------------------------------------------------------------------ model calls

    def before_llm(self) -> None:
        """Call before a model call: trips if a budget has no room left for it."""
        for node in self._chain():
            with node._lock:
                node._budgets(planned_llm=True)

    def record_llm(self, response: Any = None, *, usage: Usage | Mapping[str, Any] | None = None,
                   model: str | None = None) -> Usage:
        """Add one model call. ``response`` may be an SDK response object or its dict."""
        read = usage if isinstance(usage, Usage) else read_usage(usage if usage is not None else response)
        read = read or Usage()
        model = model or read_model(response)
        chain = self._chain()
        for node in chain:
            with node._lock:
                node.steps += 1
                node.usage = node.usage + read
                key = model or "unknown"
                node.per_model[key] = node.per_model.get(key, Usage()) + read
                if node.prices is not None:
                    price = node.prices.find(model)
                    if price is None:
                        node.unpriced_models.add(key)
                    else:
                        node.cost += price.cost(read)
        for node in chain:
            with node._lock:
                per_call = node.limits.max_input_tokens_per_call
                if per_call is not None and read.input_tokens > per_call:
                    node._fire(Trip("input_tokens_per_call",
                                    f"{node.name}: one call sent {read.input_tokens} input tokens, "
                                    f"over the limit {per_call}", read.input_tokens, per_call))
                node._budgets()
        return read

    # ------------------------------------------------------------------ tool calls

    def _loops(self, name: str, sig: str) -> None:
        lim = self.limits
        planned = [*self.calls, sig]
        if lim.max_identical_calls is not None:
            same = planned.count(sig)
            if same > lim.max_identical_calls:
                self._fire(Trip("identical_calls",
                                f"{self.name}: {name} would run a {same}th time with the same arguments",
                                same, lim.max_identical_calls, {"tool": name}))
        if lim.max_cycle_repeats is not None:
            cycle = find_cycle(planned, lim.max_cycle_length, lim.max_cycle_repeats)
            if cycle is not None:
                pattern, count = cycle
                names = [p.split(":", 1)[0] for p in pattern]
                self._fire(Trip("cycle", f"{self.name}: the calls {' -> '.join(names)} repeat {count} times",
                                count, lim.max_cycle_repeats, {"pattern": names}))
        limit = lim.max_calls_per_tool.get(name)
        if limit is not None and self.per_tool[name] + 1 > limit:
            self._fire(Trip("calls_per_tool", f"{self.name}: {name} would run more than {limit} times",
                            self.per_tool[name] + 1, limit, {"tool": name}))

    def before_tool(self, name: str, args: Any = None) -> None:
        """Call before running a tool. Trips if the call would exceed a budget or repeat a loop."""
        sig = signature(name, args)
        for depth, node in enumerate(self._chain()):
            with node._lock:
                node._budgets(planned_tool=True)
                if depth == 0:
                    node._loops(name, sig)
                else:
                    limit = node.limits.max_calls_per_tool.get(name)
                    if limit is not None and node.per_tool[name] + 1 > limit:
                        node._fire(Trip("calls_per_tool", f"{node.name}: {name} would run more than {limit} times",
                                        node.per_tool[name] + 1, limit, {"tool": name}))

    def after_tool(self, name: str, args: Any = None, result: Any = None,
                   error: BaseException | str | None = None) -> None:
        """Call after a tool ran, with its result or its error."""
        sig = signature(name, args)
        chain = self._chain()
        for node in chain:
            with node._lock:
                node.tool_calls += 1
                node.per_tool[name] += 1
        with self._lock:
            self.calls.append(sig)
            lim = self.limits
            self.error_streak = self.error_streak + 1 if error is not None else 0
            history = self.results.setdefault(sig, deque(maxlen=20))
            history.append(_digest({"error": str(error)} if error is not None else result))
            if lim.max_error_streak is not None and self.error_streak >= lim.max_error_streak:
                self._fire(Trip("error_streak", f"{self.name}: {self.error_streak} tool errors in a row",
                                self.error_streak, lim.max_error_streak, {"last_error": str(error)}))
            need = lim.max_no_progress
            if need is not None and len(history) >= need:
                same_result = len(set(list(history)[-need:])) == 1
                same_call = list(self.calls)[-need:] == [sig] * need
                if same_result and same_call:
                    self._fire(Trip("no_progress",
                                    f"{self.name}: {name} returned the same result {need} times in a row",
                                    need, need, {"tool": name}))
        for node in chain:
            with node._lock:
                node._budgets()

    def tool(self, func: F | None = None, *, name: str | None = None) -> Any:
        """Decorator that guards a tool function with :meth:`before_tool` and :meth:`after_tool`."""

        def wrap(fn: F) -> F:
            tool_name = name or fn.__name__

            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                call_args = {"args": list(args), "kwargs": kwargs} if args else kwargs
                self.before_tool(tool_name, call_args)
                try:
                    result = fn(*args, **kwargs)
                except FuseTripped:
                    raise
                except Exception as error:
                    self.after_tool(tool_name, call_args, error=error)
                    raise
                self.after_tool(tool_name, call_args, result)
                return result

            return wrapper  # type: ignore[return-value]

        return wrap(func) if func is not None else wrap

    def watch(self, func: F) -> F:
        """Decorator for a function that calls a model: checks the budget first, then records usage."""

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            self.before_llm()
            response = func(*args, **kwargs)
            self.record_llm(response, model=kwargs.get("model"))
            return response

        return wrapper  # type: ignore[return-value]

    # ------------------------------------------------------------------ reporting

    def remaining(self) -> dict[str, float]:
        lim = self.limits
        pairs = [
            ("total_tokens", self.usage.total_tokens, lim.max_total_tokens),
            ("input_tokens", self.usage.input_tokens, lim.max_input_tokens),
            ("output_tokens", self.usage.output_tokens, lim.max_output_tokens),
            ("cost", self.cost, lim.max_cost),
            ("seconds", self.elapsed, lim.max_seconds),
            ("steps", self.steps, lim.max_steps),
            ("tool_calls", self.tool_calls, lim.max_tool_calls),
        ]
        return {key: max(0.0, limit - used) for key, used, limit in pairs if limit is not None}

    def budget_note(self) -> str:
        """One sentence about the remaining budget, to add to the model's instructions."""
        formats = {
            "total_tokens": "{:,.0f} tokens", "input_tokens": "{:,.0f} input tokens",
            "output_tokens": "{:,.0f} output tokens", "cost": "{:,.2f} in cost",
            "seconds": "{:,.0f} seconds", "steps": "{:,.0f} model calls", "tool_calls": "{:,.0f} tool calls",
        }
        parts = [formats[k].format(v) for k, v in self.remaining().items()]
        if not parts:
            return "No budget limits are set for this task."
        return "Remaining budget for this task: " + ", ".join(parts) + ". Plan to finish within it."

    def report(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tripped": self.trip is not None,
            "trip": asdict(self.trip) if self.trip else None,
            "elapsed_seconds": round(self.elapsed, 3),
            "usage": {**asdict(self.usage), "total_tokens": self.usage.total_tokens},
            "cost": round(self.cost, 6),
            "unpriced_models": sorted(self.unpriced_models),
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "per_tool": dict(self.per_tool),
            "per_model": {k: {**asdict(v), "total_tokens": v.total_tokens} for k, v in self.per_model.items()},
            "warnings": sorted(self.warned),
        }
