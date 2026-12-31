"""The breaker: budgets, loop detection and the trip."""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import functools
import hashlib
import inspect
import json
import threading
import time
import warnings
import weakref
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, TypeVar, cast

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


def _plain(value: Any) -> Any:
    return sorted(map(str, value)) if isinstance(value, (set, frozenset)) else str(value)


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=_plain)
    except (TypeError, ValueError):
        return ascii(value)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("ascii")).hexdigest()[:16]


def signature(name: str, args: Any) -> str:
    """Identifies a call. Arguments given as JSON text count the same as the object they describe."""
    if isinstance(args, str) and args.lstrip()[:1] in ("{", "["):
        with contextlib.suppress(ValueError):
            args = json.loads(args)
    return f"{name}:{_digest(args)}"


def _shown(value: float) -> str:
    return str(value) if isinstance(value, int) else f"{value:g}"


def _ordinal(n: int) -> str:
    ending = "th" if n % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{ending}"


def _caller() -> asyncio.Task[Any] | threading.Thread:
    """The asyncio task or the thread that is running."""
    try:
        return asyncio.current_task() or threading.current_thread()
    except RuntimeError:
        return threading.current_thread()


def _arguments(func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """The arguments of a call by name, so that f("x") and f(query="x") are the same call."""
    try:
        parameters = inspect.signature(func)
        bound = parameters.bind(*args, **kwargs)
    except (TypeError, ValueError):
        return {"args": list(args), "kwargs": kwargs} if args else kwargs
    bound.apply_defaults()
    named = dict(bound.arguments)
    for parameter in parameters.parameters.values():
        if parameter.kind is parameter.VAR_KEYWORD:
            named.update(named.pop(parameter.name))
    return named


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


def _same_kind(func: F, start: Callable[..., Any]) -> F:
    """``start`` as a coroutine function if ``func`` is one, with the name and signature of ``func``."""
    if inspect.iscoroutinefunction(func):
        @functools.wraps(func)
        async def later(*args: Any, **kwargs: Any) -> Any:
            return await start(*args, **kwargs)

        return cast(F, later)
    return cast(F, functools.wraps(func)(start))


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

    A fuse may be used from several threads and asyncio tasks. Calls that have
    started and not finished count toward the limits on calls, so calls made at
    the same time cannot pass a limit together.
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
        if self.limits.max_cost is not None and self.prices is None:
            raise ValueError("max_cost needs a price table: pass prices={\"model or pattern\": (input, output)}")
        self.started = clock()
        self.usage = Usage()
        self.cost = 0.0
        self.unpriced_models: set[str] = set()
        self.unmetered_calls = 0  # model calls without readable usage
        self.steps = 0
        self.tool_calls = 0
        self.per_tool: Counter[str] = Counter()
        self.per_model: dict[str, Usage] = {}
        self.calls: deque[str] = deque(maxlen=max(500, self.limits.max_cycle_length * (self.limits.max_cycle_repeats or 0)))
        self.error_streak = 0
        self._seen: Counter[str] = Counter()  # finished calls by signature
        self._open: Counter[str] = Counter()  # started calls by signature
        self._open_tools: Counter[str] = Counter()  # started calls by tool
        self._planned: weakref.WeakSet[Any] = weakref.WeakSet()  # tasks and threads in a model call
        self._last: tuple[str, str] | None = None  # signature and result of the last call
        self._repeats = 0
        self.trip: Trip | None = None
        self.warned: set[str] = set()
        # One lock for a whole team: a call is checked against every budget and counted in one step.
        self._lock: threading.RLock = parent._lock if parent is not None else threading.RLock()

    def child(self, name: str, limits: Limits | None = None) -> Fuse:
        """A fuse for a sub-agent whose usage also counts for this fuse."""
        return Fuse(limits, self.prices, name=f"{self.name}/{name}", raise_on_trip=self.raise_on_trip,
                    on_warn=self.on_warn, on_trip=self.on_trip, clock=self.clock, parent=self)

    def _chain(self) -> list[Fuse]:
        chain: list[Fuse] = []
        node: Fuse | None = self
        while node is not None:
            chain.append(node)
            node = node.parent
        return chain

    @property
    def tripped(self) -> bool:
        """Whether this fuse or one whose budget it shares has tripped."""
        return any(node.trip is not None for node in self._chain())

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
            self._fire(Trip(key, f"{self.name}: {what} {_shown(value)} reached the limit {_shown(limit)}", value, limit))
        elif self.on_warn and key not in self.warned and value >= self.limits.warn_at * limit:
            self.warned.add(key)
            self.on_warn(key, value, limit)

    def _budgets(self, planned_llm: Any = None, planned_tool: bool = False) -> None:
        """``planned_llm`` is the task or thread that is about to call the model."""
        if self.trip is not None:
            self._fire(self.trip)
            return
        lim = self.limits
        model = planned_llm is not None
        self._over("seconds", round(self.elapsed, 3), lim.max_seconds, "running time in seconds", model or planned_tool)
        self._over("input_tokens", self.usage.input_tokens, lim.max_input_tokens, "input tokens", model)
        self._over("output_tokens", self.usage.output_tokens, lim.max_output_tokens, "output tokens", model)
        self._over("total_tokens", self.usage.total_tokens, lim.max_total_tokens, "total tokens", model)
        self._over("cost", round(self.cost, 6), lim.max_cost, "cost", model)
        self._over("steps", self.steps + (self._others(planned_llm) if model else 0), lim.max_steps, "model calls", model)
        started = sum(self._open.values()) if planned_tool else 0
        self._over("tool_calls", self.tool_calls + started, lim.max_tool_calls, "tool calls", planned_tool)

    def _others(self, me: Any) -> int:
        """Model calls that other tasks or threads have started. One task or thread waits for one call at
        a time, so an attempt that failed and is repeated counts once."""
        return sum(1 for other in self._planned if other is not me
                   and (other.is_alive() if isinstance(other, threading.Thread) else not other.done()))

    def check(self) -> None:
        """Check every budget, including running time, on this fuse and its parents."""
        with self._lock:
            for node in self._chain():
                node._budgets()

    # ------------------------------------------------------------------ model calls

    def before_llm(self) -> None:
        """Call before a model call: trips if a budget has no room left for it."""
        self._llm_begins(_caller())

    def _llm_begins(self, caller: Any) -> None:
        with self._lock:
            chain = self._chain()
            for node in chain:
                node._budgets(planned_llm=caller)
            for node in chain:
                node._planned.add(caller)

    def _llm_ended(self, caller: Any = None) -> None:
        with self._lock:
            for node in self._chain():
                node._planned.discard(caller or _caller())

    def record_llm(self, response: Any = None, *, usage: Usage | Mapping[str, Any] | None = None,
                   model: str | None = None) -> Usage:
        """Add one model call. ``response`` may be an SDK response object or its dict."""
        found = usage if isinstance(usage, Usage) else read_usage(usage if usage is not None else response)
        read = found or Usage()
        model = model or read_model(response)
        key = model or "unknown"
        unpriced = False
        with self._lock:
            chain = self._chain()
            self._llm_ended()
            for node in chain:
                node.steps += 1
                node.usage = node.usage + read
                node.unmetered_calls += found is None
                node.per_model[key] = node.per_model.get(key, Usage()) + read
                if node.prices is not None:
                    price = node.prices.find(model)
                    if price is None:
                        unpriced = unpriced or (node.limits.max_cost is not None and key not in node.unpriced_models)
                        node.unpriced_models.add(key)
                    else:
                        node.cost += price.cost(read)
            unmetered = found is None and any(node.unmetered_calls == 1 and node._metered() for node in chain)
            if unmetered:
                warnings.warn("a model call has no usage that can be read, so it does not count toward the token "
                              "and cost budgets; pass usage=", RuntimeWarning, stacklevel=2)
            if unpriced:
                warnings.warn(f"no price for the model {key}, so its calls do not count toward the cost budget",
                              RuntimeWarning, stacklevel=2)
            for node in chain:
                per_call = node.limits.max_input_tokens_per_call
                if per_call is not None and read.input_tokens > per_call:
                    node._fire(Trip("input_tokens_per_call",
                                    f"{node.name}: one call sent {read.input_tokens} input tokens, "
                                    f"over the limit {per_call}", read.input_tokens, per_call))
                node._budgets()
        return read

    def _metered(self) -> bool:
        lim = self.limits
        return any(limit is not None for limit in (lim.max_input_tokens, lim.max_output_tokens, lim.max_total_tokens,
                                                   lim.max_input_tokens_per_call, lim.max_cost))

    # ------------------------------------------------------------------ tool calls

    def _loops(self, name: str, sig: str) -> None:
        lim = self.limits
        planned = [*self.calls, sig]
        if lim.max_identical_calls is not None:
            same = self._seen[sig] + self._open[sig] + 1
            if same > lim.max_identical_calls:
                self._fire(Trip("identical_calls",
                                f"{self.name}: {name} would run a {_ordinal(same)} time with the same arguments",
                                same, lim.max_identical_calls, {"tool": name}))
        if lim.max_cycle_repeats is not None:
            cycle = find_cycle(planned, lim.max_cycle_length, lim.max_cycle_repeats)
            if cycle is not None:
                pattern, count = cycle
                names = [p.rpartition(":")[0] for p in pattern]
                self._fire(Trip("cycle", f"{self.name}: the calls {' -> '.join(names)} repeat {count} times",
                                count, lim.max_cycle_repeats, {"pattern": names}))

    def before_tool(self, name: str, args: Any = None) -> None:
        """Call before running a tool. Trips if the call would exceed a budget or repeat a loop.

        Every call that is let through has to be closed with :meth:`after_tool`: until then it counts as running."""
        sig = signature(name, args)
        with self._lock:
            chain = self._chain()
            for node in chain:
                node._budgets(planned_tool=True)
                if node is self:
                    node._loops(name, sig)
                limit = node.limits.max_calls_per_tool.get(name)
                count = node.per_tool[name] + node._open_tools[name] + 1
                if limit is not None and count > limit:
                    node._fire(Trip("calls_per_tool", f"{node.name}: {name} would run more than {limit} times",
                                    count, limit, {"tool": name}))
            for node in chain:
                node._open[sig] += 1
                node._open_tools[name] += 1

    def _tool_ended(self, name: str, sig: str) -> None:
        with self._lock:
            for node in self._chain():
                for running, key in ((node._open, sig), (node._open_tools, name)):
                    running[key] -= 1
                    if running[key] <= 0:
                        del running[key]

    def after_tool(self, name: str, args: Any = None, result: Any = None,
                   error: BaseException | str | None = None) -> None:
        """Call after a tool ran, with its result or its error."""
        sig = signature(name, args)
        outcome = (sig, _digest({"error": str(error)} if error is not None else result))
        with self._lock:
            chain = self._chain()
            self._tool_ended(name, sig)
            for node in chain:
                node.tool_calls += 1
                node.per_tool[name] += 1
            self.calls.append(sig)
            self._seen[sig] += 1
            lim = self.limits
            self.error_streak = self.error_streak + 1 if error is not None else 0
            self._repeats = self._repeats + 1 if outcome == self._last else 1
            self._last = outcome
            if lim.max_error_streak is not None and self.error_streak >= lim.max_error_streak:
                self._fire(Trip("error_streak", f"{self.name}: {self.error_streak} tool errors in a row",
                                self.error_streak, lim.max_error_streak, {"last_error": str(error)}))
            need = lim.max_no_progress
            if need is not None and self._repeats >= need:
                self._fire(Trip("no_progress",
                                f"{self.name}: {name} returned the same result {self._repeats} times in a row",
                                self._repeats, need, {"tool": name}))
            for node in chain:
                node._budgets()

    def tool(self, func: F | None = None, *, name: str | None = None) -> Any:
        """Decorator that guards a tool function, plain or async, with :meth:`before_tool` and :meth:`after_tool`."""

        def wrap(fn: F) -> F:
            tool_name = name or fn.__name__

            def failed(call_args: Any, error: BaseException) -> None:
                stopped = isinstance(error, FuseTripped) and self.tripped
                if isinstance(error, Exception) and not stopped:
                    self.after_tool(tool_name, call_args, error=error)
                else:  # cancelled, or this fuse is what stopped it
                    self._tool_ended(tool_name, signature(tool_name, call_args))

            async def finish(call_args: Any, running: Awaitable[Any]) -> Any:
                try:
                    result = await running
                except BaseException as error:
                    failed(call_args, error)
                    raise
                self.after_tool(tool_name, call_args, result)
                return result

            def start(*args: Any, **kwargs: Any) -> Any:
                call_args = _arguments(fn, args, kwargs)
                self.before_tool(tool_name, call_args)
                try:
                    result = fn(*args, **kwargs)
                except BaseException as error:
                    failed(call_args, error)
                    raise
                if inspect.isawaitable(result):
                    return finish(call_args, result)
                self.after_tool(tool_name, call_args, result)
                return result

            return _same_kind(fn, start)

        return wrap(func) if func is not None else wrap

    def watch(self, func: F) -> F:
        """Decorator for a function, plain or async, that calls a model: checks the budget first, then records usage."""

        async def finish(running: Awaitable[Any], model: str | None) -> Any:
            try:
                response = await running
            except BaseException:
                self._llm_ended()
                raise
            self.record_llm(response, model=model)
            return response

        def start(*args: Any, **kwargs: Any) -> Any:
            self.before_llm()
            try:
                response = func(*args, **kwargs)
            except BaseException:
                self._llm_ended()
                raise
            if inspect.isawaitable(response):
                return finish(response, kwargs.get("model"))
            self.record_llm(response, model=kwargs.get("model"))
            return response

        return _same_kind(func, start)

    # ------------------------------------------------------------------ reporting

    def remaining(self) -> dict[str, float]:
        """What is left of each budget: of this fuse, or of one it shares when less is left there."""
        left: dict[str, float] = {}
        with self._lock:
            for node in self._chain():
                for key, value in node._own_remaining().items():
                    left[key] = min(value, left.get(key, value))
        order = ("total_tokens", "input_tokens", "output_tokens", "cost", "seconds", "steps", "tool_calls")
        return {key: left[key] for key in order if key in left}

    def _own_remaining(self) -> dict[str, float]:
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
        with self._lock:
            trip = next((node.trip for node in self._chain() if node.trip is not None), None)
            return {
                "name": self.name,
                "tripped": trip is not None,
                "trip": asdict(trip) if trip else None,
                "elapsed_seconds": round(self.elapsed, 3),
                "usage": {**asdict(self.usage), "total_tokens": self.usage.total_tokens},
                "cost": round(self.cost, 6),
                "unpriced_models": sorted(self.unpriced_models),
                "unmetered_calls": self.unmetered_calls,
                "steps": self.steps,
                "tool_calls": self.tool_calls,
                "per_tool": dict(self.per_tool),
                "per_model": {k: {**asdict(v), "total_tokens": v.total_tokens} for k, v in self.per_model.items()},
                "warnings": sorted(self.warned),
            }
