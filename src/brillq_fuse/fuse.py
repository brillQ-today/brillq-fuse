"""The breaker: budgets, loop detection and the trip."""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import functools
import inspect
import itertools
import json
import threading
import time
import warnings
import weakref
from collections import Counter
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Generator, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, TypeVar, cast

from .progress import Progress, arguments, digest, signatures
from .usage import Usage, read_model, read_usage

F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class Limits:
    """Budgets and loop rules for one run. ``None`` switches a rule off.

    ``max_no_progress`` is the number of calls in a row that bring nothing the run has not seen, and
    ``max_error_streak`` the number of calls in a row that fail. Both leave the tools in ``may_repeat`` alone,
    such as one that waits for a job.
    """

    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None
    max_cost: float | None = None
    max_seconds: float | None = None
    max_steps: int | None = None
    max_tool_calls: int | None = None
    max_calls_per_tool: Mapping[str, int] = field(default_factory=dict)
    max_input_tokens_per_call: int | None = None
    max_no_progress: int | None = 4
    max_error_streak: int | None = 5
    may_repeat: Collection[str] = ()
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


def counted(number: object, word: str) -> str:
    """``1 row`` or ``2 rows``. The number may be written already, like ``1,234``."""
    return f"{number} {word}{'s' * (str(number) != '1')}"


def _shown(value: float) -> str:
    return str(value) if isinstance(value, int) else f"{value:g}"


def _listed(names: Collection[str]) -> str:
    more = len(names) - 5
    return ", ".join([*names][:5]) + (f" and {more} more" if more > 0 else "")


def _text(error: BaseException | str) -> str:
    try:
        return str(error)
    except Exception:
        return type(error).__name__


def _caller() -> asyncio.Task[Any] | threading.Thread:
    """The asyncio task or the thread that is running."""
    try:
        return asyncio.current_task() or threading.current_thread()
    except RuntimeError:
        return threading.current_thread()


@dataclass(eq=False)
class Ticket:
    """A call that has begun. :meth:`Fuse.before_tool` gives it, :meth:`Fuse.after_tool` takes it when the call ends."""

    name: str  # the tool
    signature: str  # of the arguments before the tool runs, because a tool may change them; empty for a model call
    shape: str  # the same for calls that differ only in numbers
    fuse: Fuse
    began: int  # its place in the order of all that the team does
    caller: weakref.ref[Any]  # the task or the thread that waits for it

    def who(self) -> Any:
        """The task or the thread that waits for the call, as long as it runs."""
        caller = self.caller()
        runs = caller is not None and (caller.is_alive() if isinstance(caller, threading.Thread) else not caller.done())
        return caller if runs else None


class _Stream:
    """A generator that passes everything on and keeps a digest of what has come by."""

    def __init__(self, source: Generator[Any, Any, Any]) -> None:
        self.source = source
        self.digest: str | None = None

    def _noted(self, item: Any) -> Any:
        self.digest = digest([self.digest, item])
        return item

    def __iter__(self) -> _Stream:
        return self

    def __next__(self) -> Any:
        return self._noted(next(self.source))

    def send(self, value: Any) -> Any:
        return self._noted(self.source.send(value))

    def throw(self, *error: Any) -> Any:
        return self._noted(self.source.throw(*error))

    def close(self) -> None:
        self.source.close()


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
    the same time cannot pass a limit together. However a call ends, it does
    not stay open.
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
        self.refused_calls = 0  # calls that asked and did not begin, because a fuse had tripped or tripped on them
        self.per_tool: Counter[str] = Counter()
        self.per_model: dict[str, Usage] = {}
        self.error_streak = 0
        self.trip: Trip | None = None
        self.tripped_children: list[str] = []
        self.warned: set[str] = set()
        self._tripped_at: int | None = None
        self._after_trip: dict[str, float] = {"model_calls": 0, "tool_calls": 0, "total_tokens": 0, "cost": 0.0}
        self._may_repeat = {self.limits.may_repeat} if isinstance(self.limits.may_repeat, str) else set(self.limits.may_repeat)
        # Calls that have begun and not ended, here and in the children. A call that is given up goes with its ticket,
        # unless the caller does not hold it, as after before_tool and before_llm: those are announced and wait for their end.
        self._open: weakref.WeakSet[Ticket] = weakref.WeakSet()
        self._announced: dict[Ticket, None] = {}
        self._progress = Progress()
        self._failed_at = -1
        # One lock and one order of events for a whole team: a call is checked against every budget and counted in one step.
        self._lock: threading.RLock = parent._lock if parent is not None else threading.RLock()
        self._moments: itertools.count[int] = parent._moments if parent is not None else itertools.count()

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
        """Records the first trip. It is raised later, when the call is booked in every fuse that it counts for."""
        if self.trip is None:
            self.trip, self._tripped_at = trip, next(self._moments)
            for node in self._chain()[1:]:
                node.tripped_children.append(self.name)
            if self.on_trip:
                self.on_trip(trip)

    def _stop(self) -> None:
        if self.trip is not None and self.raise_on_trip:
            raise FuseTripped(self.trip)

    def _over(self, key: str, value: float, limit: float | None, what: str, planned: bool) -> None:
        if limit is None:
            return
        if value > limit or (planned and value >= limit):
            self._fire(Trip(key, f"{self.name}: {what} {_shown(value)} reached the limit {_shown(limit)}", value, limit))
        elif self.on_warn and key not in self.warned and value >= self.limits.warn_at * limit:
            self.warned.add(key)
            self.on_warn(key, value, limit)

    def _budgets(self, *, model: bool = False, tool: str | None = None) -> None:
        """Trips if a budget is used up, or has no room for a call that is about to begin: of the model or of ``tool``."""
        if self.trip is not None:
            return
        lim = self.limits
        planned = tool is not None
        self._over("seconds", round(self.elapsed, 3), lim.max_seconds, "running time in seconds", model or planned)
        self._over("input_tokens", self.usage.input_tokens, lim.max_input_tokens, "input tokens", model)
        self._over("output_tokens", self.usage.output_tokens, lim.max_output_tokens, "output tokens", model)
        self._over("total_tokens", self.usage.total_tokens, lim.max_total_tokens, "total tokens", model)
        self._over("cost", round(self.cost, 6), lim.max_cost, "cost", model)
        self._over("steps", self.steps + (sum(not call.signature for call in self._open) if model else 0), lim.max_steps, "model calls", model)
        running = Counter(call.name for call in self._open if call.signature) if planned else Counter()
        self._over("tool_calls", self.tool_calls + running.total(), lim.max_tool_calls, "tool calls", planned)
        if tool is not None and (limit := lim.max_calls_per_tool.get(tool)) is not None:
            count = self.per_tool[tool] + running[tool] + 1
            if count > limit:
                self._fire(Trip("calls_per_tool", f"{self.name}: {tool} would run more than {'once' if limit == 1 else f'{limit} times'}", count, limit, {"tool": tool}))

    def _ticket(self, name: str, keys: tuple[str, str], caller: Any) -> Ticket:
        return Ticket(name, *keys, self, next(self._moments), weakref.ref(caller))

    def _begin(self, tool: str | None = None, keys: tuple[str, str] = ("", "")) -> Ticket:
        """Opens a call of a tool, or of the model, in every fuse of the chain, unless one of them has no room for it."""
        me = _caller()
        with self._lock:
            chain = self._chain()
            if tool is None:  # a task or thread waits for one answer at a time: what it announced before came to nothing
                for call in [call for call in chain[-1]._open if not call.signature and call in call.fuse._announced and call.who() in (None, me)]:
                    call.fuse._close(call)
            for node in chain:
                node._budgets(model=tool is None, tool=tool)
                if node.trip is not None and node.raise_on_trip:
                    for each in chain:
                        each.refused_calls += 1
                    raise FuseTripped(node.trip)
            call = self._ticket(tool or "", keys, me)
            for node in chain:
                node._open.add(call)
        return call

    def _close(self, call: Ticket) -> None:
        with self._lock:
            self._announced.pop(call, None)
            for node in self._chain():
                node._open.discard(call)

    def _late(self, call: Ticket) -> bool:
        """Whether the call began after a trip, so that a fuse that stops would have refused it."""
        return any(node._tripped_at is not None and node._tripped_at < call.began for node in call.fuse._chain())

    def check(self) -> None:
        """Check every budget, including running time, on this fuse and its parents."""
        with self._lock:
            for node in self._chain():
                node._budgets()
                node._stop()

    # ------------------------------------------------------------------ model calls

    def before_llm(self) -> None:
        """Call before a model call: trips if a budget has no room left for it."""
        with self._lock:
            self._announced[self._begin()] = None

    def record_llm(self, response: Any = None, *, usage: Usage | Mapping[str, Any] | None = None,
                   model: str | None = None) -> Usage:
        """Add one model call. ``response`` may be an SDK response object or its dict."""
        return self._record(None, response, usage, model)

    def _record(self, call: Ticket | None, response: Any, usage: Usage | Mapping[str, Any] | None, model: str | None) -> Usage:
        found = usage if isinstance(usage, Usage) else read_usage(usage if usage is not None else response)
        read = found or Usage()
        model = model or read_model(response)
        key = model or "unknown"
        unpriced = False
        with self._lock:
            call = call or self._asked()
            self._close(call)
            chain, late = self._chain(), self._late(call)
            for node in chain:
                node.steps += 1
                node.usage = node.usage + read
                node.unmetered_calls += found is None
                node.per_model[key] = node.per_model.get(key, Usage()) + read
                cost = 0.0
                if node.prices is not None:
                    price = node.prices.find(model)
                    if price is None:
                        unpriced = unpriced or (node.limits.max_cost is not None and key not in node.unpriced_models)
                        node.unpriced_models.add(key)
                    else:
                        cost = price.cost(read)
                node.cost += cost
                if late:
                    for what, amount in (("model_calls", 1), ("total_tokens", read.total_tokens), ("cost", cost)):
                        node._after_trip[what] += amount
            unmetered = found is None and any(node.unmetered_calls == 1 and node._metered() for node in chain)
            if unmetered:
                warnings.warn("a model call has no usage that can be read, so it does not count toward the token "
                              "and cost budgets; pass usage=", RuntimeWarning, stacklevel=3)
            if unpriced:
                warnings.warn(f"no price for the model {key}, so its calls do not count toward the cost budget",
                              RuntimeWarning, stacklevel=3)
            for node in chain:
                per_call = node.limits.max_input_tokens_per_call
                if per_call is not None and read.input_tokens > per_call:
                    node._fire(Trip("input_tokens_per_call",
                                    f"{node.name}: one call sent {read.input_tokens} input tokens, "
                                    f"over the limit {per_call}", read.input_tokens, per_call))
                node._budgets()
            for node in chain:
                node._stop()
        return read

    def _asked(self) -> Ticket:
        """The model call that ends, rather one of this task or thread, rather the oldest: a framework may report the end
        of a call from another thread than its beginning. Without any, the call is known only from its end."""
        me = _caller()
        calls = [call for call in self._announced if not call.signature]
        found = min(calls, key=lambda call: call.caller() is not me, default=None)
        return found or self._ticket("", ("", ""), me)

    def _metered(self) -> bool:
        lim = self.limits
        return any(limit is not None for limit in (lim.max_input_tokens, lim.max_output_tokens, lim.max_total_tokens,
                                                   lim.max_input_tokens_per_call, lim.max_cost))

    # ------------------------------------------------------------------ tool calls

    def before_tool(self, name: str, args: Any = None) -> Ticket:
        """Call before running a tool. Trips if the call would exceed a budget.

        Every call that is let through has to be closed with :meth:`after_tool`: until then it counts as running."""
        keys = signatures(name, args)
        with self._lock:
            call = self._begin(name, keys)
            self._announced[call] = None
        return call

    def after_tool(self, name: str | Ticket, args: Any = None, result: Any = None,
                   error: BaseException | str | None = None) -> None:
        """Call after a tool ran, with its result or its error. Trips if the calls bring nothing new.

        Give the ticket that :meth:`before_tool` gave, as ``after_tool(ticket, result=...)``, or the name and the
        arguments again. With the ticket it does not matter whether the tool has changed its arguments. An error that is
        no :class:`Exception`, such as ``CancelledError``, gives the place of the call back and does not count."""
        if isinstance(name, Ticket) and args is not None:
            raise TypeError("after_tool takes a ticket without arguments: after_tool(ticket, result=...)")
        fuse, keys = (name.fuse, ("", "")) if isinstance(name, Ticket) else (self, signatures(name, args))
        answer = digest(result) if error is None else ""
        with fuse._lock:
            call = name if isinstance(name, Ticket) else self._running(name, keys)
            if call is name and call not in fuse._open:  # closed before
                return
            fuse._close(call)
            stopped = isinstance(error, FuseTripped) and fuse.tripped  # by this fuse itself, in the middle of the tool
            if stopped or (isinstance(error, BaseException) and not isinstance(error, Exception)):
                return
            chain, late, now = fuse._chain(), fuse._late(call), next(fuse._moments)
            for node in chain:
                node.tool_calls += 1
                node.per_tool[call.name] += 1
                node._after_trip["tool_calls"] += late
            exempt = any(call.name in node._may_repeat for node in chain)
            for node in chain:
                limit = node.limits.max_no_progress
                if error is None and limit is not None and node.trip is None:
                    node._progress.learn(call, result, answer, now, own=node is fuse, may_repeat=exempt)
                    if stuck := node._progress.stuck(limit):
                        names, limit, what = stuck
                        node._fire(Trip("no_progress", f"{node.name}: {counted(len(names), 'call')} in a row {what}: {_listed(dict.fromkeys(names))}",
                                        len(names), limit, {"calls": names}))
            if not exempt:
                fuse._count_errors(call, error, now)
            for node in chain:
                node._budgets()
            for node in chain:
                node._stop()

    def _running(self, name: str, keys: tuple[str, str]) -> Ticket:
        """The announced call that ends: the one with these arguments or, since a tool may change them, another one of
        this tool, rather by this task or thread, rather the oldest. Without any, the call is known only from its end."""
        me = _caller()
        calls = [call for call in self._announced if call.signature and call.name == name]
        found = min(calls, key=lambda call: (call.signature != keys[0], call.caller() is not me), default=None)
        return found or self._ticket(name, keys, me)

    def _count_errors(self, call: Ticket, error: BaseException | str | None, now: int) -> None:
        if error is None:
            self.error_streak = 0
            return
        if call.began > self._failed_at:  # calls that fail at the same time are one failure, not a row of attempts
            self.error_streak, self._failed_at = self.error_streak + 1, now
        need = self.limits.max_error_streak
        if need is not None and self.error_streak >= need:
            self._fire(Trip("error_streak", f"{self.name}: {self.error_streak} tool errors in a row",
                            self.error_streak, need, {"last_error": _text(error)}))

    @contextlib.contextmanager
    def _closing(self, call: Ticket) -> Generator[None]:
        """For a call that comes to no result."""
        try:
            yield
        except BaseException as error:
            if call.signature:
                self.after_tool(call, error=error)
            else:
                self._close(call)
            raise

    def _guarded(self, func: Callable[..., Any], begin: Callable[[Any, Any], Ticket], end: Callable[[Ticket, Any, Any], object]) -> Any:
        """``func``, plain or async, between ``begin`` and ``end``."""

        async def finish(call: Ticket, running: Awaitable[Any], kwargs: Any) -> Any:
            with self._closing(call):
                result = await running
            end(call, result, kwargs)
            return result

        def start(*args: Any, **kwargs: Any) -> Any:
            call = begin(args, kwargs)
            with self._closing(call):
                result = func(*args, **kwargs)
            if inspect.isawaitable(result):
                return finish(call, result, kwargs)
            if inspect.isgenerator(result) or inspect.isasyncgen(result):
                return self._streamed(lambda: result, lambda *_: call, end, inspect.isasyncgen(result))()
            end(call, result, kwargs)
            return result

        async def later(*args: Any, **kwargs: Any) -> Any:
            return await start(*args, **kwargs)

        return functools.wraps(func)(later if inspect.iscoroutinefunction(func) else start)

    def _streamed(self, func: Callable[..., Any], begin: Callable[[Any, Any], Ticket], end: Callable[[Ticket, Any, Any], object],
                  later: bool) -> Any:
        """The same for a generator, plain or async: the call ends with the last item, or when the caller has enough. Its
        result is all that it has given."""

        def enough(call: Ticket, given: str | None) -> None:
            with contextlib.suppress(FuseTripped):  # nobody can catch it here; the next call is refused
                end(call, given, {})

        def items(*args: Any, **kwargs: Any) -> Generator[Any, Any, Any]:
            call = begin(args, kwargs)
            with self._closing(call):
                stream = _Stream(func(*args, **kwargs))
                try:
                    result = yield from stream
                except GeneratorExit:
                    enough(call, stream.digest)
                    raise
            end(call, result if stream.digest is None else [stream.digest, result], kwargs)
            return result

        async def later_items(*args: Any, **kwargs: Any) -> AsyncGenerator[Any, Any]:
            call, seen = begin(args, kwargs), None
            with self._closing(call):
                source = func(*args, **kwargs)
                step = source.asend(None)
                while True:
                    try:
                        item = await step
                    except StopAsyncIteration:
                        break
                    seen = digest([seen, item])
                    try:
                        step = source.asend((yield item))
                    except GeneratorExit:
                        await source.aclose()
                        enough(call, seen)
                        raise
                    except BaseException as error:
                        step = source.athrow(error)
            end(call, seen, kwargs)

        return functools.wraps(func)(later_items if later else items)

    def tool(self, func: F | None = None, *, name: str | None = None) -> Any:
        """Decorator that guards a tool function with :meth:`before_tool` and :meth:`after_tool`: plain, async, or a
        generator, which counts from its first item until it is used up or closed."""

        def wrap(fn: F) -> F:
            tool_name = name or fn.__name__

            def begin(args: Any, kwargs: Any) -> Ticket:
                return self._begin(tool_name, signatures(tool_name, arguments(fn, args, kwargs)))

            def end(call: Ticket, result: Any, kwargs: Any) -> None:
                self.after_tool(call, result=result)

            if inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn):
                return cast(F, self._streamed(fn, begin, end, inspect.isasyncgenfunction(fn)))
            return cast(F, self._guarded(fn, begin, end))

        return wrap(func) if func is not None else wrap

    def watch(self, func: F) -> F:
        """Decorator for a function, plain or async, that calls a model: checks the budget first, then records usage."""
        return cast(F, self._guarded(func, lambda args, kwargs: self._begin(),
                                     lambda call, response, kwargs: self._record(call, response, None, kwargs.get("model"))))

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
        words = {"total_tokens": "token", "input_tokens": "input token", "output_tokens": "output token",
                 "seconds": "second", "steps": "model call", "tool_calls": "tool call"}
        parts = [f"{value:,.2f} in cost" if key == "cost" else counted(f"{value:,.0f}", words[key]) for key, value in self.remaining().items()]
        if not parts:
            return "No budget limits are set for this task."
        return "Remaining budget for this task: " + ", ".join(parts) + ". Plan to finish within it."

    def report(self) -> dict[str, Any]:
        """What was spent, the trip, and what came of it.

        ``after_trip`` is what calls have spent that began after the trip, measured: it grows if the fuse only watches
        (``raise_on_trip=False``) and the run goes on. ``refused_calls`` counts the calls that asked and were turned away."""
        with self._lock:
            trip = next((node.trip for node in self._chain() if node.trip is not None), None)
            return {
                "name": self.name,
                "parent": self.parent.name if self.parent is not None else None,
                "raise_on_trip": self.raise_on_trip,
                "tripped": trip is not None,
                "trip": asdict(trip) if trip else None,
                "tripped_children": list(self.tripped_children),
                "after_trip": {**self._after_trip, "cost": round(self._after_trip["cost"], 6)},
                "refused_calls": self.refused_calls,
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
