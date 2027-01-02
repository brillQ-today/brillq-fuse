"""The breaker: budgets, loop detection and the trip."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import fnmatch
import functools
import inspect
import itertools
import json
import math
import numbers
import threading
import time
import warnings
import weakref
from collections import Counter
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Generator, Mapping
from dataclasses import asdict, dataclass, field, fields
from decimal import Decimal
from typing import Any, TypeVar, cast

from ._console import clip, one_line
from .progress import Progress, arguments, digest, signatures
from .usage import Usage, read_model, read_usage

F = TypeVar("F", bound=Callable[..., Any])


def _plain(value: object, whole: bool = False, least: float = 0) -> float | None:
    """The value as a plain number if it can be a limit or a price, otherwise None: a number of any kind, such as one of
    numpy, whole if asked for, finite and not below the least one. ``True`` is no number here."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral if whole else (numbers.Real, Decimal)):
        return None
    number = int(value) if isinstance(value, numbers.Integral) else float(value)
    return number if number >= least and (isinstance(number, int) or math.isfinite(number)) else None


def _told(value: object) -> str:
    """A value that cannot be right, for the line that says so."""
    return clip(one_line(repr(value)), 60)


@dataclass(frozen=True)
class Limits:
    """Budgets and loop rules for one run. ``None`` switches a rule off.

    A budget of 0 lets no call of its kind begin. ``max_no_progress`` is the number of calls in a row that bring nothing
    the run has not seen, and ``max_error_streak`` the number of calls in a row that fail, both 1 or more. The calls of the
    tools in ``may_repeat``, such as one that waits for a job, count toward neither of them. A limit that cannot be one
    is a ``ValueError`` here, not at the first call.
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

    def __post_init__(self) -> None:
        kinds = ((("max_input_tokens", "max_output_tokens", "max_total_tokens", "max_steps", "max_tool_calls",
                   "max_input_tokens_per_call"), "a whole number from 0 on", True, 0),
                 (("max_cost", "max_seconds"), "a number from 0 on", False, 0),
                 (("max_no_progress", "max_error_streak"), "a whole number from 1 on", True, 1))
        plain: dict[str, Any] = {}
        for names, what, whole, least in kinds:
            for name in names:
                value = getattr(self, name)
                plain[name] = _plain(value, whole, least)
                if value is not None and plain[name] is None:
                    raise ValueError(f"{name} must be {what}, or None for no limit, not {_told(value)}")
        per_tool, may_repeat = self.max_calls_per_tool, self.may_repeat
        most = {tool: _plain(number, True) for tool, number in per_tool.items()} if isinstance(per_tool, Mapping) else None
        if most is None or None in most.values() or not all(isinstance(tool, str) for tool in most):
            raise ValueError(f"max_calls_per_tool must give each tool a whole number from 0 on, like {{'search': 3}}, not {_told(per_tool)}")
        if not isinstance(may_repeat, str) and not (isinstance(may_repeat, Collection) and all(isinstance(tool, str) for tool in may_repeat)):
            raise ValueError(f"may_repeat must be the names of tools, like ('get_job_status',), not {_told(may_repeat)}")
        share = _plain(self.warn_at)
        if share is None or share > 1:
            raise ValueError(f"warn_at must be a share of a budget from 0 to 1, like 0.8, not {_told(self.warn_at)}")
        for name, value in {**plain, "max_calls_per_tool": most, "warn_at": share}.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class Price:
    """Price per one million tokens, in the currency of your price list: numbers from 0 on. Cached input and cache
    writes cost what other input costs, unless they have a price of their own."""

    input: float
    output: float
    cached_input: float | None = None
    cache_write: float | None = None

    def __post_init__(self) -> None:
        for name, value in [*vars(self).items()]:
            number = _plain(value)
            if number is None and (value is not None or name in ("input", "output")):
                raise ValueError(f"{name} must be a number from 0 on, not {_told(value)}")
            object.__setattr__(self, name, number)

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
    provider's price list. The longest matching pattern wins. A table that cannot be read as prices is a
    ``ValueError`` that names the pattern and the field.
    """

    def __init__(self, table: Mapping[str, Any] | None = None) -> None:
        if table is not None and not isinstance(table, Mapping):
            raise ValueError(f'prices must be a table like {{"model or pattern": [input, output]}}, not {type(table).__name__}')
        self.table: dict[str, Price] = {}
        for pattern, value in (table or {}).items():
            self.table[pattern] = value if isinstance(value, Price) and isinstance(pattern, str) else _price(pattern, value)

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
    """Raised when a budget is used up or a loop is detected.

    ``ran`` says whether the call that raises it has run, at least in part: ``False`` for a call that was refused
    before it began, ``True`` for the call whose end trips the fuse, and for a function that was stopped in the
    middle because a call inside it was refused."""

    def __init__(self, trip: Trip, ran: bool = False) -> None:
        super().__init__(trip.message)
        self.trip, self.ran = trip, ran


def _quoted(name: object) -> str:
    """A name from input in quotes and on one line."""
    return clip(one_line(json.dumps(name, ensure_ascii=False, default=str)))


def _price(pattern: object, value: Any) -> Price:
    """The price that a table gives for a pattern: two to four numbers in the order of :class:`Price`, or a table with
    its names."""
    names = [each.name for each in fields(Price)]
    where = f"the price of {_quoted(pattern)}"
    if not isinstance(pattern, str):
        raise ValueError(f"{where} must stand under the name of a model or a pattern like \"gpt-5*\"")
    if isinstance(value, Mapping):
        given = dict(value)
    elif isinstance(value, (list, tuple)) and 2 <= len(value) <= len(names):
        given = dict(zip(names, value))
    else:
        raise ValueError(f"{where} must be [input, output], with cached_input and cache_write after them if they have "
                         "prices of their own, or a table with these names")
    unknown, missing = [name for name in given if name not in names], [name for name in names[:2] if name not in given]
    if unknown or missing:
        raise ValueError(f"{where} has {'the unknown' if unknown else 'no'} field {_quoted((unknown or missing)[0])}; "
                         f"a price has {', '.join(names[:2])} and, if they have prices of their own, {' and '.join(names[2:])}")
    try:
        return Price(**given)
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from None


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
    fuses: list[Fuse]  # all that count it
    began: int  # its place in the order of all that the team does
    caller: weakref.ref[Any]  # the task or the thread that waits for it


_inside: contextvars.ContextVar[_Running | None] = contextvars.ContextVar("brillq_fuse_inside", default=None)


@dataclass(eq=False)
class _Running:
    """A guarded function. The first model call that begins inside a watched function is taken to be the call that this
    function watches: the function has passed its place on. At its end it adds only an answer that nobody has counted,
    because it may have asked the model itself as well."""

    call: Ticket
    active: bool = False  # while its own lines run or wait, not when it has ended or when it has given an item
    passed_on: bool = False
    counted: list[Usage] = field(default_factory=list)  # the usage of each answer that came while it ran
    around: _Running | None = field(default_factory=lambda: _inside.get())  # the guarded function that called it

    def knows(self, answer: Usage) -> bool:
        """Whether the answer is one of those that were counted, or all of them together."""
        return answer in [*self.counted, *itertools.accumulate(self.counted)]


@contextlib.contextmanager
def _within(running: _Running) -> Generator[None]:
    """While a guarded function runs, the calls that begin in its task or thread can see that they are inside it."""
    token, running.active = _inside.set(running), True
    try:
        yield
    finally:
        running.active = False
        with contextlib.suppress(ValueError):  # a coroutine that nobody awaits any more is closed from another context
            _inside.reset(token)


class _Stream:
    """A generator that passes everything on and keeps a digest of what has come by. It runs only from item to item."""

    def __init__(self, source: Generator[Any, Any, Any], running: _Running) -> None:
        self.source, self.running = source, running
        self.digest: str | None = None

    def _step(self, step: Callable[..., Any], *values: Any) -> Any:
        with _within(self.running):
            item = step(*values)
        self.digest = digest([self.digest, item])
        return item

    def __iter__(self) -> _Stream:
        return self

    def __next__(self) -> Any:
        return self._step(next, self.source)

    def send(self, value: Any) -> Any:
        return self._step(self.source.send, value)

    def throw(self, *error: Any) -> Any:
        return self._step(self.source.throw, *error)

    def close(self) -> None:
        with _within(self.running):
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

    A fuse may be used from several threads and asyncio tasks. A call counts from
    the moment it is let through, whatever becomes of it: calls made at the same
    time cannot pass a limit together, and a call that fails, times out, is
    cancelled or never ends cannot pass it either. What it used and what it
    brought are known when it ends.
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
        self.unmetered_calls = 0  # model calls whose usage is not known: none that can be read, no answer, or none yet
        self.steps = 0  # model calls that began
        self.tool_calls = 0  # tool calls that began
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
        self._unread = False  # whether an answer without usage has come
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
            trip.message = one_line(trip.message)  # it holds names that the program or the model gave
            self.trip, self._tripped_at = trip, next(self._moments)
            for node in self._chain()[1:]:
                node.tripped_children.append(self.name)
            if self.on_trip:
                self.on_trip(trip)

    def _stop(self, call: Ticket | None = None, ended: int = 0) -> None:
        """Raises if the fuse has tripped and stops runs. At the end of a call only for a trip that this end caused, or
        after which the call began: what was under way at the trip gives its result to the program."""
        at = self._tripped_at
        if self.trip is not None and at is not None and self.raise_on_trip and not (call is not None and call.began < at < ended):
            raise FuseTripped(self.trip, ran=call is not None)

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
        self._over("steps", self.steps, lim.max_steps, "model calls", model)
        self._over("tool_calls", self.tool_calls, lim.max_tool_calls, "tool calls", planned)
        if tool is not None and (limit := lim.max_calls_per_tool.get(tool)) is not None and self.per_tool[tool] >= limit:
            self._fire(Trip("calls_per_tool", f"{self.name}: {tool} would run more than {'once' if limit == 1 else f'{limit} times'}",
                            self.per_tool[tool] + 1, limit, {"tool": tool}))

    def _begin(self, tool: str | None = None, keys: tuple[str, str] = ("", ""), *, ran: bool = False) -> Ticket:
        """Opens a call of a tool, or of the model, in every fuse that counts it, unless one of them has no room for it.
        It counts from here on, whatever becomes of it. A call that is known only from its end has ``ran`` and cannot be
        refused.

        One model call is one step: the first one inside a watched function is the one that this function watches, and
        takes its place. It is checked like any other, because a budget may be used up since the function began. It
        counts for the fuses of all watched functions that it passes through."""
        with self._lock:
            around, place = self._around() if tool is None else [], None
            if around and not around[0].passed_on:
                around[0].passed_on, place = True, around[0].call
                self._close(place)
                self._count(place, -1)
            fuses = [*dict.fromkeys([*self._chain(), *(node for function in around for node in function.call.fuses)])]
            for node in () if ran else fuses:
                node._budgets(model=tool is None, tool=tool)
                if node.trip is not None and node.raise_on_trip:
                    for each in fuses:
                        each.refused_calls += 1
                    raise FuseTripped(node.trip)
            began = place.began if place is not None and ran else next(self._moments)
            call = Ticket(tool or "", *keys, self, fuses, began, weakref.ref(_caller()))
            for node in fuses:
                node._open.add(call)
            self._count(call)
            return call

    def _around(self) -> list[_Running]:
        """The watched functions of this team that this task or thread is inside, the inner one first. A tool is a
        border: a model call inside it is none of the function that uses the tool."""
        found, each = [], _inside.get()
        while each is not None and not each.call.signature:
            if each.active and each.call.fuse._lock is self._lock:  # a task may outlive the function that started it
                found.append(each)
            each = each.around
        return found

    def _count(self, call: Ticket, many: int = 1) -> None:
        """Counts a call that begins: a tool call, or a step whose usage is not known yet."""
        late = self._late(call)
        for node in call.fuses:
            if call.signature:
                node.tool_calls += many
                node.per_tool[call.name] += many
            else:
                node.steps += many
                node.unmetered_calls += many
            node._after_trip["tool_calls" if call.signature else "model_calls"] += many * late

    def _close(self, call: Ticket) -> None:
        with self._lock:
            for node in call.fuses:
                node._open.discard(call)
                node._announced.pop(call, None)

    def _late(self, call: Ticket) -> bool:
        """Whether the call began after a trip, so that a fuse that stops would have refused it."""
        return any(node._tripped_at is not None and node._tripped_at < call.began for node in call.fuses)

    def check(self) -> None:
        """Check every budget, including running time, on this fuse and its parents."""
        with self._lock:
            for node in self._chain():
                node._budgets()
                node._stop()

    # ------------------------------------------------------------------ model calls

    def before_llm(self) -> None:
        """Call before a model call: trips if a budget has no room left for it. A call that is let through counts from
        here on, also if it fails or no answer comes: as a step, and as a call without usage until :meth:`record_llm`
        brings it."""
        with self._lock:
            self._announced[self._begin()] = None

    def record_llm(self, response: Any = None, *, usage: Usage | Mapping[str, Any] | None = None,
                   model: str | None = None) -> Usage:
        """Add the answer of a model call: its usage and its cost. ``response`` may be an SDK response object or its
        dict. Without :meth:`before_llm` the call is known, and counts as a step, only from here on."""
        return self._record(None, response, usage, model)

    def _record(self, call: Ticket | None, response: Any, usage: Usage | Mapping[str, Any] | None, model: str | None) -> Usage:
        found = usage if isinstance(usage, Usage) else read_usage(usage if usage is not None else response)
        read = found or Usage()
        model = model or read_model(response)
        key = model or "unknown"
        unpriced = False
        with self._lock:
            if call is None:
                call = self._asked()
            elif call not in call.fuse._open:  # closed before: a call ends once
                return read
            self._close(call)
            for function in self._around() if found is not None else ():
                function.counted.append(read)
            late, now = self._late(call), next(self._moments)
            for node in call.fuses:
                node.usage = node.usage + read
                node.unmetered_calls -= found is not None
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
                    for what, amount in (("total_tokens", read.total_tokens), ("cost", cost)):
                        node._after_trip[what] += amount
            unmetered = found is None and any(node._metered() and not node._unread for node in call.fuses)
            for node in call.fuses:
                node._unread = node._unread or found is None
            if unmetered:
                warnings.warn("a model call has no usage that can be read, so it does not count toward the token "
                              "and cost budgets; pass usage=", RuntimeWarning, stacklevel=3)
            if unpriced:
                warnings.warn(f"no price for the model {one_line(key)}, so its calls do not count toward the cost budget",
                              RuntimeWarning, stacklevel=3)
            for node in call.fuses:
                per_call = node.limits.max_input_tokens_per_call
                if per_call is not None and read.input_tokens > per_call:
                    node._fire(Trip("input_tokens_per_call",
                                    f"{node.name}: one call sent {read.input_tokens} input tokens, "
                                    f"over the limit {per_call}", read.input_tokens, per_call))
                node._budgets()
            for node in call.fuses:
                node._stop(call, now)
        return read

    def _asked(self) -> Ticket:
        """The model call that ends: the last one that this task or thread announced, or else that another one did,
        because a framework may report the end of a call from another thread than its beginning. Without any, the call
        is known only from its end."""
        me = _caller()
        calls = [call for call in self._announced if not call.signature]
        return max(calls, key=lambda call: (call.caller() is me, call.began)) if calls else self._begin(ran=True)

    def _metered(self) -> bool:
        lim = self.limits
        return any(limit is not None for limit in (lim.max_input_tokens, lim.max_output_tokens, lim.max_total_tokens,
                                                   lim.max_input_tokens_per_call, lim.max_cost))

    # ------------------------------------------------------------------ tool calls

    def before_tool(self, name: str, args: Any = None) -> Ticket:
        """Call before running a tool. Trips if the call would exceed a budget.

        A call that is let through counts from here on. Give its end to :meth:`after_tool`, also if it is an error:
        the loop rules look at results and failures."""
        keys = signatures(name, args)
        with self._lock:
            call = self._begin(name, keys)
            self._announced[call] = None
        return call

    def after_tool(self, name: str | Ticket, args: Any = None, result: Any = None,
                   error: BaseException | str | None = None) -> None:
        """Call after a tool ran, with its result or its error. Trips if the calls bring nothing new.

        Give the ticket that :meth:`before_tool` gave, as ``after_tool(ticket, result=...)``, or the name and the
        arguments again. With the ticket it does not matter whether the tool has changed its arguments. Without
        :meth:`before_tool` the call is known, and counts, only from here on. A tool that timed out, was cancelled
        (``CancelledError``) or was stopped in the middle by a fuse has failed like any other. Only the answer differs:
        an error that is no :class:`Exception`, such as ``CancelledError`` or ``KeyboardInterrupt``, is never replaced
        by :class:`FuseTripped`. If such a call trips the fuse, the next call is refused."""
        if isinstance(name, Ticket) and args is not None:
            raise TypeError("after_tool takes a ticket without arguments: after_tool(ticket, result=...)")
        fuse, keys = (name.fuse, ("", "")) if isinstance(name, Ticket) else (self, signatures(name, args))
        answer = digest(result) if error is None else ""
        with fuse._lock:
            call = name if isinstance(name, Ticket) else self._running(name, keys)
            if call is name and call not in fuse._open:  # closed before
                return
            fuse._close(call)
            now = next(fuse._moments)
            exempt = any(call.name in node._may_repeat for node in call.fuses)
            for node in call.fuses:
                limit = node.limits.max_no_progress
                if error is None and limit is not None and node.trip is None:
                    node._progress.learn(call, result, answer, now, own=node is fuse, may_repeat=exempt)
                    if stuck := node._progress.stuck(limit):
                        names, limit, what = stuck
                        node._fire(Trip("no_progress", f"{node.name}: {counted(len(names), 'call')} in a row {what}: {_listed(dict.fromkeys(names))}",
                                        len(names), limit, {"calls": names}))
            if not exempt:
                fuse._count_errors(call, error, now)
            for node in call.fuses:
                node._budgets()
            if isinstance(error, BaseException) and not isinstance(error, Exception):
                return  # the task was cancelled or the program is ending: that has to go on
            for node in call.fuses:
                node._stop(call, now)

    def _running(self, name: str, keys: tuple[str, str]) -> Ticket:
        """The announced call that ends: the one with these arguments or, since a tool may change them, another one of
        this tool, rather by this task or thread, rather the oldest. Without any, the call is known only from its end."""
        me = _caller()
        calls = [call for call in self._announced if call.signature and call.name == name]
        found = min(calls, key=lambda call: (call.signature != keys[0], call.caller() is not me), default=None)
        return found or self._begin(name, keys, ran=True)

    def _count_errors(self, call: Ticket, error: BaseException | str | None, now: int) -> None:
        if error is None:
            self.error_streak = 0
            return
        if call.began > self._failed_at:  # calls that fail at the same time are one failure, not a row of attempts
            self.error_streak, self._failed_at = self.error_streak + 1, now
        need = self.limits.max_error_streak
        if need is not None and self.error_streak >= need:
            self._fire(Trip("error_streak", f"{self.name}: {counted(self.error_streak, 'tool error')} in a row",
                            self.error_streak, need, {"last_error": _text(error)}))

    @contextlib.contextmanager
    def _closing(self, running: _Running) -> Generator[None]:
        """For a call that comes to no result. It stays counted, and a tool call has failed."""
        try:
            yield
        except BaseException as error:
            if isinstance(error, FuseTripped):
                error.ran = True
            if running.call.signature:
                self.after_tool(running.call, error=error)
            elif not running.passed_on:
                self._close(running.call)
            raise

    def _guarded(self, func: Callable[..., Any], begin: Callable[[Any, Any], _Running],
                 end: Callable[[_Running, Any, Any], object]) -> Any:
        """``func``, plain or async, between ``begin`` and ``end``."""

        async def finish(running: _Running, waiting: Awaitable[Any], kwargs: Any) -> Any:
            with self._closing(running), _within(running):
                result = await waiting
            end(running, result, kwargs)
            return result

        def start(*args: Any, **kwargs: Any) -> Any:
            running = begin(args, kwargs)
            with self._closing(running), _within(running):
                result = func(*args, **kwargs)
            if inspect.isawaitable(result):
                return finish(running, result, kwargs)
            if not running.passed_on and (inspect.isgenerator(result) or inspect.isasyncgen(result)):
                return self._streamed(lambda: result, lambda *_: running, end, inspect.isasyncgen(result))()
            end(running, result, kwargs)
            return result

        async def later(*args: Any, **kwargs: Any) -> Any:
            return await start(*args, **kwargs)

        return functools.wraps(func)(later if inspect.iscoroutinefunction(func) else start)

    def _streamed(self, func: Callable[..., Any], begin: Callable[[Any, Any], _Running],
                  end: Callable[[_Running, Any, Any], object], later: bool) -> Any:
        """The same for a generator, plain or async: the call ends with the last item, or when the caller has enough. Its
        result is all that it has given."""

        def enough(running: _Running, given: str | None) -> None:
            with contextlib.suppress(FuseTripped):  # nobody can catch it here; the next call is refused
                end(running, given, {})

        def items(*args: Any, **kwargs: Any) -> Generator[Any, Any, Any]:
            running = begin(args, kwargs)
            with self._closing(running):
                stream = _Stream(func(*args, **kwargs), running)
                try:
                    result = yield from stream
                except GeneratorExit:
                    enough(running, stream.digest)
                    raise
            end(running, result if stream.digest is None else [stream.digest, result], kwargs)
            return result

        async def later_items(*args: Any, **kwargs: Any) -> AsyncGenerator[Any, Any]:
            running, seen = begin(args, kwargs), None
            with self._closing(running):
                source = func(*args, **kwargs)
                step = source.asend(None)
                while True:
                    try:
                        with _within(running):
                            item = await step
                    except StopAsyncIteration:
                        break
                    seen = digest([seen, item])
                    try:
                        step = source.asend((yield item))
                    except GeneratorExit:
                        with _within(running):
                            await source.aclose()
                        enough(running, seen)
                        raise
                    except BaseException as error:
                        step = source.athrow(error)
            end(running, seen, kwargs)

        return functools.wraps(func)(later_items if later else items)

    def tool(self, func: F | None = None, *, name: str | None = None) -> Any:
        """Decorator that guards a tool function with :meth:`before_tool` and :meth:`after_tool`: plain, async, or a
        generator, which begins with its first item and ends when it is used up or closed. The call counts however the
        function ends: with a result, an error, a timeout or a cancelled task."""

        def wrap(fn: F) -> F:
            tool_name = name or fn.__name__

            def begin(args: Any, kwargs: Any) -> _Running:
                return _Running(self._begin(tool_name, signatures(tool_name, arguments(fn, args, kwargs))))

            def end(running: _Running, result: Any, kwargs: Any) -> None:
                self.after_tool(running.call, result=result)

            if inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn):
                return cast(F, self._streamed(fn, begin, end, inspect.isasyncgenfunction(fn)))
            return cast(F, self._guarded(fn, begin, end))

        return wrap(func) if func is not None else wrap

    def watch(self, func: F) -> F:
        """Decorator for a function, plain or async, that calls a model once: checks the budget first and counts the
        call, then records the usage of what the function returns. A call that fails or is cancelled stays counted. A
        stream has its usage at its end: give it to :meth:`record_llm` inside the function.

        Watched functions of a team may call each other, as a wrapper with retries does. One model call is one step,
        however many of them it passes through, and it counts for the fuse of each of them: the first call that begins
        inside a watched function is the one that this function watches, every further one is a step of its own. Each
        is checked when it begins. What the function returns then counts only if it has a usage that none of them had.
        This holds within a thread and the asyncio tasks that it starts, and not for calls inside a tool, which are
        calls of that tool."""

        def end(running: _Running, response: Any, kwargs: Any) -> None:
            if not running.passed_on:
                self._record(running.call, response, None, kwargs.get("model"))
            elif (answer := read_usage(response)) is not None and not running.knows(answer):
                self._record(None, response, answer, kwargs.get("model"))

        return cast(F, self._guarded(func, lambda args, kwargs: _Running(self._begin()), end))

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

        ``steps`` are the model calls that began and ``tool_calls`` the tool calls that began, however they ended.
        ``unmetered_calls`` are the steps whose usage is not known: no usage that can be read, no answer (an error, a
        timeout, a cancelled task), or none yet. ``after_trip`` is what calls have spent that began after the trip,
        measured: it grows if the fuse only watches (``raise_on_trip=False``) and the run goes on. ``refused_calls``
        counts the calls that asked and were turned away."""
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
