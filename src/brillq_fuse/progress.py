"""When a call is the same as another, and which calls bring a run forward."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import itertools
import json
import re
import types
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .fuse import Ticket

MOST_OBJECTS = 10_000  # read from the arguments or the result of one call; more would slow the agent down
NUMBERED = 5  # so many times max_no_progress for calls that differ in nothing but numbers
# Pages, counters and times, and the random ids that are written in hexadecimal digits.
NUMBER = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|[0-9a-f]{8,}|[0-9]+", re.IGNORECASE)
CONFIRMATION = re.compile(r"(?!.*\b(?:no|not|nothing|never|already|failed)\b)(?:[a-z']+ ){0,5}(?:ok|okay|done|true|success|successful|successfully|"
                          r"added|created|deleted|inserted|removed|saved|sent|stored|updated|uploaded|written)|none|null|")
_LETTERS = str.maketrans("0123456789abcdef", "ghijklmnopqrstuv")
_unread = itertools.count()


def signature(name: str, args: Any) -> str:
    """Identifies a call. Arguments given as JSON text count the same as the object they describe."""
    return signatures(name, args)[0]


def signatures(name: str, args: Any) -> tuple[str, str]:
    """What identifies a call, and what it has in common with the calls that differ from it only in numbers."""
    if isinstance(args, str) and args.lstrip()[:1] in ("{", "["):
        with contextlib.suppress(ValueError):
            args = json.loads(args)
    try:
        text = _canonical(args)
    except Exception:  # whatever an object of the caller does when it is read, it must not stop the tool
        unread = f"{name}:{_unlike_any()}"
        return unread, unread
    return f"{name}:{_hash(text)}", f"{name}:{_hash(NUMBER.sub('#', text))}"


def digest(value: Any) -> str:
    """The same for equal contents, whatever becomes of the value later."""
    try:
        return _hash(_canonical(value))
    except Exception:
        return _unlike_any()


def _unlike_any() -> str:
    """For what cannot be read: another one every time, so that it never looks repeated."""
    return f"unread {next(_unread)}"


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _canonical(value: Any, left: Iterator[int] | None = None) -> str:
    left = iter(range(MOST_OBJECTS)) if left is None else left
    next(left)  # an error when there are too many objects, as in plain

    def plain(item: Any) -> Any:
        """What JSON cannot write, as something that it can. An object counts by its type and by what it holds, read in
        the way :mod:`copy` reads it, never by its address."""
        next(left)
        if isinstance(item, (set, frozenset)):
            return sorted(_canonical(each, left) for each in item)
        if isinstance(item, (bytes, bytearray, memoryview)):  # in letters, so that two files never differ only in numbers
            return [type(item).__name__, hashlib.sha256(item).hexdigest().translate(_LETTERS)]
        if isinstance(item, Mapping):
            return pairs(dict(item))
        if isinstance(item, type) or (isinstance(item, types.FunctionType) and "<" not in item.__qualname__):
            return [item.__module__, item.__qualname__]
        parts = item.__reduce_ex__(4)
        return parts if isinstance(parts, str) else pairs([list(part) if isinstance(part, Iterator) else part for part in parts])

    def pairs(item: Any) -> Any:
        """Dicts as sorted pairs, because JSON takes only some kinds of keys."""
        if isinstance(item, dict):
            return {"pairs": sorted([_canonical(key, left), pairs(each)] for key, each in item.items())}
        return [pairs(each) for each in item] if isinstance(item, (list, tuple)) else item

    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=plain)
    except TypeError:
        return json.dumps(pairs(value), ensure_ascii=False, default=plain)


def arguments(func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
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
    if next(iter(parameters.parameters), None) == "self":  # the object of a method is the same whatever it holds by now
        named["self"] = id(named["self"])
    return named


def confirms(result: Any) -> bool:
    """Whether a result says no more than that the call was made: nothing, ``True``, "ok", "Email sent.",
    ``{"success": true}``."""
    if isinstance(result, dict):
        return bool(result) and all(map(confirms, result.values()))
    if isinstance(result, str) and len(result) < 100:
        if result.lstrip()[:1] == "{":
            with contextlib.suppress(ValueError):
                return confirms(json.loads(result))
        return CONFIRMATION.fullmatch(result.strip(" .!\t\r\n").lower()) is not None
    return result is None or result is True


class Progress:
    """What the calls of one fuse have brought, and how many in a row have brought nothing that it had not seen."""

    def __init__(self) -> None:
        self.seen: dict[str, int] = {}  # the calls, and the calls with their results, and since when
        self.answers: dict[str, tuple[str, int]] = {}  # the last result of calls that differ only in numbers, and since when
        self.others: set[str] = set()  # what the children have brought
        self.repeats: Counter[str] = Counter()
        self.stale: list[str] = []  # the tools of the last calls, as far back as they brought nothing new
        self.looks = 0  # how often the most repeated one of them has come again
        self.numbered: list[str] = []  # the same, as far back as nothing but numbers was new

    def learn(self, call: Ticket, result: Any, answer: str, ended: int, *, own: bool, may_repeat: bool) -> None:
        """Adds what a call has brought. What a child brings (``own`` is False) is progress for its team too. What it
        repeats is a matter for its own fuse, because several agents may have to read the same file."""
        pair = f"{call.signature}={answer}"
        if not own:
            if pair not in self.seen and pair not in self.others:
                self._go_on()
            self.others.add(pair)
            return
        last, since = self.answers.get(call.shape, ("", 0))
        if pair in self.seen:
            if self.seen[pair] < call.began and not may_repeat:  # calls made at the same time do not repeat each other
                self.repeats[pair] += 1
                self.looks = max(self.looks, self.repeats[pair])
                self.stale.append(call.name)
        elif call.signature in self.seen or last != answer:  # another result of this call, or a call with other words
            self._go_on()
        elif not may_repeat:
            self.stale, self.looks = [], 0
            if since < call.began and not confirms(result):
                self.numbered.append(call.name)
        self.seen.setdefault(call.signature, ended)
        self.seen.setdefault(pair, ended)
        if last != answer:
            self.answers[call.shape] = answer, ended

    def _go_on(self) -> None:
        self.stale, self.numbered, self.looks = [], [], 0

    def stuck(self, limit: int) -> tuple[list[str], int, str] | None:
        """The calls in a row that brought nothing, if they are too many, with their limit and what is wrong with them.
        A second look at anything is allowed: one of the calls has to come for the third time."""
        if len(self.stale) >= limit and self.looks >= min(2, limit):
            return self.stale, limit, "brought nothing new"
        if len(self.numbered) >= NUMBERED * limit:
            return self.numbered, NUMBERED * limit, "brought the same and differed only in numbers"
        return None
