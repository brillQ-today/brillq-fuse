"""What counts as progress: legitimate runs go on, and runs that stand still are stopped at a known call."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import decimal
import enum
import functools
import pathlib
import threading
import uuid
from collections import OrderedDict, deque
from itertools import count, islice
from types import MappingProxyType

import pytest
from runs import CALLS, LEGITIMATE, LOOPS, WAITING, Array, Order, Query

from brillq_fuse import Fuse, FuseTripped, Limits, signature
from brillq_fuse.progress import confirms, digest, signatures


def until_it_trips(fuse, calls):
    """How many calls ended, and why it was the last one."""
    number = 0
    for number, (tool, args, result) in enumerate(calls, 1):
        try:
            call = fuse.before_tool(tool, args)
            if isinstance(result, Exception):
                fuse.after_tool(call, error=result)
            else:
                fuse.after_tool(call, result=result)
        except FuseTripped as stop:
            return number, stop.trip
    return number, None


@pytest.mark.parametrize("name", LEGITIMATE)
def test_fifty_five_legitimate_calls_pass(name):
    fuse = Fuse(Limits(may_repeat=(WAITING,)))
    assert until_it_trips(fuse, islice(LEGITIMATE[name], CALLS)) == (CALLS, None)
    assert fuse.tool_calls == CALLS


@pytest.mark.parametrize("name", LOOPS)
def test_a_loop_is_stopped_at_a_known_call(name):
    calls, last = LOOPS[name]
    ended, trip = until_it_trips(Fuse(Limits(may_repeat=(WAITING,))), islice(calls, 300))
    assert ended == last and trip.reason in ("no_progress", "error_streak")


def test_there_are_at_least_as_many_loops_as_legitimate_calls_in_a_run():
    assert len(LOOPS) >= CALLS


@pytest.mark.parametrize("limit, last", [(1, 2), (2, 3), (3, 4), (10, 11), (None, 40)])
def test_the_limit_is_the_number_of_calls_that_bring_nothing(limit, last):
    fuse = Fuse(Limits(max_no_progress=limit))
    ended, trip = until_it_trips(fuse, [("status", {}, "pending")] * 40)
    assert ended == last and (trip is None) == (limit is None)


def test_what_the_trip_says():
    fuse = Fuse()
    _, trip = until_it_trips(fuse, [("mcp:open", {}, 1), ("mcp:close", {}, 2)] * 9)
    assert trip.message == "run: 4 calls in a row brought nothing new: mcp:open, mcp:close"
    assert (trip.value, trip.limit, trip.detail) == (4, 4, {"calls": ["mcp:open", "mcp:close"] * 2})
    _, trip = until_it_trips(Fuse(), [(f"tool{number}", {}, 1) for number in range(7)] * 9)
    assert trip.message.endswith("8 calls in a row brought nothing new: tool0, tool1, tool2, tool3, tool4 and 2 more")
    _, trip = until_it_trips(Fuse(name="ann"), (("page", {"number": number}, []) for number in count()))
    assert trip.message == "ann: 20 calls in a row brought the same and differed only in numbers: page"
    assert (trip.value, trip.limit) == (20, 20)


# The same call -------------------------------------------------------------------------------------------

class Colour(enum.Enum):
    RED = 1
    BLUE = 2


class Slots:
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a


class Strange:
    """Fails whenever somebody looks at it, but not when it is copied."""

    def __init__(self, a):
        self.a = a

    def __eq__(self, other):
        raise RuntimeError

    __str__ = __repr__ = __bool__ = __hash__ = __eq__


MADE = {
    "text": "a", "json text": '{"a": [1, 2]}', "bytes": b"a", "bytearray": bytearray(b"a"), "view": memoryview(b"a"), "float": 1.5,
    "tuple": (1, (2, 3)), "set of tuples": {(1, 2), (3, 4)}, "frozenset": frozenset("abc"), "keys of other kinds": {(1, 2): "a", None: "b", 3: {(4,): 5}},
    "numbers as keys": {1: "a", 2: "b"}, "mapping": MappingProxyType({"a": {1}}), "ordered": OrderedDict(b=1, a=2), "deque": deque([1, {2}]),
    "date": datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc), "decimal": decimal.Decimal("1.10"), "uuid": uuid.UUID(int=7),
    "path": pathlib.PurePosixPath("/a"), "enum": Colour.RED, "class": Order, "function": until_it_trips, "dataclass": Order(7, ["pen"]),
    "slots": Slots([1]), "array": Array(1, 2), "query": Query("a"), "strange": Strange({"a": {1}}), "partial": functools.partial(print, 1),
}
OTHERS = {
    "text": "b", "json text": '{"a": [1, 3]}', "bytes": b"b", "bytearray": bytearray(b"b"), "view": memoryview(b"b"), "float": 2.5,
    "tuple": (1, (2, 4)), "set of tuples": {(1, 2), (3, 5)}, "frozenset": frozenset("abd"), "keys of other kinds": {(1, 2): "a", None: "b", 3: {(4,): 6}},
    "numbers as keys": {1: "a", 2: "c"}, "mapping": MappingProxyType({"a": {2}}), "ordered": OrderedDict(b=1, a=3), "deque": deque([1, {3}]),
    "date": datetime.datetime(2026, 1, 2, tzinfo=datetime.timezone.utc), "decimal": decimal.Decimal("1.11"), "uuid": uuid.UUID(int=8),
    "path": pathlib.PurePosixPath("/b"), "enum": Colour.BLUE, "class": Query, "function": confirms, "dataclass": Order(7, ["ink"]),
    "slots": Slots([2]), "array": Array(1, 3), "query": Query("b"), "strange": Strange({"a": {2}}), "partial": functools.partial(print, 2),
}


@pytest.mark.parametrize("kind", MADE)
def test_objects_count_by_what_they_hold(kind):
    import copy

    value, twin, other = MADE[kind], copy.deepcopy(MADE[kind]) if kind not in ("view", "mapping") else type(MADE[kind])(
        b"a" if kind == "view" else {"a": {1}}), OTHERS[kind]
    assert digest(value) == digest(twin) != digest(other)
    assert signature("t", {"x": value}) == signature("t", {"x": twin}) != signature("t", {"x": other})


def circular():
    found = []
    found.append(found)
    return found


@pytest.mark.parametrize("make", [threading.Lock, lambda: (n for n in "a"), lambda: (lambda: 1), circular, lambda: 10**5000,
                                  lambda: functools.reduce(lambda inner, _: [inner], range(100_000), []), lambda: [Query("a")] * 10_001,
                                  lambda: set(range(10_001)), lambda: {(number,): 1 for number in range(10_001)}])
def test_what_cannot_be_read_never_looks_repeated(make):
    value = make()
    assert digest(value) != digest(value)
    first, second = signatures("t", {"x": value}), signatures("t", {"x": value})
    assert first[0] != second[0] and first[1] != second[1]
    assert until_it_trips(Fuse(), [("t", {"x": value}, "same")] * 9) == (9, None)
    assert until_it_trips(Fuse(), [("t", {}, value)] * 9) == (9, None)


def test_what_else_makes_two_calls_the_same():
    assert signature("t", '{"b": 1, "a": 2}') == signature("t", {"a": 2, "b": 1})
    assert signature("t", "{not json") != signature("t", "{not json}")
    assert signature("t", {"q": "\ud83d"}) == signature("t", {"q": "\ud83d"}) != signature("t", {"q": "\ud83e"})
    assert signature("t", {"s": {"a", "b", "c"}}) == signature("t", {"s": {"c", "b", "a"}})
    assert signature("t", {1: "a", "b": 2}) != signature("t", {1: "a", "b": 3})
    assert signature("a", {}) != signature("b", {})
    fuse = Fuse(Limits(max_no_progress=1))

    @fuse.tool(name="find")
    def search(query, limit=10, **options):
        return query

    search("cats")
    search("cats", lang="pl")
    with pytest.raises(FuseTripped):
        search(query="cats", limit=10)
    with pytest.raises(TypeError):
        Fuse().tool(search.__wrapped__)()


def test_the_method_of_an_object_is_the_same_call_whatever_the_object_holds():
    fuse = Fuse(Limits(max_no_progress=2))

    class Shop:
        def __init__(self):
            self.calls = 0

        @fuse.tool
        def status(self, order):
            self.calls += 1
            return "pending"

    shop, other = Shop(), Shop()
    shop.status(7)
    other.status(7)
    shop.status(7)
    with pytest.raises(FuseTripped):
        shop.status(7)
    assert (shop.calls, other.calls) == (3, 1)


@pytest.mark.parametrize("one, other", [
    ("page 7", "page 12"), ("2026-01-01T10:00:00Z", "2026-02-11T09:30:12Z"), (1.5, 20.25), (uuid.UUID(int=10**30), uuid.UUID(int=10**37)),
    ("3f2b8c1e9d4a", "DEADBEEF0001"), ({"a": [{"b": 1}]}, {"a": [{"b": 2}]}), (Order(1), Order(2)), ("żółw 1", "żółw 2")])
def test_calls_that_differ_only_in_numbers(one, other):
    assert signatures("t", one)[1] == signatures("t", other)[1] and signature("t", one) != signature("t", other)


@pytest.mark.parametrize("one, other", [
    ("cats", "dogs"), ("żółw", "łoś"), ("東京", "大阪"), ("page 7", "sheet 7"), ([1], [1, 2]), (b"one", b"two"), ("facade", "decade"), (1, "1")])
def test_calls_that_differ_in_more_than_numbers(one, other):
    assert signatures("t", one)[1] != signatures("t", other)[1]


@pytest.mark.parametrize("result", [None, True, "", "ok", "OK.", "Done!", "null", "none", "success", "Email sent.", "The file has been saved.",
                                    "File written successfully", "row inserted", {"success": True}, {"status": "ok", "error": None}, '{"ok": true}',
                                    '{"message": "Order created"}', "Deleted 1 row.", "5 rows updated", "1 row affected", "Rows affected: 12",
                                    "sent to the printer", "Saved to /tmp/out.txt", " Saved! ", 1, 204, 299, "204", {"rows_affected": 1}, {"status": 204},
                                    '{"deleted": 3}', {"result": {"ok": True, "message": "Inserted 3 records into orders"}},
                                    "Query OK, 1 row affected (0.01 sec)", "Query OK, 2 rows affected (0.00 sec)", "UPDATE 1", "INSERT 0 1", "DELETE 20",
                                    "204 No Content", "HTTP/1.1 204 No Content", "201 Created", "Marked as read", "Order cancelled",
                                    "Wrote 120 bytes to a.txt", "Saved at 10:00", "Saved version 1.0", {"success": True, "errors": []},
                                    {"deleted": 1, "failed": 0, "error": False, "warnings": None}, {"ok": True, "error": "None"}, '{"ok": true, "error": ""}'])
def test_a_plain_confirmation(result):
    assert confirms(result)
    assert until_it_trips(Fuse(), (("write", {"row": number}, result) for number in range(60))) == (60, None)
    assert until_it_trips(Fuse(), [("write", {"row": 1}, result)] * 60)[0] == 5  # the same write is no progress


@pytest.mark.parametrize("result", [False, 0, [], {}, "pending", "no results", "not sent", "nothing was saved", "already done", "failed: not found", "never created",
                                    "ok " * 60, "none found", {"ok": True, "rows": 0}, '{"rows": []}', '{"ok": tr', ["ok"], '["ok"]', "{saved}", "[]", "{}",
                                    "0 rows updated", "Deleted 0 rows.", "rows updated: 0", "zero rows deleted", "none deleted", "already deleted",
                                    "couldn't be saved", "couldn\u2019t be saved", "cannot be sent", "unable to send", "write failed", "save failure",
                                    "error: it was saved twice", "saved: false", "unsuccessful", "3 errors, 0 saved", {"success": True, "items": []},
                                    "Query OK, 0 rows affected (0.00 sec)", "UPDATE 0", "INSERT 0 0", "No Content", "saved before, unchanged",
                                    {"success": True, "errors": ["a"]}, {"failed": 3}, {"saved": 2, "errors": 1}, {"ok": True, "error": "denied"},
                                    300, 404, "404", "0", 1000, -1, "-1", 1.0, "1.5", 10**30, b"ok", ("ok",), "available"])
def test_an_answer_that_says_something(result):
    assert not confirms(result)
    assert until_it_trips(Fuse(), (("find", {"row": number}, result) for number in range(60)))[0] == 21


# Around the rule -----------------------------------------------------------------------------------------

def test_another_result_of_the_same_call_is_progress():
    calls = [("status", {}, "pending")] * 4 + [("status", {}, "running")] + [("status", {}, "pending")] * 9
    assert until_it_trips(Fuse(), calls)[0] == 5 + 4  # "pending" is known, so it does not begin anew


def test_calls_made_at_the_same_time_do_not_repeat_each_other():
    fuse, ended = Fuse(), 0
    while not fuse.tripped:  # the second look at the same thing, in every round by ten agents at once
        for call in [fuse.before_tool("read", {"path": "plan.md"}) for _ in range(10)]:
            with contextlib.suppress(FuseTripped):
                ended += not fuse.tripped
                fuse.after_tool(call, result="the plan")
    assert ended == 10 + 4 and fuse.tool_calls == 20  # in the first round nobody could know it, in the second everybody did
    numbered = Fuse()
    for call in [numbered.before_tool("page", {"number": number}) for number in range(60)]:
        numbered.after_tool(call, result=[])
    assert not numbered.tripped
    failing = Fuse()
    for call in [failing.before_tool("page", {"number": number}) for number in range(60)]:
        failing.after_tool(call, error="503")
    assert failing.error_streak == 1 and not failing.tripped  # one outage, not sixty attempts


def test_a_success_ends_a_row_of_errors():
    fuse = Fuse(Limits(max_error_streak=3))
    calls = [("fetch", {}, TimeoutError())] * 2 + [("fetch", {}, "page 1")] + [("fetch", {}, TimeoutError())] * 9
    assert until_it_trips(fuse, calls)[0] == 6
    assert fuse.trip.message == "run: 3 tool errors in a row" and fuse.trip.detail == {"last_error": ""}
    assert until_it_trips(Fuse(Limits(max_error_streak=None)), [("fetch", {}, TimeoutError())] * 60) == (60, None)


def test_an_error_that_cannot_be_written_as_text():
    class Odd(Exception):
        def __str__(self):
            raise RuntimeError

    fuse = Fuse(Limits(max_error_streak=1))
    assert until_it_trips(fuse, [("t", {}, Odd())])[1].detail == {"last_error": "Odd"}


@pytest.mark.parametrize("may_repeat", ["wait", ["wait"], {"wait", "other"}])
def test_a_tool_that_may_repeat_itself(may_repeat):
    waiting = ("wait", {"job": 7}, "still running")
    fuse = Fuse(Limits(may_repeat=may_repeat, max_tool_calls=90))
    assert until_it_trips(fuse, [waiting] * 200)[1].reason == "tool_calls" and fuse.tool_calls == 90  # budgets hold it
    status = ("status", {}, "pending")
    assert until_it_trips(Fuse(Limits(may_repeat=may_repeat)), [status, waiting, waiting] * 50)[0] == 3 * 4 + 1  # the others are watched
    failing = ("wait", {"job": 7}, TimeoutError())
    assert until_it_trips(Fuse(Limits(may_repeat=may_repeat)), [failing, ("get", {}, OSError())] * 50)[0] == 10
    pages = (("wait", {"job": number}, "still running") for number in count())
    assert until_it_trips(Fuse(Limits(may_repeat=may_repeat)), islice(pages, 60)) == (60, None)
    done = [status] * 4 + [("wait", {"job": 7}, "done")] + [status] * 9
    assert until_it_trips(Fuse(Limits(may_repeat=may_repeat)), done)[0] == 5 + 4  # what it brings is progress for all


def test_the_result_counts_as_it_was_when_the_call_ended():
    fuse, log = Fuse(), []

    @fuse.tool
    def history():
        log.append("entry")
        return log  # the same list every time, one entry longer

    for _ in range(CALLS):
        history()
    assert not fuse.tripped

    @fuse.tool
    def status():
        return dataclasses.replace(Order(7))

    for _ in range(4):
        status().lines.append("changed by the caller")
    with pytest.raises(FuseTripped):
        status()


# Teams ---------------------------------------------------------------------------------------------------

def team_calls(script, limits=None):
    """Runs (who, tool, args, result); who is "" for the team itself. Returns the name of the fuse that trips, and after how many calls."""
    team = Fuse(limits)
    fuses = {"": team, "a": team.child("a"), "b": team.child("b")}
    for number, (who, *call) in enumerate(script, 1):
        _, trip = until_it_trips(fuses[who], [call])
        if trip:
            return trip.message.partition(":")[0], number
    return None


READ = ("read", {"path": "plan.md"}, "the plan")


def test_sub_agents_may_read_the_same_file():
    team = Fuse()
    for number in range(60):
        assert until_it_trips(team.child(str(number)), [READ] * 2) == (2, None)
    assert team.tool_calls == 120 and not team.tripped


def test_each_sub_agent_is_stopped_by_its_own_fuse():
    asking = [("a", "ask_b", {}, "ask the other"), ("b", "ask_a", {}, "ask the other")]
    assert team_calls(asking * 20) == ("run/a", 9)  # each of them calls for the fifth time
    assert team_calls([("a", *READ)] * 20) == ("run/a", 5)


def test_what_a_sub_agent_brings_is_progress_for_the_team():
    status = ("", "status", {}, "pending")
    assert team_calls([status] * 20) == ("run", 5)
    found = [[status, ("a", "search", {"query": word}, word)] for word in "abcdefghijklmnopqrstuvwxyz"]
    assert team_calls([call for pair in found for call in pair]) is None
    repeats = [[status, ("b", *READ), ("a", *READ)] for _ in range(20)]
    assert team_calls([call for triple in repeats for call in triple]) == ("run", 13)  # the same file again brings the team nothing
    first = [("a", *READ), ("", *READ), ("", *READ), ("", *READ), ("", *READ), ("", *READ)]
    assert team_calls(first) == ("run", 6)  # what only a sub-agent has read is no repeat for the team itself


def test_a_tool_that_may_repeat_itself_holds_for_the_whole_team():
    team = Fuse(Limits(may_repeat=("wait",)))
    assert until_it_trips(team.child("a"), [("wait", {}, "still running")] * 60) == (60, None)
    team = Fuse()
    assert until_it_trips(team.child("a", Limits(may_repeat=("wait",))), [("wait", {}, "still running")] * 60) == (60, None)
