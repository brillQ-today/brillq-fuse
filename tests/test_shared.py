"""Teams that share limits: whichever fuse trips, and whenever, every fuse counts what a log of the calls says."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import random
import sys
import threading
from collections import Counter

import pytest
from test_endings import in_virtual_time

from brillq_fuse import Fuse, FuseTripped, Limits, Usage

PRICES = {"m": (1_000_000.0, 1_000_000.0)}  # one token costs one


class Log:
    """Every call as it was. What the fuses have to say about them is counted again from the beginning each time."""

    def __init__(self, fuses):
        self.fuses, self.calls, self.refused = fuses, [], []
        self.trips = {}  # the fuse and the reason
        self.inside = Counter()  # model calls inside watched functions
        self.moments = itertools.count()

    def below(self, fuse, calls):
        """Those that count for this fuse: made with it or with one of its children, or through a function of theirs."""
        return [call for call in calls if fuse in call["fuses"]]

    def spent(self, fuse, late=(True, False)):
        """A call counts from its beginning, its tokens when it has ended, in whatever way."""
        calls = [call for call in self.below(fuse, self.calls) if call["late"] in late]
        tokens = sum(call["tokens"] for call in calls)
        return {"model_calls": sum(call["tool"] is None for call in calls), "tool_calls": sum(call["tool"] is not None for call in calls),
                "total_tokens": tokens, "cost": tokens}

    def errors(self, fuse):
        """Calls in a row that failed. The ones that were under way when another one failed do not add to the row."""
        row, failed_at = 0, -1
        for call in sorted((call for call in self.calls if call["fuse"] is fuse and call["tool"] and call["state"] == "ended"), key=lambda call: call["ended"]):
            if not call["error"]:
                row = 0
            elif call["began"] > failed_at:
                row, failed_at = row + 1, call["ended"]
        return row

    def look(self, fuse, asks="nobody"):
        """Trips the fuse if it is over a limit, or has no room for a call: of the model (None) or of a tool."""
        limits, spent = fuse.limits, self.spent(fuse)
        model, tool = asks is None, asks in ("a", "b")
        for reason, value, limit, needs_room in [
                ("total_tokens", spent["total_tokens"], limits.max_total_tokens, model), ("cost", spent["cost"], limits.max_cost, model),
                ("steps", spent["model_calls"], limits.max_steps, model), ("tool_calls", spent["tool_calls"], limits.max_tool_calls, tool),
                ("calls_per_tool", sum(call["tool"] == asks for call in self.below(fuse, self.calls)), limits.max_calls_per_tool.get(asks), tool)]:
            if limit is not None and (value > limit or (needs_room and value >= limit)):
                self.trips.setdefault(fuse, reason)

    def begin(self, fuse, tool, around=(), ran=False):
        """The call, or None if it is refused. ``around`` are the functions that it is inside. The first model call
        inside a watched function is the call of that function, and it counts for the fuses of all of them."""
        functions, place = [*itertools.takewhile(lambda each: each["tool"] is None, around)] if tool is None else [], None
        if functions and not functions[0]["passed on"]:
            functions[0]["passed on"], place = True, functions[0]["call"]
            self.inside["the call of a function"] += 1
            self.calls.remove(place)
        fuses = {*chain(fuse), *(node for function in functions for node in function["call"]["fuses"])}
        self.inside["through two agents"] += len(fuses) > len(chain(fuse))
        for node in () if ran else sorted(fuses, key=lambda node: (node not in chain(fuse), -len(chain(node)))):
            self.look(node, tool)
            if node in self.trips and node.raise_on_trip:
                self.refused.append({"fuses": fuses})
                self.inside["refused inside a function"] += place is not None
                return None
        call = {"fuse": fuse, "fuses": fuses, "tool": tool, "state": "running", "tokens": 0, "late": any(node in self.trips for node in fuses),
                "began": place["began"] if place and ran else next(self.moments)}
        self.calls.append(call)
        return call

    def end(self, call, error, tokens, around=()):
        """Books the end of a call, and lets every watched function around it know what it used."""
        call.update(state="ended", ended=next(self.moments), error=error, tokens=tokens)
        if call["tool"] is None and not error:
            for function in itertools.takewhile(lambda each: each["tool"] is None, around):
                function["counted"].append(tokens)

    def judge(self, call, ran=False):
        """After a call: which fuses trip, and whether one of them says so. A trip that came while the call was under
        way is not told to it."""
        before = set() if ran else set(self.trips)
        for node in call["fuses"]:  # the loop rules have tests of their own; here it matters what happens after a trip
            if node.trip is not None and node.trip.reason == "no_progress":
                self.trips.setdefault(node, "no_progress")
        limit = call["fuse"].limits.max_error_streak
        if call["tool"] and call["error"] and limit is not None and self.errors(call["fuse"]) >= limit:
            self.trips.setdefault(call["fuse"], "error_streak")
        for node in call["fuses"]:
            self.look(node)
        return any(node in self.trips and node not in before and node.raise_on_trip for node in call["fuses"])

    def compare(self):
        for fuse in self.fuses:
            report, spent = fuse.report(), self.spent(fuse)
            assert (report["steps"], report["tool_calls"]) == (spent["model_calls"], spent["tool_calls"])
            assert (report["usage"]["total_tokens"], report["cost"]) == (spent["total_tokens"], spent["cost"])
            assert report["unmetered_calls"] == sum(call["tool"] is None and not call["tokens"] for call in self.below(fuse, self.calls))
            assert report["after_trip"] == self.spent(fuse, late=(True,))
            assert report["refused_calls"] == len(self.below(fuse, self.refused))
            assert report["per_tool"] == Counter(call["tool"] for call in self.below(fuse, self.calls) if call["tool"])
            assert Counter(call.name or None for call in fuse._open) == Counter(
                call["tool"] for call in self.below(fuse, self.calls) if call["state"] == "running")
            assert (fuse.trip and fuse.trip.reason) == self.trips.get(fuse) and fuse.tripped == any(node in self.trips for node in chain(fuse))
            assert sorted(fuse.tripped_children) == sorted(node.name for node in self.trips if fuse in chain(node)[1:])


def chain(fuse):
    return [fuse, *chain(fuse.parent)] if fuse else []


def team(rnd, rules=()):
    """Up to six fuses, each with limits of its own. Some of them only watch."""
    fuses = []
    for number in range(rnd.randint(1, 6)):
        limits = Limits(max_total_tokens=rnd.choice([None, None, rnd.randint(5, 120)]), max_cost=rnd.choice([None, None, rnd.randint(5, 120)]),
                        max_steps=rnd.choice([None, rnd.randint(0, 25)]), max_tool_calls=rnd.choice([None, rnd.randint(0, 25)]),
                        max_calls_per_tool=rnd.choice([{}, {"a": rnd.randint(0, 12)}]), max_error_streak=rnd.choice([None, 1, 2, 4]),
                        max_no_progress=rnd.choice([None, *rules]))
        fuses.append(Fuse(limits, PRICES, name=str(number), raise_on_trip=rnd.random() < 0.6, parent=rnd.choice(fuses) if fuses else None))
    return fuses


async def one_call(rnd, log, depth=0, around=()):
    """A random call of a random fuse, by itself or from inside others. Says how the fuse ended it, if it did."""
    wrapped = around and around[0]["tool"] is None  # a watched function often has another one inside
    fuse, tool, took = rnd.choice(log.fuses), rnd.choice([None, None, None, "a"] if wrapped else ["a", "b", None]), rnd.choice([0, 1, 4])
    how, basket = rnd.choice(["result", "result", "error", "nested", "nested"]), ["pen"]
    mine = {"tool": tool, "call": None, "passed on": False, "counted": []}  # what the calls inside this one have to know and to say

    async def work(items):
        items.append("changed by the tool")
        try:
            await asyncio.sleep(took)
            stop = None
            for _ in range(rnd.choice([1, 1, 2]) if how == "nested" and depth < 3 else 0):
                stop = await one_call(rnd, log, depth + 1, (mine, *around))
            if stop is not None and rnd.random() < 0.5:
                raise stop
            if how == "error":
                raise ValueError("as planned")
        except BaseException:
            if not mine["passed on"]:  # however it ends, it began: a failed tool call, a model call without an answer
                log.end(mine["call"], True, 0)
            raise
        mine["tokens"] = 0 if tool else rnd.choice([rnd.randint(1, 40), sum(mine["counted"]) or 1, (mine["counted"] or [1])[-1]])
        if not mine["passed on"]:
            log.end(mine["call"], False, mine["tokens"], around)
        return rnd.choice("xyz") if tool else {"model": "m", "usage": {"input_tokens": mine["tokens"], "output_tokens": 0}}

    guarded = fuse.tool(work, name=tool) if tool else fuse.watch(work)
    call = mine["call"] = log.begin(fuse, tool, around)  # nothing else runs between this line and the first line of the tool
    stop = None
    try:
        await guarded(basket)
    except FuseTripped as error:
        stop = error
    except ValueError:
        assert how == "error"
    except asyncio.CancelledError:
        if not mine["passed on"]:
            log.judge(call)
        log.compare()
        raise
    if call is None:
        assert stop is not None and not stop.ran and basket == ["pen"]
        assert stop.trip.message.partition(":")[0] in {node.name for node in log.trips if node.raise_on_trip}
    elif not mine["passed on"]:
        assert log.judge(call) == (stop is not None) or how == "nested"
        assert stop is None or stop.ran
    elif "tokens" in mine and mine["tokens"] not in [*mine["counted"], *itertools.accumulate(mine["counted"])]:
        log.inside["an answer of its own"] += 1  # the function has asked the model itself as well
        own = log.begin(fuse, None, around, ran=True)
        log.end(own, False, mine["tokens"], around)
        assert log.judge(own, ran=True) == (stop is not None)
    log.compare()
    return stop


async def agent(rnd, log):
    for _ in range(rnd.randint(1, 10)):
        await asyncio.sleep(rnd.choice([0, 0, 1, 2]))
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(one_call(rnd, log), rnd.choice([None, None, 2]))


@pytest.mark.parametrize("rules", [(), (1, 2)])
def test_random_teams_count_what_the_log_says(rules):
    rnd, seen = random.Random(2027), Counter()
    for _ in range(250):
        log = Log(team(rnd, rules))

        async def session(log=log):
            await asyncio.gather(*(agent(rnd, log) for _ in range(rnd.randint(1, 5))))

        in_virtual_time(session())
        log.compare()
        assert not any(call["state"] == "running" for call in log.calls)
        seen.update(log.trips.values())
        seen["refused"] += len(log.refused)
        seen["late"] += sum(call["late"] for call in log.calls)
        seen["no answer"] += sum(call["tool"] is None and call["error"] for call in log.calls)
        seen.update(log.inside)
    reasons = {"total_tokens", "cost", "steps", "tool_calls", "calls_per_tool", "error_streak", *(["no_progress"] if rules else [])}
    cases = (*reasons, "refused", "late", "no answer", "the call of a function", "refused inside a function", "through two agents", "an answer of its own")
    assert min(seen[what] for what in cases) >= 10, seen  # the cases that matter do occur


def test_threads_count_what_the_log_says():
    """The order is left to the threads, so only the sums can be known."""
    lock, before = threading.Lock(), sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for seed in range(12):
            fuses, log, refused = team(random.Random(seed), (1, 2)), [], []

            def worker(number, fuses=fuses, log=log, refused=refused):
                rnd = random.Random(number)
                for _ in range(60):
                    fuse, tool, how = rnd.choice(fuses), rnd.choice(["a", "b", None]), rnd.choice(["result", "error", "interrupted"])
                    ran = []

                    def work(items, tool=tool, how=how, ran=ran):
                        items.append("changed by the tool")
                        ran.append(how)
                        if how != "result":
                            raise ValueError if how == "error" else KeyboardInterrupt
                        return {"model": "m", "usage": {"input_tokens": 3, "output_tokens": 1}}

                    by_hand = rnd.random() < 0.5
                    try:
                        if not by_hand:
                            (fuse.tool(work, name=tool) if tool else fuse.watch(work))([])
                        elif tool:
                            call = fuse.before_tool(tool, [])
                            try:
                                result = work([])
                            except BaseException as error:
                                fuse.after_tool(call, error=error)
                            else:
                                fuse.after_tool(call, result=result)
                        else:
                            fuse.before_llm()
                            fuse.record_llm(work([]))
                    except (FuseTripped, ValueError, KeyboardInterrupt):
                        pass
                    with lock:
                        if not ran:
                            refused.append({"fuses": chain(fuse)})
                        else:  # it began, so it counts, however it ended
                            log.append({"fuse": fuse, "fuses": chain(fuse), "tool": tool, "late": False, "by hand": by_hand,
                                        "tokens": 4 if tool is None and how == "result" else 0})

            threads = [threading.Thread(target=worker, args=(number,)) for number in range(6)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            known = Log(fuses)
            known.calls, known.refused = log, refused
            for fuse in fuses:
                spent = known.spent(fuse)
                assert (fuse.steps, fuse.tool_calls, fuse.usage.total_tokens) == (spent["model_calls"], spent["tool_calls"], spent["total_tokens"])
                assert fuse.refused_calls == len(known.below(fuse, refused))
                assert fuse.unmetered_calls == sum(call["tool"] is None and not call["tokens"] for call in known.below(fuse, log))
                assert not [call for call in fuse._open if call.signature]  # an announced model call without an answer stays
                assert len(fuse._announced) == sum(call["fuse"] is fuse and call["by hand"] and call["tool"] is None and not call["tokens"] for call in log)
    finally:
        sys.setswitchinterval(before)


@pytest.mark.parametrize("raises", [True, False])
@pytest.mark.parametrize("who", range(3))
def test_a_trip_in_the_middle_of_the_booking(who, raises):
    def three(**limits):
        fuses = []
        for number in range(3):
            fuses.append(Fuse(Limits(**limits) if number == who else None, name="abc"[number], raise_on_trip=raises or number != who, parent=fuses[-1] if fuses else None))
        return fuses

    def told(work, *args, **kwargs):
        try:
            work(*args, **kwargs)
        except FuseTripped as stop:
            return stop.trip.message.partition(":")[0]

    name = "abc"[who] if raises else None
    fuses = three(max_total_tokens=5)
    assert told(fuses[-1].record_llm, usage=Usage(10, 0)) == name
    assert [(fuse.steps, fuse.usage.total_tokens) for fuse in fuses] == [(1, 10)] * 3
    fuses = three(max_tool_calls=1)
    add = fuses[-1].tool(lambda items: items.append(1), name="add")
    assert told(add, []) is None and told(add, []) == name
    assert [(fuse.tool_calls, fuse.refused_calls, len(fuse._open)) for fuse in fuses] == [(1, 1, 0) if raises else (2, 0, 0)] * 3
    fuses = three(max_no_progress=1)
    status = fuses[who].tool(lambda: "pending", name="status")
    assert told(status) is None and told(status) == name
    assert [(fuse.tool_calls, fuse.trip is not None) for fuse in fuses] == [(2, number == who) if number <= who else (0, False) for number in range(3)]
    assert [fuse.tripped_children for fuse in fuses] == [["abc"[who]] if number < who else [] for number in range(3)]
