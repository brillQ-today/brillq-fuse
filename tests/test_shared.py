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
        self.moments = itertools.count()

    def below(self, fuse, calls):
        """Those that were made with this fuse or with one of its children."""
        return [call for call in calls if fuse in chain(call["fuse"])]

    def spent(self, fuse, late=(True, False)):
        ended = [call for call in self.below(fuse, self.calls) if call["state"] == "ended" and call["late"] in late]
        return {"model_calls": sum(call["tool"] is None for call in ended), "tool_calls": sum(call["tool"] is not None for call in ended),
                "total_tokens": sum(call["tokens"] for call in ended), "cost": sum(call["tokens"] for call in ended)}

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
        running = Counter(call["tool"] for call in self.below(fuse, self.calls) if call["state"] == "running")
        model, tool = asks is None, asks in ("a", "b")
        for reason, value, limit, needs_room in [
                ("total_tokens", spent["total_tokens"], limits.max_total_tokens, model), ("cost", spent["cost"], limits.max_cost, model),
                ("steps", spent["model_calls"] + (running[None] if model else 0), limits.max_steps, model),
                ("tool_calls", spent["tool_calls"] + (running["a"] + running["b"] if tool else 0), limits.max_tool_calls, tool),
                ("calls_per_tool", running[asks] + sum(call["tool"] == asks and call["state"] == "ended" for call in self.below(fuse, self.calls)),
                 limits.max_calls_per_tool.get(asks), tool)]:
            if limit is not None and (value > limit or (needs_room and value >= limit)):
                self.trips.setdefault(fuse, reason)

    def begin(self, fuse, tool):
        for node in chain(fuse):
            self.look(node, tool)
            if node in self.trips and node.raise_on_trip:
                self.refused.append({"fuse": fuse})
                return None
        call = {"fuse": fuse, "tool": tool, "state": "running", "late": any(node in self.trips for node in chain(fuse)), "began": next(self.moments)}
        self.calls.append(call)
        return call

    def judge(self, call):
        """After a call: which fuses trip, and whether one of them says so."""
        for node in chain(call["fuse"]):  # the loop rules have tests of their own; here it matters what happens after a trip
            if node.trip is not None and node.trip.reason == "no_progress":
                self.trips.setdefault(node, "no_progress")
        limit = call["fuse"].limits.max_error_streak
        if call["tool"] and call["error"] and limit is not None and self.errors(call["fuse"]) >= limit:
            self.trips.setdefault(call["fuse"], "error_streak")
        for node in chain(call["fuse"]):
            self.look(node)
        return any(node in self.trips and node.raise_on_trip for node in chain(call["fuse"]))

    def compare(self):
        for fuse in self.fuses:
            report, spent = fuse.report(), self.spent(fuse)
            assert (report["steps"], report["tool_calls"]) == (spent["model_calls"], spent["tool_calls"])
            assert (report["usage"]["total_tokens"], report["cost"]) == (spent["total_tokens"], spent["cost"])
            assert report["after_trip"] == self.spent(fuse, late=(True,))
            assert report["refused_calls"] == len(self.below(fuse, self.refused))
            assert report["per_tool"] == Counter(call["tool"] for call in self.below(fuse, self.calls) if call["tool"] and call["state"] == "ended")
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
        limits = Limits(max_total_tokens=rnd.choice([None, None, rnd.randint(5, 200)]), max_cost=rnd.choice([None, None, rnd.randint(5, 200)]),
                        max_steps=rnd.choice([None, rnd.randint(0, 25)]), max_tool_calls=rnd.choice([None, rnd.randint(0, 25)]),
                        max_calls_per_tool=rnd.choice([{}, {"a": rnd.randint(0, 12)}]), max_error_streak=rnd.choice([None, 1, 2, 4]),
                        max_no_progress=rnd.choice([None, *rules]))
        fuses.append(Fuse(limits, PRICES, name=str(number), raise_on_trip=rnd.random() < 0.6, parent=rnd.choice(fuses) if fuses else None))
    return fuses


async def one_call(rnd, log, depth=0):
    """A random call of a random fuse, by itself or from inside another one. Says how the fuse ended it, if it did."""
    fuse, tool, took = rnd.choice(log.fuses), rnd.choice(["a", "b", None]), rnd.choice([0, 1, 4])
    how, call, basket = rnd.choice(["result", "result", "error", "nested"]), None, ["pen"]

    async def work(items):
        items.append("changed by the tool")
        try:
            await asyncio.sleep(took)
            stop = await one_call(rnd, log, depth + 1) if how == "nested" and depth < 3 else None
            if stop is not None and rnd.random() < 0.5:
                raise stop
            if how == "error":
                raise ValueError("as planned")
        except BaseException as error:
            stopped = isinstance(error, FuseTripped) and fuse.tripped
            counts = tool is not None and isinstance(error, Exception) and not stopped
            call.update(state="ended" if counts else "gone", ended=next(log.moments), error=True, tokens=0)
            raise
        tokens = 0 if tool else rnd.randint(1, 40)
        call.update(state="ended", ended=next(log.moments), error=False, tokens=tokens)
        return rnd.choice("xyz") if tool else {"model": "m", "usage": {"input_tokens": tokens, "output_tokens": 0}}

    guarded = fuse.tool(work, name=tool) if tool else fuse.watch(work)
    call = log.begin(fuse, tool)  # nothing else runs between this line and the first line of the tool
    stop = None
    try:
        await guarded(basket)
    except FuseTripped as error:
        stop = error
    except ValueError:
        assert how == "error"
    except asyncio.CancelledError:
        log.compare()
        raise
    if call is None:
        assert stop is not None and stop.trip.message.startswith(next(node.name for node in chain(fuse) if node in log.trips and node.raise_on_trip))
        assert basket == ["pen"]
    elif call["state"] == "ended":
        assert log.judge(call) == (stop is not None) or how == "nested"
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
    for _ in range(150):
        log = Log(team(rnd, rules))

        async def session(log=log):
            await asyncio.gather(*(agent(rnd, log) for _ in range(rnd.randint(1, 5))))

        in_virtual_time(session())
        log.compare()
        assert not any(call["state"] == "running" for call in log.calls)
        seen.update(log.trips.values())
        seen["refused"] += len(log.refused)
        seen["late"] += sum(call["late"] and call["state"] == "ended" for call in log.calls)
        seen["given up"] += sum(call["state"] == "gone" for call in log.calls)
    reasons = {"total_tokens", "cost", "steps", "tool_calls", "calls_per_tool", "error_streak", *(["no_progress"] if rules else [])}
    assert min(seen[what] for what in (*reasons, "refused", "late", "given up")) >= 10, seen  # the cases that matter do occur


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

                    try:
                        if rnd.random() < 0.5:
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
                            refused.append({"fuse": fuse})
                        elif how == "result" or (how == "error" and tool):
                            log.append({"fuse": fuse, "tool": tool, "state": "ended", "late": False, "tokens": 0 if tool else 4})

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
                assert not [call for call in fuse._open if call.signature]
                assert len(fuse._announced) <= 6  # the last model call of each thread that came to nothing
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
