"""One ticket per call: the arguments are read before the tool runs, and however the call ends, it does not stay open."""

from __future__ import annotations

import asyncio
import gc
import sys
import threading

import pytest
from runs import CALLS, Array, Order
from test_replay_parallel import _VirtualTime

from brillq_fuse import Fuse, FuseTripped, Limits, Ticket, Usage, signature


def in_virtual_time(coroutine):
    """Runs it in a loop whose clock jumps to the next timer."""
    loop = _VirtualTime()
    try:
        return loop.run_until_complete(coroutine)
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


def in_another_thread(work, *args):
    outcome = []

    def run():
        try:
            outcome.append((work(*args), None))
        except BaseException as error:
            outcome.append((None, error))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    result, error = outcome[0]
    if error is not None:
        raise error
    return result


# Ways to guard a tool. Each of them gives a function that makes the whole call.

def plain(fuse, work):
    return fuse.tool(work)


def awaited(fuse, work):
    @fuse.tool
    async def run(value):
        await asyncio.sleep(0)
        work(value)
        await asyncio.sleep(0)

    return lambda value: asyncio.run(run(value))


def plain_that_gives_an_awaitable(fuse, work):
    async def run(value):
        await asyncio.sleep(0)
        work(value)

    guarded = fuse.tool(lambda value: run(value), name="run")

    async def session(value):
        await guarded(value)

    return lambda value: asyncio.run(session(value))


def generator(fuse, work):
    @fuse.tool
    def run(value):
        yield "first"
        work(value)
        yield "second"

    return lambda value: list(run(value))


def plain_that_gives_a_generator(fuse, work):
    def run(value):
        yield "first"
        work(value)

    guarded = fuse.tool(lambda value: run(value), name="run")
    return lambda value: list(guarded(value))


def async_generator(fuse, work):
    @fuse.tool
    async def run(value):
        yield "first"
        await asyncio.sleep(0)
        work(value)
        yield "second"

    async def session(value):
        return [item async for item in run(value)]

    return lambda value: asyncio.run(session(value))


def by_hand(fuse, work):
    def run(value):
        fuse.before_tool("work", {"value": value})
        try:
            work(value)
        except BaseException as error:
            fuse.after_tool("work", {"value": value}, error=error)
            raise
        fuse.after_tool("work", {"value": value}, None)

    return run


def by_hand_with_a_ticket(fuse, work):
    def run(value):
        call = fuse.before_tool("work", {"value": value})
        try:
            work(value)
        except BaseException as error:
            fuse.after_tool(call, error=error)
            raise
        fuse.after_tool(call, result=None)

    return run


def in_a_thread(fuse, work):
    return lambda value: in_another_thread(fuse.tool(work), value)


def under_two_fuses(fuse, work):
    return Fuse(Limits(max_no_progress=None)).tool(fuse.tool(work))


GUARDS = [plain, awaited, plain_that_gives_an_awaitable, generator, plain_that_gives_a_generator, async_generator, by_hand, by_hand_with_a_ticket,
          in_a_thread, under_two_fuses]

# An argument, and how the tool changes it in its n-th call.
ARGUMENTS = {
    "list": (lambda: ["b", "a"], lambda items, n: items.append(str(n))),
    "dict": (lambda: {"page": 1}, lambda options, n: options.update({f"seen {n}": True})),
    "deep inside": (lambda: {"filter": [{"tags": ("a", ["b"])}]}, lambda options, n: options["filter"][0]["tags"][1].append(str(n))),
    "set": (lambda: {"a", "b"}, lambda tags, n: tags.add(str(n))),
    "dataclass": (lambda: Order(7), lambda order, n: order.lines.append(str(n))),
    "array": (lambda: Array(1, 2), lambda array, n: array.values.append(n)),
    "bytearray": (lambda: bytearray(b"ab"), lambda data, n: data.append(n)),
}


@pytest.mark.parametrize("kind", ARGUMENTS)
@pytest.mark.parametrize("guard", GUARDS)
def test_a_tool_may_change_its_arguments(guard, kind):
    make, change = ARGUMENTS[kind]
    ran = []

    def work(value):
        ran.append(value)
        change(value, len(ran))

    fuse = Fuse(Limits(max_tool_calls=3))
    call, value = guard(fuse, work), make()
    for _ in range(3):
        call(value)
    with pytest.raises(FuseTripped, match="tool calls 3 reached the limit 3"):
        call(value)
    assert len(ran) == fuse.tool_calls == 3 and not fuse._open

    growing = Fuse()  # every call is another one, because the argument is longer
    call, value = guard(growing, work), make()
    for _ in range(CALLS):
        call(value)
    assert growing.tool_calls == CALLS

    repeated = Fuse()  # every call is the same again, whatever the tool does with its argument
    call = guard(repeated, work)
    for _ in range(4):
        call(make())
    with pytest.raises(FuseTripped, match="4 calls in a row brought nothing new"):
        for _ in range(3):  # a generator that is used up inside list() raises, too
            call(make())
    assert repeated.tool_calls == 5 and not repeated._open


def test_every_limit_lets_its_number_of_calls_run():
    ran = []
    for limit in range(1, 11):
        fuse, basket = Fuse(Limits(max_tool_calls=limit)), []

        @fuse.tool
        def add(items):
            items.append("pen")
            ran.append(len(items))

        with pytest.raises(FuseTripped):
            while True:
                add(basket)
        assert len(basket) == limit
    assert len(ran) == 55  # 1 + 2 + ... + 10


@pytest.mark.parametrize("error", [ValueError, asyncio.CancelledError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("guard", GUARDS)
def test_a_call_that_fails_does_not_stay_open(guard, error):
    fuse = Fuse(Limits(max_tool_calls=2))

    def work(value):
        value.append(1)
        raise error("as planned")

    with pytest.raises(error, match="as planned" if error is ValueError else None):
        guard(fuse, work)([])
    assert not fuse._open and not fuse._announced
    assert fuse.tool_calls == fuse.error_streak == (error is ValueError)  # a call that was cancelled gives its place back


# asyncio -------------------------------------------------------------------------------------------------

def cancelled(slow):
    async def session():
        early, late = asyncio.ensure_future(slow(["a"])), asyncio.ensure_future(slow(["b"]))
        early.cancel()  # before it has begun
        await asyncio.sleep(1)
        late.cancel()
        await asyncio.gather(early, late, return_exceptions=True)

    return session()


def waited_for(slow):
    async def session():
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(slow([]), 5)

    return session()


def timed_out(slow):
    async def session():
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(5):
                await slow([])

    return session()


def in_a_group(slow):
    async def session():
        async def failing():
            await asyncio.sleep(1)
            raise ValueError("the group is over")

        with pytest.raises(BaseException) as caught:
            async with asyncio.TaskGroup() as group:
                for _ in range(3):
                    group.create_task(slow([]))
                group.create_task(failing())
        assert caught.type.__name__ == "ExceptionGroup"

    return session()


@pytest.mark.parametrize("stop", [cancelled, waited_for,
                                  *(pytest.param(stop, marks=pytest.mark.skipif(sys.version_info < (3, 11), reason="from Python 3.11 on"))
                                    for stop in (timed_out, in_a_group))])
@pytest.mark.parametrize("kind", ["function", "generator", "inside a child"])
def test_cancelled_tasks_give_their_place_back(stop, kind):
    team = Fuse(Limits(max_tool_calls=3))
    fuse = team.child("a") if kind == "inside a child" else team

    @fuse.tool
    async def slow(items):
        items.append("changed")
        await asyncio.sleep(10)

    @fuse.tool
    async def slow_items(items):
        items.append("changed")
        yield "first"
        await asyncio.sleep(10)

    async def used_up(items):
        async for _ in slow_items(items):
            pass

    in_virtual_time(stop(used_up if kind == "generator" else slow))
    assert team.tool_calls == fuse.tool_calls == 0 and not team._open and not fuse._open and not team.tripped
    for number in range(3):  # there is room for all of them
        fuse.after_tool(fuse.before_tool("other", number), result=number)


def test_a_cancelled_model_call_gives_its_place_back():
    fuse = Fuse(Limits(max_steps=1))

    @fuse.watch
    async def ask():
        await asyncio.sleep(10)

    in_virtual_time(waited_for(lambda _: ask()))
    assert fuse.steps == 0 and not fuse._open
    fuse.before_llm()


def test_arguments_that_another_task_changes_while_the_tool_runs():
    fuse, basket = Fuse(Limits(max_tool_calls=10)), []

    @fuse.tool
    async def weigh(items):
        await asyncio.sleep(1)

    async def fill():
        for number in range(40):
            await asyncio.sleep(0.25)
            basket.append(str(number))

    async def session():
        filling = asyncio.ensure_future(fill())
        for _ in range(5):
            await asyncio.gather(weigh(basket), weigh(basket))
            assert not fuse._open
        filling.cancel()

    in_virtual_time(session())
    assert fuse.tool_calls == 10 and not fuse.tripped


def test_a_tool_that_finishes_although_it_is_cancelled():
    fuse = Fuse()

    @fuse.tool
    async def stubborn():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return "half of it"

    async def session():
        task = asyncio.ensure_future(stubborn())
        await asyncio.sleep(1)
        task.cancel()
        return await task

    assert in_virtual_time(session()) == "half of it" and fuse.tool_calls == 1 and not fuse._open


# Calls that are given up ---------------------------------------------------------------------------------

@pytest.mark.filterwarnings("ignore:coroutine .* was never awaited")
def test_calls_that_never_begin_or_are_dropped():
    fuse = Fuse()

    async def answer():
        return 1

    def letters():
        yield from "abc"

    async def later_letters():
        yield "a"

    for never_used in (fuse.tool(answer), fuse.tool(lambda: answer(), name="answer"), fuse.tool(letters), fuse.tool(later_letters),
                       fuse.tool(lambda: letters(), name="letters")):
        never_used()  # not awaited, or not asked for an item
        gc.collect()
        assert fuse.tool_calls == 0 and not fuse._open
    stream = fuse.tool(letters)()
    assert next(stream) == "a" and len(fuse._open) == 1
    del stream  # the caller has enough: the call has ended
    gc.collect()
    assert fuse.per_tool == {"letters": 1} and not fuse._open


# Generators ----------------------------------------------------------------------------------------------

def talk():
    """Repeats what it is sent, and takes an error as an answer."""
    heard = yield "begin"
    while heard != "end":
        try:
            heard = yield f"heard {heard}"
        except ValueError as error:
            heard = yield f"error {error}"
    return "the last word"


async def talk_later():
    heard = yield "begin"
    while heard != "end":
        try:
            heard = yield f"heard {heard}"
        except ValueError as error:
            heard = yield f"error {error}"


def test_a_guarded_generator_passes_everything_on():
    fuse = Fuse()
    stream = fuse.tool(talk)()
    assert [next(stream), stream.send("a"), stream.throw(ValueError("x")), next(stream)] == ["begin", "heard a", "error x", "heard None"]
    with pytest.raises(StopIteration) as stop:
        stream.send("end")
    assert stop.value.value == "the last word" and fuse.tool_calls == 1 and not fuse._open
    with pytest.raises(KeyError):
        stream = fuse.tool(talk)()
        next(stream)
        stream.throw(KeyError("y"))
    assert fuse.error_streak == 1 and not fuse._open

    async def session():
        stream = fuse.tool(talk_later)()
        assert [await stream.asend(None), await stream.asend("a"), await stream.athrow(ValueError("x")), await stream.asend(None)] == [
            "begin", "heard a", "error x", "heard None"]
        with pytest.raises(StopAsyncIteration):
            await stream.asend("end")
        assert fuse.error_streak == 0
        stream = fuse.tool(talk_later)()
        await stream.asend(None)
        with pytest.raises(KeyError):
            await stream.athrow(KeyError("y"))
        stream = fuse.tool(talk_later)()
        async for _ in stream:
            break
        await stream.aclose()

    asyncio.run(session())
    assert fuse.per_tool == {"talk": 2, "talk_later": 3} and not fuse._open


def test_what_a_generator_has_given_is_its_result():
    same, other = Fuse(), Fuse()

    @same.tool
    def pages():
        yield from ["a", "b"]

    for _ in range(4):
        list(pages())
    with pytest.raises(FuseTripped):
        list(pages())
    numbers = iter(range(10**6))

    @other.tool
    def more():
        yield "a"
        yield next(numbers)

    for _ in range(CALLS):
        list(more())
    first = Fuse()

    @first.tool
    def endless():
        while True:
            yield "a"

    def one():
        stream = endless()
        next(stream)
        stream.close()

    for _ in range(5):  # closing it cannot tell anybody that the fuse has tripped ...
        one()
    assert first.trip.reason == "no_progress" and first.tool_calls == 5
    with pytest.raises(FuseTripped):  # ... so the next call is refused
        one()

    async def session():
        fuse = Fuse()
        stream = fuse.tool(talk_later)
        for _ in range(5):
            talking = stream()
            await talking.asend(None)
            await talking.aclose()
        with pytest.raises(FuseTripped):
            await stream().asend(None)

    asyncio.run(session())


# By hand -------------------------------------------------------------------------------------------------

def test_a_ticket_ends_its_own_call_once():
    team = Fuse()
    fuse, items = team.child("a"), []
    first, second = fuse.before_tool("add", {"items": items}), fuse.before_tool("add", {"items": items})
    assert isinstance(first, Ticket) and (first.name, first.signature) == ("add", signature("add", {"items": []}))
    items.append(1)
    team.after_tool(second, result="ok")  # whichever fuse takes it, it belongs to the one that gave it
    assert list(fuse._open) == list(team._open) == [first] and fuse.tool_calls == team.tool_calls == 1
    fuse.after_tool(second, result="ok")
    fuse.after_tool(second, error="again")
    assert fuse.tool_calls == 1 and fuse.error_streak == 0
    with pytest.raises(TypeError, match="takes a ticket without arguments"):
        fuse.after_tool(first, {"items": items}, "ok")
    fuse.after_tool(first, result="ok")
    assert fuse.tool_calls == 2 and not team._open and not fuse._announced


def test_the_name_finds_the_call_that_ends():
    fuse = Fuse()
    one, two = {"n": 1}, {"n": 2}
    first, second = fuse.before_tool("add", one), fuse.before_tool("add", two)
    fuse.before_tool("other", one)
    fuse.after_tool("add", {"n": 2})  # the same arguments
    assert first in fuse._open and second not in fuse._open
    one["n"] = 7
    fuse.after_tool("add", one)  # changed by the tool: the call of this name that is open
    assert first not in fuse._open and [call.name for call in fuse._open] == ["other"]
    fuse.after_tool("never announced", {}, "counts all the same")
    fuse.after_tool("other", {"n": 8})
    assert fuse.tool_calls == 4 and not fuse._open

    changed = {"n": 0}
    calls = [fuse.before_tool("add", changed)]
    in_another_thread(lambda: calls.append(fuse.before_tool("add", changed)))
    changed["n"] = 9
    in_another_thread(lambda: fuse.after_tool("add", changed))  # a third thread: the oldest one
    assert [call in fuse._open for call in calls] == [False, True]
    calls.append(fuse.before_tool("add", {"n": 3}))
    fuse.after_tool("add", {"n": 4})  # rather the call of this thread
    assert [call in fuse._open for call in calls] == [False, True, False]


def test_a_model_call_may_end_in_another_thread():
    fuse = Fuse(Limits(max_steps=2))
    fuse.before_llm()
    in_another_thread(lambda: fuse.record_llm(usage=Usage(10, 1)))
    assert fuse.steps == 1 and not fuse._open
    fuse.before_llm()
    with pytest.raises(FuseTripped):
        in_another_thread(fuse.before_llm)
    assert fuse.refused_calls == 1


def test_a_model_call_inside_another_one_needs_room_too():
    fuse = Fuse(Limits(max_steps=1))
    ask = fuse.watch(lambda inside=None: inside() if inside else {"usage": {"input_tokens": 1}})
    with pytest.raises(FuseTripped):
        ask(ask)
    assert fuse.steps == 0 and not fuse._open


def test_an_attempt_that_came_to_nothing_counts_once_in_the_whole_team():
    team = Fuse(Limits(max_steps=1))
    for name in ("first model", "second model", "third model"):
        team.child(name).before_llm()  # the answer never came, so the same task asks somewhere else
        assert len(team._open) == 1
    in_another_thread(Fuse(parent=team).record_llm)  # not announced, so it is known only from its end
    assert team.steps == 1


def test_a_call_that_is_refused_does_not_stay_open():
    team = Fuse(Limits(max_calls_per_tool={"a": 0}))
    child = team.child("a", Limits(max_steps=0))
    with pytest.raises(FuseTripped, match="run: a would run more than 0 times"):
        child.before_tool("a")
    assert not team._open and not child._open and (team.refused_calls, child.refused_calls) == (1, 1)
    other = Fuse().child("a", Limits(max_steps=0))
    for refused in (other.before_llm, other.watch(lambda: None)):
        with pytest.raises(FuseTripped):
            refused()
        assert not other._open and not other.parent._open and not other._announced
    assert other.refused_calls == other.parent.refused_calls == 2
