"""What counts as a call, and what a program gets when the fuse trips: a call that was let through gives its result,
and one model call is one step, however many watched functions it passes through."""

from __future__ import annotations

import asyncio
import gc
import threading

import pytest
from test_endings import in_virtual_time

from brillq_fuse import Fuse, FuseTripped, Limits

ANSWER = {"model": "m", "usage": {"input_tokens": 1000, "output_tokens": 100}}


def answer(sent, got):
    return {"model": "m", "usage": {"input_tokens": sent, "output_tokens": got}}


def counts(*fuses):
    return [(fuse.steps, fuse.usage.total_tokens, fuse.unmetered_calls) for fuse in fuses]


# Watched functions inside each other ----------------------------------------------------------------------

def test_one_model_call_is_one_step_however_many_watched_functions_it_passes():
    fuse, sent = Fuse(Limits(max_steps=2), {"m": (1.0, 2.0)}), []

    @fuse.watch
    def call_provider(prompt):
        sent.append(prompt)
        return ANSWER

    @fuse.watch
    def with_a_log(prompt):
        return call_provider(prompt)

    @fuse.watch
    def with_retries(prompt):
        return with_a_log(prompt)

    assert with_retries("a") is ANSWER
    assert counts(fuse) == [(1, 1100, 0)] and fuse.cost == pytest.approx(0.0012) and not fuse._open
    with_retries("b")
    with pytest.raises(FuseTripped, match="model calls 2 reached the limit 2") as stop:
        with_retries("c")
    assert sent == ["a", "b"] and not stop.value.ran
    assert fuse.report()["per_model"] == {"m": {"input_tokens": 2000, "output_tokens": 200, "cached_input_tokens": 0,
                                                "cache_write_tokens": 0, "reasoning_tokens": 0, "total_tokens": 2200}}


def test_every_attempt_of_a_wrapper_with_retries_is_a_step():
    fuse, attempts = Fuse(Limits(max_steps=5)), []

    @fuse.watch
    def call_provider():
        attempts.append(len(attempts))
        if len(attempts) in (1, 2, 4, 5):
            raise ConnectionError
        return ANSWER

    @fuse.watch
    def with_retries():
        while True:
            try:
                return call_provider()
            except ConnectionError:
                pass

    with_retries()
    assert counts(fuse) == [(3, 1100, 2)] and not fuse._open  # two attempts without an answer, and the one that worked
    with pytest.raises(FuseTripped, match="model calls 5 reached the limit 5") as stop:
        with_retries()
    assert len(attempts) == 5 and counts(fuse) == [(5, 1100, 4)] and fuse.refused_calls == 1
    assert stop.value.ran  # the wrapper had begun, although its last attempt was refused


def test_a_function_that_asks_twice_makes_two_model_calls():
    fuse = Fuse(Limits(max_steps=3))
    ask = fuse.watch(lambda: ANSWER)
    twice = fuse.watch(lambda: [ask(), ask()])
    twice()
    assert counts(fuse) == [(2, 2200, 0)]
    with pytest.raises(FuseTripped):
        twice()
    assert counts(fuse) == [(3, 3300, 0)] and not fuse._open


def test_a_function_that_asks_the_model_itself_as_well_makes_two_calls():
    fuse = Fuse(Limits(max_total_tokens=60_000))
    shorten = fuse.watch(lambda: answer(2000, 300))

    @fuse.watch
    def ask():
        shorten()  # the history first, and then the question
        return answer(50_000, 1000)

    ask()
    assert counts(fuse) == [(2, 53_300, 0)]
    with pytest.raises(FuseTripped, match="total tokens 106600 reached the limit 60000") as stop:
        ask()
    assert stop.value.ran and counts(fuse) == [(4, 106_600, 0)] and not fuse._open

    fallback, broken = Fuse(), []

    @fallback.watch
    def first_provider():
        broken.append(1)
        raise ConnectionError

    @fallback.watch
    def either():
        try:
            return first_provider()
        except ConnectionError:
            return ANSWER  # of a second provider, which is asked here

    either()
    assert counts(fallback) == [(2, 1100, 1)] and broken == [1]


def test_a_result_that_repeats_the_usage_of_the_calls_inside_adds_nothing():
    fuse = Fuse()
    ask = fuse.watch(lambda: ANSWER)
    fuse.watch(lambda: {"text": "a", "usage": {**ask()["usage"]}})()  # an answer of its own make, with the usage of the call
    assert counts(fuse) == [(1, 1100, 0)]
    fuse.watch(lambda: [ask(), ask()] and answer(2000, 200))()  # the sum of both
    fuse.watch(lambda: [ask(), ask()][1])()
    fuse.watch(lambda: [ask()] and "as text")()
    assert counts(fuse) == [(6, 6600, 0)] and not fuse._open


def test_a_watched_stream_is_one_call():
    fuse = Fuse()

    @fuse.watch
    def provider():
        yield "a"
        fuse.record_llm(ANSWER)  # the usage comes with the end of the stream
        yield "b"

    @fuse.watch
    def around():
        yield from provider()

    assert list(provider()) == list(around()) == list(fuse.watch(lambda: provider())()) == ["a", "b"]
    assert counts(fuse) == [(3, 3300, 0)] and not fuse._open

    @fuse.watch
    async def provider_later():
        yield "a"
        fuse.record_llm(ANSWER)

    @fuse.watch
    async def around_later():
        async for item in provider_later():
            yield item

    async def session():
        assert [item async for item in around_later()] == ["a"]
        async for _ in provider_later():
            break  # enough: the usage is not known

    asyncio.run(session())
    assert (fuse.steps, fuse.usage.total_tokens) == (5, 4400) and not fuse._open


def test_watched_functions_inside_each_other_in_tasks_and_threads():
    fuse = Fuse()

    @fuse.watch
    async def call_provider():
        await asyncio.sleep(0)
        return ANSWER

    @fuse.watch
    async def awaited():
        return await call_provider()

    @fuse.watch
    async def in_a_thread():
        return await asyncio.to_thread(fuse.watch(lambda: ANSWER))

    @fuse.watch
    async def two_at_once():
        return await asyncio.gather(call_provider(), call_provider())

    async def session():
        await awaited()
        assert counts(fuse) == [(1, 1100, 0)]
        await in_a_thread()
        assert counts(fuse) == [(2, 2200, 0)]
        await two_at_once()
        assert counts(fuse) == [(4, 4400, 0)]
        await fuse.watch(lambda: call_provider())()  # a plain function that gives something to await
        assert counts(fuse) == [(5, 5500, 0)]
        background = []

        @fuse.watch
        async def leaves_a_task_behind():
            background.append(asyncio.ensure_future(asyncio.sleep(0)))
            return ANSWER

        await leaves_a_task_behind()
        await asyncio.gather(*background, call_provider())  # a task that outlives the function is not inside it any more
        assert counts(fuse) == [(7, 7700, 0)]

    asyncio.run(session())
    assert not fuse._open


def test_the_hooks_inside_a_watched_function_are_the_same_call():
    fuse = Fuse()

    @fuse.watch
    def announced():
        fuse.before_llm()
        fuse.record_llm(ANSWER)

    @fuse.watch
    def recorded():
        fuse.record_llm(ANSWER)
        return ANSWER

    @fuse.watch
    def only_announced():
        fuse.before_llm()
        return ANSWER

    announced()
    recorded()
    assert counts(fuse) == [(2, 2200, 0)] and not fuse._open and not fuse._announced
    only_announced()
    assert counts(fuse) == [(3, 3300, 0)] and not fuse._open and not fuse._announced


def test_watched_functions_of_a_team_count_one_call_once_in_every_fuse():
    team = Fuse(Limits(max_steps=3))
    agent = team.child("agent")
    shared = team.watch(lambda: ANSWER)
    agent.watch(lambda: shared())()  # the function of an agent around one of its team
    assert counts(agent, team) == [(1, 1100, 0)] * 2
    own = agent.watch(lambda: ANSWER)
    around = team.watch(lambda: own())  # and the other way round
    around()
    assert counts(agent, team) == [(2, 2200, 0)] * 2 and not team._open

    @team.watch
    def around_the_hooks():
        agent.record_llm(ANSWER)

    around_the_hooks()
    assert counts(agent, team) == [(3, 3300, 0)] * 2
    with pytest.raises(FuseTripped, match="model calls 3 reached the limit 3"):
        around()
    assert counts(agent, team) == [(3, 3300, 0)] * 2 and not team._open and (agent.refused_calls, team.refused_calls) == (0, 1)


def test_a_model_call_counts_for_every_agent_whose_function_it_passes_through():
    team = Fuse()
    agent, attempts = team.child("agent", Limits(max_total_tokens=3000)), []

    @team.watch
    def provider():
        attempts.append(1)
        if len(attempts) % 2:
            raise ConnectionError
        return ANSWER

    @agent.watch
    def with_retries():
        while True:
            try:
                return provider()
            except ConnectionError:
                pass

    with pytest.raises(FuseTripped, match="run/agent: total tokens 3300 reached the limit 3000"):
        for _ in range(20):
            with_retries()
    assert counts(agent, team) == [(6, 3300, 3)] * 2

    lead, worker = team.child("lead", Limits(max_steps=3)), team.child("worker")  # two agents beside each other
    ask = worker.watch(lambda: ANSWER)
    through = lead.watch(lambda: [ask(), ask()])
    with pytest.raises(FuseTripped, match="run/lead: model calls 3 reached the limit 3"):
        for _ in range(20):
            through()
    assert counts(lead, worker, team) == [(3, 3300, 0), (3, 3300, 0), (9, 6600, 3)] and not team._open
    assert (lead.refused_calls, worker.refused_calls, team.refused_calls) == (1, 1, 1)
    ask()
    assert counts(lead, worker) == [(3, 3300, 0), (4, 4400, 0)]  # not through the function of the lead


@pytest.mark.parametrize("limits, sent, told", [({"max_total_tokens": 3000}, 3, 18), ({"max_seconds": 30}, 3, 17), ({"max_cost": 0.002}, 2, 19), ({}, 20, 0)])
@pytest.mark.parametrize("raises", [True, False])
def test_a_budget_that_is_used_up_while_a_watched_function_waits(limits, sent, told, raises):
    now, asked = [0.0], []
    fuse = Fuse(Limits(**limits), {"m": (1, 1)}, clock=lambda: now[0], raise_on_trip=raises)

    async def session():
        connection = asyncio.Semaphore(1)

        @fuse.watch
        async def provider():
            asked.append(1)
            await asyncio.sleep(0)
            now[0] += 10
            return ANSWER

        @fuse.watch
        async def in_turn():
            async with connection:  # all twenty are let through before the first one asks
                return await provider()

        return await asyncio.gather(*(in_turn() for _ in range(20)), return_exceptions=True)

    got = asyncio.run(session())
    assert len(asked) == (sent if raises else 20) and not fuse._open
    assert counts(fuse) == [(len(asked), 1100 * len(asked), 0)] and fuse.refused_calls == 20 - len(asked)
    assert [answer.ran for answer in got if isinstance(answer, FuseTripped)] == [True] * told * raises  # the functions have run in part
    late = 20 - sent if not raises and limits else 0
    assert fuse.report()["after_trip"] == {"model_calls": late, "tool_calls": 0, "total_tokens": 1100 * late, "cost": round(0.0011 * late, 6)}


def test_the_hooks_of_a_team_inside_a_function_of_an_agent():
    team = Fuse()
    agent = team.child("agent")

    @agent.watch
    def by_hand():
        team.before_llm()
        team.record_llm(ANSWER)

    by_hand()
    assert counts(agent, team) == [(1, 1100, 0)] * 2 and not team._announced and not agent._announced
    team.record_llm(ANSWER)  # a call of its own, that nobody announced
    assert counts(agent, team) == [(1, 1100, 0), (2, 2200, 0)]


def test_a_task_that_outlives_the_function_that_started_it():
    team = Fuse()
    lead, worker, tasks = team.child("lead"), team.child("worker"), []
    ask = worker.watch(lambda: ANSWER)

    async def background():
        for _ in range(3):
            await asyncio.sleep(0)
            ask()

    @lead.watch
    async def start():
        tasks.append(asyncio.ensure_future(background()))
        return ANSWER

    async def session():
        await start()
        await asyncio.gather(*tasks)

    asyncio.run(session())
    assert counts(lead, worker, team) == [(1, 1100, 0), (3, 3300, 0), (4, 4400, 0)]


def test_a_model_call_ends_once():
    fuse = Fuse()
    call = fuse._begin()
    for _ in range(2):  # a function that was left by a thread of its own may end while that thread ends the call
        fuse._record(call, ANSWER, None, None)
    assert counts(fuse) == [(1, 1100, 0)] and not fuse._open


def test_a_model_call_of_a_tool_or_of_another_team_is_a_call_of_its_own():
    team, other = Fuse(), Fuse()
    ask = team.watch(lambda: ANSWER)
    research = team.tool(lambda: ask(), name="research")
    team.watch(lambda: (research(), ANSWER)[1])()  # asks the model, and so does its tool
    assert counts(team) == [(2, 2200, 0)] and team.tool_calls == 1
    other.watch(lambda: ask())()  # two teams watch the same call: each counts it
    assert counts(team, other) == [(3, 3300, 0), (1, 1100, 0)]


@pytest.mark.filterwarnings("ignore:coroutine .* was never awaited")
def test_a_tool_whose_end_nobody_waits_for_counts():
    fuse, began = Fuse(Limits(max_tool_calls=3)), []

    async def work(number):
        began.append(number)

    async def session():
        send = fuse.tool(lambda number: asyncio.ensure_future(work(number)), name="send")
        with pytest.raises(FuseTripped, match="tool calls 3 reached the limit 3"):
            for number in range(20):
                send(number)  # started, and what it gives to wait for is thrown away
                gc.collect()
        await asyncio.sleep(0)

    asyncio.run(session())
    assert began == [0, 1, 2] and fuse.tool_calls == 3 and not fuse._open


# What a program gets ------------------------------------------------------------------------------------------

def test_calls_under_way_at_the_trip_give_their_results():
    fuse, sent = Fuse(Limits(max_steps=7)), []

    @fuse.watch
    async def ask(number):
        sent.append(number)
        await asyncio.sleep(0)
        return {**ANSWER, "number": number}

    async def session():
        return await asyncio.gather(*(ask(number) for number in range(50)), return_exceptions=True)

    answers = asyncio.run(session())
    assert [answer["number"] for answer in answers[:7]] == sent == [*range(7)]
    assert all(isinstance(answer, FuseTripped) and not answer.ran for answer in answers[7:])
    assert counts(fuse) == [(7, 7700, 0)] and fuse.refused_calls == 43


def test_tools_under_way_at_the_trip_give_their_results():
    fuse, ready, go = Fuse(Limits(max_tool_calls=3)), threading.Barrier(4), threading.Event()
    sent, told, refused = [], [], []

    @fuse.tool
    def send_email(to):
        sent.append(to)
        ready.wait(60)
        go.wait(60)
        return f"sent to {to}"

    def worker(to):
        try:
            told.append(send_email(to))
        except FuseTripped as stop:
            refused.append(getattr(stop, "ran", None))

    threads = [threading.Thread(target=worker, args=(number,)) for number in range(3)]
    for thread in threads:
        thread.start()
    try:
        ready.wait(60)  # three emails are under way
        worker("one too many")
    finally:
        go.set()
        for thread in threads:
            thread.join()
    assert sorted(told) == [f"sent to {number}" for number in range(3)] and refused == [False]
    assert len(sent) == fuse.tool_calls == 3 and fuse.refused_calls == 1


def test_the_call_whose_end_trips_the_fuse_is_told_and_no_other():
    fuse = Fuse(Limits(max_total_tokens=2000))

    @fuse.watch
    async def ask(seconds):
        await asyncio.sleep(seconds)
        return ANSWER

    async def session():
        slow = asyncio.ensure_future(ask(5))
        await ask(1)
        with pytest.raises(FuseTripped, match="total tokens 2200 reached the limit 2000") as stop:
            await ask(1)
        assert stop.value.ran  # its answer went over the budget
        assert await slow is ANSWER  # under way at the trip: its answer comes as always
        with pytest.raises(FuseTripped) as stop:
            await ask(1)
        assert not stop.value.ran

    in_virtual_time(session())
    assert counts(fuse) == [(3, 3300, 0)] and fuse.refused_calls == 1
    with pytest.raises(FuseTripped) as stop:
        fuse.record_llm(ANSWER)  # not announced, so it is known only from its end and cannot be refused
    assert stop.value.ran and counts(fuse) == [(4, 4400, 0)]
    with pytest.raises(FuseTripped) as stop:
        fuse.check()
    assert not stop.value.ran


def test_a_tool_tells_whether_it_ran():
    fuse = Fuse(Limits(max_no_progress=1))
    status = fuse.tool(lambda: "pending", name="status")
    assert status() == "pending"
    with pytest.raises(FuseTripped, match="1 call in a row brought nothing new: status") as stop:
        status()
    assert stop.value.ran and fuse.tool_calls == 2  # the loop rules look at the result, so the call that trips has run
    with pytest.raises(FuseTripped) as stop:
        status()
    assert not stop.value.ran and fuse.tool_calls == 2 and fuse.refused_calls == 1

    watching = Fuse(Limits(max_tool_calls=2), raise_on_trip=False)
    slow = watching.before_tool("slow")
    watching.after_tool(watching.before_tool("quick"), result=1)
    late = watching.before_tool("late")  # a fuse that stops would have refused it
    watching.after_tool(slow, result=2)  # began before the trip
    watching.after_tool(late, result=3)
    assert watching.report()["after_trip"]["tool_calls"] == 1 and watching.tool_calls == 3


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit, asyncio.CancelledError, GeneratorExit])
def test_the_fuse_does_not_take_the_place_of_a_cancelled_task_or_an_exit(error):
    fuse = Fuse(Limits(max_error_streak=1))

    @fuse.tool
    def interrupted():
        raise error

    with pytest.raises(error):
        interrupted()  # it trips the fuse, and the program still ends or the task is still cancelled
    assert fuse.tripped and fuse.trip.reason == "error_streak" and fuse.tool_calls == 1
    with pytest.raises(FuseTripped, match="1 tool error in a row") as stop:
        interrupted()
    assert not stop.value.ran and fuse.tool_calls == 1
    by_hand = Fuse(Limits(max_tool_calls=0), raise_on_trip=True)
    by_hand.after_tool("known only from its end", error=error())
    assert by_hand.tripped and by_hand.tool_calls == 1
    with pytest.raises(FuseTripped, match="tool calls 1 reached the limit 0"):
        by_hand.after_tool("known only from its end", error="as a text")


def test_a_task_that_is_cancelled_ends_as_cancelled():
    fuse = Fuse(Limits(max_error_streak=1))

    @fuse.tool
    async def slow():
        await asyncio.sleep(10)

    async def session():
        task = asyncio.ensure_future(slow())
        await asyncio.sleep(1)
        task.cancel()
        await asyncio.wait([task])
        return task.cancelled()

    assert in_virtual_time(session()) and fuse.tripped and (fuse.tool_calls, fuse.error_streak) == (1, 1)
