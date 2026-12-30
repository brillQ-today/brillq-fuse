"""Limits hold when calls run at the same time, in threads, asyncio tasks and teams of agents."""

from __future__ import annotations

import asyncio
import inspect
import threading

import pytest

from brillq_fuse import Fuse, FuseTripped, Limits, Usage

ANSWER = {"model": "m", "usage": {"prompt_tokens": 90, "completion_tokens": 50}}


def run_threads(count, work):
    def attempt(number):
        try:
            work(number)
        except FuseTripped:
            stopped.append(number)

    stopped: list[int] = []
    threads = [threading.Thread(target=attempt, args=(n,)) for n in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return stopped


@pytest.mark.parametrize("limits, same", [
    (Limits(max_tool_calls=5, max_identical_calls=None), False),
    (Limits(max_calls_per_tool={"work": 5}, max_identical_calls=None), False),
    (Limits(max_identical_calls=5, max_no_progress=None), True),
])
def test_threads_cannot_pass_a_call_limit_together(limits, same):
    fuse = Fuse(limits)
    ready = threading.Barrier(20)
    ran = []

    @fuse.tool
    def work(n):
        ran.append(n)
        threading.Event().wait(0.05)
        return len(ran)

    def attempt(number):
        ready.wait()
        work(0 if same else number)

    assert len(run_threads(20, attempt)) >= 15
    assert len(ran) == 5


def test_sub_agents_cannot_pass_a_shared_step_limit_together():
    team = Fuse(Limits(max_steps=3))
    ran = []

    async def agent(number):
        fuse = team.child(str(number))

        @fuse.watch
        async def ask():
            ran.append(number)
            await asyncio.sleep(0.01)
            return ANSWER

        await ask()

    async def session():
        return await asyncio.gather(*(agent(n) for n in range(10)), return_exceptions=True)

    results = asyncio.run(session())
    assert len(ran) == 3 and sum(isinstance(r, FuseTripped) for r in results) >= 7
    assert team.report()["steps"] == 3


def test_totals_add_up_across_threads():
    team = Fuse(Limits(), {"*": (1.0, 1.0)})

    def work(number):
        fuse = team.child(str(number))
        for n in range(200):
            fuse.before_llm()
            fuse.record_llm(usage=Usage(1000, 0), model=f"m{n}")
            fuse.before_tool("t", {"n": n})
            fuse.after_tool("t", {"n": n}, n)
            team.report()

    assert run_threads(8, work) == []
    report = team.report()
    assert report["steps"] == report["tool_calls"] == 1600
    assert report["usage"]["total_tokens"] == 1_600_000 and report["cost"] == pytest.approx(1.6)


def test_a_repeated_attempt_counts_once():
    fuse = Fuse(Limits(max_steps=2))
    for _ in range(5):
        fuse.before_llm()  # each attempt failed before there was a response
    fuse.record_llm(ANSWER)
    fuse.before_llm()
    fuse.record_llm(ANSWER)
    with pytest.raises(FuseTripped):
        fuse.before_llm()


def test_async_functions_are_guarded_until_they_finish():
    fuse = Fuse(Limits(max_error_streak=2, max_total_tokens=200))

    @fuse.tool
    async def fetch(url):
        raise TimeoutError(url)

    @fuse.watch
    async def ask():
        return ANSWER

    late = fuse.watch(lambda: ask.__wrapped__())
    assert inspect.iscoroutinefunction(fetch) and inspect.iscoroutinefunction(ask)

    async def session():
        await ask()
        assert fuse.usage.total_tokens == 140
        with pytest.raises(TimeoutError):
            await fetch("a")
        with pytest.raises(FuseTripped) as caught:
            await fetch("b")
        assert caught.value.trip.reason == "error_streak"
        other = Fuse(Limits(max_total_tokens=100))
        with pytest.raises(FuseTripped):
            await other.watch(late.__wrapped__)()
        assert other.usage.total_tokens == 140

    asyncio.run(session())


def test_cancelled_and_failed_calls_give_their_place_back():
    fuse = Fuse(Limits(max_tool_calls=1, max_steps=1))

    @fuse.tool
    async def slow():
        await asyncio.sleep(10)

    @fuse.watch
    async def ask(fail):
        if fail:
            raise ConnectionError
        return ANSWER

    @fuse.watch
    def broken():
        raise ConnectionError

    async def session():
        task = asyncio.create_task(slow())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert fuse.tool_calls == 0
        fuse.before_tool("slow", {})
        with pytest.raises(ConnectionError):
            await asyncio.create_task(ask(True))
        with pytest.raises(ConnectionError):
            broken()
        await ask(False)

    asyncio.run(session())
    assert fuse.steps == 1


def test_a_tool_whose_own_agent_trips_is_a_failed_call():
    outer = Fuse(Limits(max_error_streak=2))

    @outer.tool
    def sub_agent(task):
        Fuse(Limits(max_steps=0)).before_llm()

    with pytest.raises(FuseTripped) as caught:
        sub_agent(1)
    assert caught.value.trip.reason == "steps" and outer.tool_calls == 1 and not outer.tripped
    with pytest.raises(FuseTripped) as caught:
        sub_agent(2)
    assert caught.value.trip.reason == "error_streak"

    team = Fuse(Limits(max_total_tokens=100))

    @team.tool
    def member():
        team.child("m").record_llm(ANSWER)

    with pytest.raises(FuseTripped) as caught:
        member()
    assert caught.value.trip.reason == "total_tokens" and team.tool_calls == 0
