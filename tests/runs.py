"""Runs written by hand: legitimate ones, which nothing may stop, and loops, each with the call that has to be its last one.

A run is an endless row of calls: the tool, its arguments and what it returns. An exception in place of a result is an error."""

from __future__ import annotations

import random
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import count, cycle, islice

CALLS = 55  # so many calls of every legitimate run have to pass
WORDS = [first + last for first in ("al", "be", "co", "du", "en", "fi", "go", "hu") for last in ("ba", "de", "fo", "gu", "ka", "li", "mo", "nu")]
WAITING = "wait_for_job"  # the tool that may repeat itself


@dataclass
class Order:
    number: int
    lines: list[str] = field(default_factory=list)


class Array:
    """Like the arrays of numpy: == gives an array of answers, which is neither true nor false."""

    __hash__ = None

    def __init__(self, *values):
        self.values = list(values)

    def __eq__(self, other):
        return Array(*(mine == theirs for mine, theirs in zip(self.values, other.values, strict=True)))

    def __bool__(self):
        raise ValueError("the truth value of an array is ambiguous")


class Query:
    """An object whose text holds its address, so that it looks different every time."""

    def __init__(self, text):
        self.text = text


def rows(*runs):
    """Several endless runs one call after another."""
    for calls in zip(*runs, strict=False):
        yield from calls


def mixed(seed, *runs):
    """Several endless runs in random order."""
    rnd = random.Random(seed)
    while True:
        yield next(rnd.choice(runs))


def same(tool, args, result):
    return cycle([(tool, args, result)])


def each(tool, name, values, result="nothing found"):
    """The same tool with another argument in every call."""
    return ((tool, {name: value, "query": "order 77"}, result) for value in values)


def circle(length, letter="tool"):
    return cycle([(f"{letter}_{number}", {}, f"result {number}") for number in range(length)])


# Legitimate runs -----------------------------------------------------------------------------------------

def edits(test):
    """A program that is changed and tested again and again."""
    for version in count():
        yield "edit_file", {"path": "app.py", "text": f"version {version}"}, "ok"
        yield "run_tests", {}, test(version)


def retries(failures):
    """Every page comes after so many errors that pass."""
    errors = cycle([TimeoutError("no answer"), ConnectionError("reset"), OSError("503"), TimeoutError("429")])
    for page in count():
        for error in islice(errors, failures):
            yield "fetch", {"url": f"/{WORDS[page % 64]}"}, error
        yield "fetch", {"url": f"/{WORDS[page % 64]}"}, f"page {page}"


def reading_again():
    """Every file is read a second time, because the beginning of the conversation was cut off."""
    for name in WORDS[:27] * 2 + ["last"]:
        yield "read_file", {"path": name}, f"text of {name}"


def same_record():
    """The record of a customer is looked up before every answer."""
    for word in cycle(WORDS):
        yield "get_customer", {"id": 7}, {"name": "Ada", "plan": "S"}
        yield "search_manual", {"query": word}, f"about {word}"


def three_looks():
    """Nothing is done more than three times in a row without anything new."""
    for word in WORDS:
        yield from [("read_file", {"path": word}, f"text of {word}")] * 3


LEGITIMATE = {
    "a job that goes on": (("job_status", {"job": 7}, {"state": "running", "percent": step}) for step in count()),
    "a job that goes on slowly": (("job_status", {"job": 7}, f"{step // 4} of 100") for step in count()),
    "next page, without arguments": (("next_page", {}, [f"entry {page}"]) for page in count()),
    "pages by number": (("get_page", {"page": page}, [f"entry {page}"]) for page in count()),
    "the clock": (("now", {}, datetime(2026, 1, 1) + timedelta(minutes=minute)) for minute in count()),
    "a list that grows": (("get_order", {"id": 7}, Order(7, WORDS[:number])) for number in count()),
    "changes and tests, each with another result": edits(lambda version: f"{version} of 100 pass"),
    "changes and tests, which fail in the same way": edits(lambda version: "3 failed"),
    "changes and a check that finds nothing": edits(lambda version: "no problems"),
    "a file that is read after every change": rows(
        (("edit_file", {"path": "a.txt", "text": WORDS[number % 64] + str(number)}, None) for number in count()),
        (("read_file", {"path": "a.txt"}, WORDS[number % 64] + str(number)) for number in count())),
    "many files written": (("write_file", {"path": f"{word}.txt", "text": word}, "File written successfully.") for word in WORDS),
    "a check of many files": (("lint", {"path": f"src/{word}.py"}, "no problems") for word in WORDS),
    "numbered letters": (("send_email", {"customer": number}, "Email sent.") for number in count()),
    "rows deleted one by one": (("delete_row", {"id": number}, "Deleted 1 row.") for number in count()),
    "rows updated, each with a count": (("update_row", {"id": number, "paid": True}, {"rows_affected": 1}) for number in count()),
    "rows inserted, as a database says it": (("sql", {"text": f"INSERT INTO sizes VALUES ({number})"}, "Query OK, 1 row affected (0.01 sec)")
                                             for number in count()),
    "requests answered with a status": (("delete", {"url": f"/orders/{number}"}, 204) for number in count()),
    "requests that name no errors": (("book", {"seat": number}, {"success": True, "errors": []}) for number in count()),
    "numbered orders with few answers": (("get_state", {"order": number}, "sent out" if number % 7 else "open") for number in count()),
    "searches in other words": (("search", {"query": word}, []) for word in WORDS),
    "four retries before every success": retries(4),
    "one retry before every success": retries(1),
    "every file read twice": reading_again(),
    "the same record before every step": same_record(),
    "three looks at everything": three_looks(),
    "waiting for a job": same(WAITING, {"job": 7}, "still running"),
    "waiting for a job that fails to answer": same(WAITING, {"job": 7}, TimeoutError("no answer")),
}

# Loops ---------------------------------------------------------------------------------------------------

_time = datetime(2026, 1, 1, 12)
LOOPS = {
    # The same call with the same result: four times in a row nothing new, so the fifth call is the last one.
    **{f"the same result: {result!r:.40}": (same("status", {"order": 77}, result), 5) for result in (
        "pending", {"state": "pending", "days": 2}, [], {}, None, True, "ok", "", 0, "Error: 404", float("nan"), b"\x00\x01")},
    "the same write with the same arguments": (same("write_file", {"path": "a.txt", "text": "a"}, "ok"), 5),
    "a result that is made again every time": ((("get_order", {}, Order(7, ["pen"])) for _ in count()), 5),
    "a result whose text holds its address": ((("get_order", {}, Query("a")) for _ in count()), 5),
    "no arguments at all": (same("status", None, "pending"), 5),
    "a list as an argument, made again every time": ((("sum", {"items": [1, 2]}, 3) for _ in count()), 5),
    "a set as an argument": ((("find", {"tags": set(random.Random(number).sample(WORDS, 64))}, "none") for number in count()), 5),
    "an object as an argument": ((("find", {"order": Order(7, ["pen"])}, "none") for _ in count()), 5),
    "an array as an argument": ((("find", {"row": Array(1, 2)}, "none") for _ in count()), 5),
    "an argument whose text holds its address": ((("find", {"query": Query("a")}, "none") for _ in count()), 5),
    "arguments as JSON in another order": (cycle([("find", '{"a": 1, "b": 2}', "none"), ("find", '{"b":2,"a":1}', "none")]), 5),
    # A circle: at the latest when it comes round for the third time.
    "two in a circle": (circle(2), 6),
    **{f"{length} in a circle": (circle(length), 2 * length + 1) for length in (3, 4, 5, 6, 8, 10, 15, 25)},
    "one switches on what the other switches off": (cycle([("set", {"light": "on"}, "ok"), ("get", {}, "on"),
                                                           ("set", {"light": "off"}, "ok"), ("get", {}, "off")]), 9),
    "two agents that ask each other": (cycle([("ask_writer", {"text": "ready?"}, "ask the critic"), ("ask_critic", {"text": "ready?"}, "ask the writer")]), 6),
    "three agents with the same question": (rows(*[same("search", {"query": "price"}, "no hits")] * 3), 5),
    # Loops that are interleaved.
    "two that stand still, in turn": (rows(same("a", {}, 1), same("b", {}, 2)), 6),
    "circles of two and two": (rows(circle(2, "a"), circle(2, "b")), 9),
    "circles of two and three": (rows(circle(2, "a"), circle(3, "b")), 10),
    "circles of one and five": (rows(circle(1, "a"), circle(5, "b")), 14),
    "circles of three and five": (rows(circle(3, "a"), circle(5, "b")), 14),
    "circles of two, three and four": (rows(circle(2, "a"), circle(3, "b"), circle(4, "c")), 16),
    "circles in random order": (mixed(1, circle(2, "a"), circle(3, "b")), 10),
    "three circles in random order": (mixed(2, circle(1, "a"), circle(2, "b"), circle(3, "c")), 14),
    # An argument that changes and means nothing: twenty times in a row nothing new but other numbers.
    "a counter": (each("search", "attempt", count()), 21),
    "a page that is always empty": ((("get_page", {"page": page}, []) for page in count()), 21),
    "a time": (each("search", "at", (str(_time + timedelta(seconds=number)) for number in count())), 21),
    "a time with a zone": (each("search", "at", ((_time + timedelta(hours=number)).isoformat() + "Z" for number in count())), 21),
    "seconds since 1970": (each("search", "at", (1.7e9 + number + 0.25 for number in count())), 21),
    "a random id": (each("search", "id", (str(uuid.UUID(int=random.Random(number).getrandbits(128))) for number in count())), 21),
    "a random id without dashes": (each("search", "id", (f"{random.Random(number).getrandbits(128):032x}" for number in count())), 21),
    "a number deep inside": (each("search", "options", ({"paging": [{"offset": 10 * number}]} for number in count())), 21),
    "a number in a query": (each("sql", "text", (f"SELECT * FROM orders LIMIT 10 OFFSET {number}" for number in count()), "0 rows"), 21),
    "a number in an address": (each("fetch", "url", (f"https://example.com/list?page={number}" for number in count()), "404"), 21),
    "a write that changes nothing": (each("update_row", "id", count(), "0 rows updated"), 21),
    "a record that is never there": ((("get_row", {"id": number}, {}) for number in count()), 21),
    "a counter that stands still every second time": (each("search", "attempt", (number // 2 for number in count())), 41),
    "two counters in turn": (rows(each("a", "n", count()), each("b", "n", count())), 22),
    # Errors: five in a row. In between, what is known does not make them pass.
    "the same call fails": (same("fetch", {"url": "/a"}, OSError("404")), 5),
    "every call fails, each with other arguments": ((("fetch", {"url": word}, OSError("404")) for word in WORDS), 5),
    "every call fails, each in another way": ((("fetch", {"url": "/a"}, OSError(word)) for word in WORDS), 5),
    "two tools fail in turn": (rows(same("a", {}, OSError("404")), same("b", {}, TimeoutError())), 5),
    "every second call fails and the others stand still": (rows(same("a", {}, OSError("404")), same("b", {}, "none")), 10),
    # A loop after honest work, and one with a declared tool in it.
    "a loop after thirty good calls": ((call for part in (islice(LEGITIMATE["pages by number"], 0), (("get_page", {"page": page}, page) for page in range(30)),
                                                           same("get_page", {"page": 30}, "the end")) for call in part), 35),
    "a loop around a tool that may repeat itself": (rows(same(WAITING, {}, "still running"), same("status", {}, "pending")), 10),
    "changes that come round again": ((call for version in cycle("abc") for call in (("edit", {"text": version}, "ok"), ("test", {}, f"{version} fails"))), 13),
    "a queue that turns": ((("next", {}, list(queue)) for queue in [deque(WORDS[:3])] for _ in count() if not queue.rotate()), 7),
}
