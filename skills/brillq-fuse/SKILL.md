---
name: brillq-fuse
description: Add budget limits and loop protection to an AI agent with the brillq-fuse library. Use when building or fixing an agent loop, when an agent repeats tool calls, runs too long or costs too much, or when asked to cap tokens, cost, time or steps of a run.
license: Apache-2.0
compatibility: Requires Python 3.10+ and the brillq-fuse package (pip install git+https://github.com/brillQ-today/brillq-fuse).
---

# Protecting an agent loop with brillq-fuse

## Steps

1. Find the agent loop: the place where the model is called and where tools are executed.
2. Create one `Fuse` per run with limits that fit the task:
   ```python
   from brillq_fuse import Fuse, FuseTripped, Limits
   fuse = Fuse(Limits(max_total_tokens=200_000, max_steps=40, max_seconds=600))
   ```
   Add `max_cost` only together with a price table taken from the provider's current price list. Never invent prices. Without the table, `max_cost` is refused.
3. Before every model call run `fuse.before_llm()`; after it run `fuse.record_llm(response)`.
4. Around every tool call run `fuse.before_tool(name, args)` and `fuse.after_tool(name, args, result)` (or `error=exc`), or decorate tool functions with `@fuse.tool`.
5. Catch `FuseTripped` at the top of the run. Stop the run, keep the partial result, and report `stop.trip.reason` and `stop.trip.message` to the user.
6. For sub-agents use `fuse.child("name", Limits(...))` so all of them share the parent budget.
7. Optionally add `fuse.budget_note()` to the system prompt each turn.

## Choosing limits

- Start from a recorded run: `brillq-fuse replay run.jsonl --max-steps 30` shows where the run would stop and what that could save. It is a replay, so report the figure as a potential saving, not as one made in production.
- If the agents of the run worked in parallel, the recording needs the time at which each call began and ended: a trace has both, in JSON Lines they are `"start"` and `"time"`.
- Keep `max_identical_calls` low (3 or 4) unless a tool is meant to be polled; for polling tools rely on `max_no_progress` instead.
- An agent that talks with people looks up the same record again although the run goes well. Give it higher limits, such as `max_no_progress=4` and `max_identical_calls=6`.
- `max_error_streak` of 3 to 5 stops runs against a broken service.

## Checking the work

Write a test that feeds the fuse a fake run with a loop (the same tool call with the same arguments) and confirm it raises `FuseTripped` with reason `identical_calls` or `cycle`.

## Show the result to a person

Save it as a page with a picture on top, one file that works offline, and give the person its path:

```bash
brillq-fuse replay run.jsonl --report run.html
```

A name ending in `.svg` saves the picture alone.
