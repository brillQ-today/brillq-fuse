<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/result-dark.svg">
    <img src="docs/result-light.svg" alt="A replay of a recorded run that loops: a stop at event 8 of 82 would save 97% of the cost" width="100%">
  </picture>
</p>

<h1 align="center">brillQ Fuse</h1>

<p align="center"><b>A circuit breaker for AI agents that loop or overspend.</b></p>

<p align="center">
  <a href="https://github.com/brillQ-today/brillq-fuse/actions/workflows/ci.yml"><img alt="Status of the tests on Linux, macOS and Windows" src="https://img.shields.io/github/actions/workflow/status/brillQ-today/brillq-fuse/ci.yml?branch=main&style=flat-square&labelColor=2A2F35&logo=github&logoColor=white&label=tests%20on%20Linux%20%C2%B7%20macOS%20%C2%B7%20Windows"></a>
  <a href="https://github.com/brillQ-today/brillq-fuse/tree/coverage"><img alt="Share of the code that the tests run" src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FbrillQ-today%2Fbrillq-fuse%2Fcoverage%2Fbadge.json&style=flat-square&labelColor=2A2F35"></a>
  <a href="validation/README.md"><img alt="Status of the measurement on data made by others" src="https://img.shields.io/github/actions/workflow/status/brillQ-today/brillq-fuse/validation.yml?branch=main&style=flat-square&labelColor=2A2F35&logo=github&logoColor=white&label=measured%20on%20data%20of%20others"></a>
  <br>
  <img alt="Python 3.10 or newer" src="https://img.shields.io/badge/python-3.10%2B-C9971C?style=flat-square&labelColor=2A2F35&logo=python&logoColor=white">
  <img alt="No dependencies" src="https://img.shields.io/badge/dependencies-none-C9971C?style=flat-square&labelColor=2A2F35">
  <img alt="stops: loops · budgets · error streaks" src="https://img.shields.io/badge/stops-loops%20%C2%B7%20budgets%20%C2%B7%20error%20streaks-C9971C?style=flat-square&labelColor=2A2F35">
  <a href="LICENSE"><img alt="Licence: Apache 2.0" src="https://img.shields.io/badge/licence-Apache%202.0-C9971C?style=flat-square&labelColor=2A2F35"></a>
</p>

<p align="center">
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-every-result-is-a-picture">Pictures and reports</a> ·
  <a href="#-side-by-side">Side by side</a> ·
  <a href="#-measured-on-data-made-by-others">Measured</a> ·
  <a href="#-usage">Usage</a> ·
  <a href="#-the-brillq-family">The brillQ family</a>
</p>

<table>
  <tr>
    <td width="50%" valign="top"><b>🔌 Trips before the money is gone</b><br>Limits for tokens, cost, time, steps and tool calls, checked before the next call is made.</td>
    <td width="50%" valign="top"><b>🔁 Sees loops, not only totals</b><br>The same call again, a cycle of calls, results that never change, tools that keep failing.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><b>👥 One budget for a whole team</b><br>Every sub-agent has its own limits, and all of them draw on one shared budget.</td>
    <td width="50%" valign="top"><b>⏪ Replays yesterday</b><br>Run a recorded log or an OTLP trace through the fuse and see what it could have saved, also when agents worked in parallel.</td>
  </tr>
</table>

## 🚀 Quick start

```bash
pip install git+https://github.com/brillQ-today/brillq-fuse
brillq-fuse demo
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/demo-dark.svg">
    <img src="docs/demo-light.svg" alt="brillq-fuse demo: the command is typed, then its real output appears" width="100%">
  </picture>
</p>

The demo runs in about a second on built-in sample data, with no API key, no network and no configuration, and the animation shows its real output. The run is a recorded example with example prices; the saving is a potential one, computed by replaying it. If the command is not found, `python -m brillq_fuse demo` does the same.

## 🎨 Every result is a picture

`--report FILE` saves the result as a page you can send to anyone: the animated picture first, then the details in tables. It is one file that works offline, runs no scripts, loads nothing and follows the light or dark setting of the reader. A name ending in `.svg` saves the picture alone, ready for a README or a pull request.

```bash
brillq-fuse replay run.jsonl --max-cost 0.75 --prices prices.json --report run.html
brillq-fuse demo --report demo.html
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/more-dark.svg">
    <img src="docs/more-light.svg" alt="A replay of a second run: four researchers at the same time, stopped by a cost limit. Three calls are under way at the stop and count as spent; what had not begun, 56% of the cost, could be saved." width="100%">
  </picture>
</p>

<p align="center"><sub>A second run: four researchers work at the same time until a cost limit stops them. Three calls are under way at the stop and count as spent, so only what had not begun could be saved. Both pictures on this page are drawn by the tool from a real result.</sub></p>

## 🆚 Side by side

| | A step limit | A spending cap on the API key | brillQ Fuse |
|---|:---:|:---:|:---:|
| Stops a run that goes on forever | ✅ | ✅ | ✅ |
| Limit for one run, not for the whole account | ✅ | — | ✅ |
| Counts tokens and cost | — | ✅ | ✅ |
| Notices repeated calls, cycles and no progress | — | — | ✅ |
| Notices tools that fail again and again | — | — | ✅ |
| Shared budget for sub-agents | — | — | ✅ |
| Tells the model what is left | — | — | ✅ |
| Shows what a limit could have saved on past runs | — | — | ✅ |

## 📏 Measured on data made by others

<p align="center">
  <picture>
    <source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="docs/measured-phone-dark.svg">
    <source media="(max-width: 700px)" srcset="docs/measured-phone-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/measured-dark.svg">
    <img src="docs/measured-light.svg" alt="24 of 100 tokens of failed runs come after its stop. A replay of recorded runs: a potential saving. Tokens of failed runs after the stop (1,920 runs of customer service agents): brillQ Fuse, default limits 24.1%, three equal calls in a row 8.0%. Failed runs stopped (3,670 runs from three collections): brillQ Fuse, default limits 6.4%, three equal calls in a row 3.5%. Successful runs stopped by mistake (4,881 runs from the same collections): brillQ Fuse, default limits 1.9%, three equal calls in a row 1.5%. Missed: runs that fail without going in circles, and repeats that are not exact." width="100%">
  </picture>
</p>

[tau-bench](https://github.com/sierra-research/tau-bench), [tau2-bench](https://github.com/sierra-research/tau2-bench) and [AgentDojo](https://github.com/ethz-spylab/agentdojo) hold 8,551 recorded runs of real models that use tools, and say for every run whether it did its task. brillQ Fuse replayed them with its default limits.

- **Runs that go in circles are few, and expensive.** Of the failed runs 6.4% are stopped. In tau2-bench, where the tokens were recorded, 24.1% of all tokens of failed runs come after the stop; with a rule that waits for three equal calls in a row it is 8.0%. This is a potential saving: the runs were recorded without a fuse, and what a program does after a stop, such as another attempt, has a cost of its own.
- **A repeat is not always a mistake.** Of the successful runs 1.9% are stopped too: the agent had repeated itself and would still have found its way. An agent that talks with people looks up the same record again and needs higher limits.
- **What it misses** is every failed run that never repeats itself, and that is most of them. A fuse limits waste, it does not find wrong answers. More in [validation/README.md](validation/README.md).

brillQ ran the measurement; the data and the labels are the work of others. [GitHub repeats it](https://github.com/brillQ-today/brillq-fuse/actions/workflows/validation.yml) after every change of the code, and so can you: `python validation/run.py --check`. If you try the library on data of your own, [tell us what came out](https://github.com/brillQ-today/brillq-fuse/issues/new?template=2-measurement.yml), good or bad.

## 💡 In plain words

Agents fail expensively. A model asks for the same search again and again, two tools call each other in a circle, a job keeps answering "pending", a flaky API fails twenty times in a row, or the conversation grows until every call costs more than the last. Most frameworks only count steps, so a run like that can burn a large budget before anyone notices.

brillQ Fuse is a circuit breaker for agent runs. It watches every model call and tool call and stops the run as soon as a rule is broken: a budget for tokens, cost, time or steps, the same call repeated with the same arguments, a cycle, a call that keeps returning the same result, or a streak of errors. Checks run before the expensive call where possible, so the wasted call is never made, and sub-agents can share one budget.

Use it in every agent that runs unattended. A recorded run can be replayed to see where the fuse would have stopped it and how much that could have saved.

## ✨ What it does

The rules:

| Rule | Trips when |
|---|---|
| token budgets | input, output or total tokens exceed the limit |
| cost budget | the cost from your price table exceeds the limit |
| time budget | the run takes longer than the limit |
| steps | the next model call would exceed the number of allowed calls |
| tool calls | the next tool call would exceed the total or the limit for that tool |
| context size | one call sends more input tokens than allowed |
| identical calls | the same tool would run again with the same arguments too many times |
| cycles | a sequence such as `open -> close -> open -> close` repeats |
| no progress | the same call returns the same result several times in a row, with no other call in between |
| error streak | tools fail several times in a row |

Budget and loop checks run **before** a call where possible, so the expensive call is not made. A child fuse gives each sub-agent its own limits while all of them count toward one shared budget.

## 📦 Install

```bash
pip install git+https://github.com/brillQ-today/brillq-fuse
```

Python 3.10 or newer, no dependencies.

Run `brillq-fuse` without arguments for an overview and `brillq-fuse --help` for every option. Output is coloured on a terminal (set `NO_COLOR=1` to switch that off). Wrong input gets a one-line message and exit code 2, not a traceback.

## 📖 Usage

```python
from brillq_fuse import Fuse, FuseTripped, Limits

fuse = Fuse(
    Limits(max_total_tokens=200_000, max_cost=2.00, max_seconds=600, max_steps=40),
    prices={"gpt-5*": (1.25, 10.00, 0.125)},  # example: input, output, cached input per 1M tokens
)

@fuse.tool
def search(query: str) -> str:
    ...

try:
    while not done:
        fuse.before_llm()
        response = client.responses.create(model="gpt-5", input=messages)
        fuse.record_llm(response)               # usage is read from the response
        ...                                     # run the tools the model asked for
except FuseTripped as stop:
    print(stop.trip.reason, stop.trip.message)  # for example "cycle", "cost"
```

Usage is read from OpenAI (Chat Completions and Responses), Anthropic, Gemini and Amazon Bedrock responses, as SDK objects or plain dicts, and normalized so that input tokens include cached tokens and output tokens include reasoning tokens. Prices are never built in, because they change: put the numbers from your provider's price list in the table, with glob patterns for model families. `max_cost` needs that table. A model without a price, or a response without usage, cannot count toward a budget: the fuse warns about it once and lists it in the report.

### Tools in any framework

```python
fuse.before_tool("send_email", {"to": "a@example.com"})   # may raise FuseTripped
result = send_email(...)
fuse.after_tool("send_email", {"to": "a@example.com"}, result)   # or error=exception
```

Call these two from the tool hooks of your agent framework, or decorate tool functions, plain or async, with `@fuse.tool` (and the function that calls the model with `@fuse.watch`). A fuse can be used from several threads and asyncio tasks: a call that has started counts toward the limits on calls until `after_tool` closes it, so calls made at the same time cannot pass a limit together.

### Shared budget for a team of agents

```python
team = Fuse(Limits(max_cost=5.00), prices={"gpt-5*": (1.25, 10.00, 0.125)})  # example prices
researcher = team.child("researcher", Limits(max_steps=30))
writer = team.child("writer", Limits(max_total_tokens=150_000))
```

### Tell the model its budget

```python
system_prompt += "\n" + fuse.budget_note()
# Remaining budget for this task: 151,250 tokens, 1.12 in cost, 24 model calls. Plan to finish within it.
```

### Report instead of raising

`Fuse(..., raise_on_trip=False, on_trip=callback)` records the trip and lets your code decide. `on_warn` is called once per budget when 80% (`warn_at`) is used. `fuse.report()` returns usage per model and per tool, cost, elapsed time and the trip.

## ⏪ Replay a past run

How much could the limits have saved? Replay a recorded run:

```bash
brillq-fuse replay run.jsonl --max-cost 1.5 --prices prices.json
brillq-fuse replay trace.json --max-error-streak 3 --json   # OTLP JSON trace
```

```text
A replay of 13 events. The fuse would stop the run at event 6: search returned the same result 3 times in a row.
Spent with the fuse: 3 model calls, 3 tool calls, 3,300 tokens, cost 0.0042.
Potential saving: 4 model calls, 3 tool calls, 4,400 tokens, cost 0.0056.
```

Input is either JSON Lines (`{"type": "llm", "model": ..., "usage": {...}}` and `{"type": "tool", "name": ..., "args": ..., "result": ..., "error": ...}`) or an OpenTelemetry trace exported as OTLP JSON with the GenAI semantic conventions.

**Calls that overlap.** Agents may work in parallel: every call begins and ends in the replay when it did in the run. A call counts when it ends. When the fuse trips, no further call begins. What is under way still ends and counts as spent, because it has been sent and is paid for. Traces hold the times; in JSON Lines give them as `"start"` and `"time"` (the end), in seconds since the start of the run.

**Potential and real savings.** They are two different things, and the tool never mixes them:

| | What it shows |
|---|---|
| A replay | a **potential** saving: what the limits would have spared in this recorded run if the program had ended it at the stop |
| A fuse in production | what **was spent** until the stop, in `fuse.report()`. It names no saving, because nobody can know what the calls that it stopped would have cost |

To measure what the limits save in production, give your agent the same tasks with and without them and compare the cost.

## 🤖 Agent Skill

`skills/brillq-fuse/SKILL.md` teaches a coding agent to add a fuse to an agent loop and to choose sensible limits. Copy the folder into your agent's skills directory.

## ⚠️ Limitations

- Time is checked when an event is recorded; there is no background timer that interrupts a call in progress.
- Loop rules compare tool arguments exactly (after JSON normalization). Arguments that differ only by a timestamp or a random id do not count as identical.
- Token, cost and time budgets are checked before a call and again when it is recorded. One call, or several calls running at the same time, can go past them; the next call is stopped.
- Loop rules look at one fuse: a cycle between two sub-agents with a child fuse each is not detected.
- Token counts come from the provider's response. Streaming responses must be recorded once, with the final usage.
- A recording that does not say when calls began is replayed as if each had waited for the one before it. If some of them ran in parallel, the saving can come out too high.

## 🧰 The brillQ family

Ten small tools for people who build with AI agents. Each works on its own, has no dependencies and shows its result as a picture.

| | |
|---|---|
| [brillQ Playbook](https://github.com/brillQ-today/brillq-playbook) | ten skills that teach coding agents to build agent systems |
| [brillQ Probe](https://github.com/brillQ-today/brillq-probe) | an MCP server seen the way an agent sees it |
| [brillQ Schema](https://github.com/brillQ-today/brillq-schema) | one JSON Schema for every model provider |
| [brillQ Digest](https://github.com/brillQ-today/brillq-digest) | tables and time series in a few hundred tokens |
| [brillQ Patch](https://github.com/brillQ-today/brillq-patch) | applies the patches models actually write |
| [brillQ Flow](https://github.com/brillQ-today/brillq-flow) | stops prompt injection at the tool call |
| [brillQ Ledger](https://github.com/brillQ-today/brillq-ledger) | approvals, exactly-once actions and budgets |
| **brillQ Fuse** | a circuit breaker for runs that loop or overspend |
| [brillQ Signal](https://github.com/brillQ-today/brillq-signal) | checks agent traces against the OpenTelemetry conventions |
| [brillQ Culprit](https://github.com/brillQ-today/brillq-culprit) | finds the step that broke a failed run |

## 🤝 Quality, security and contributions

| | |
|---|---|
| **Tests** | [run on GitHub](https://github.com/brillQ-today/brillq-fuse/actions/workflows/ci.yml) after every change and every week: Linux with Python 3.10 to 3.15, Windows and macOS with Python 3.13, together with checks of types and style |
| **The family** | [one agent that uses all ten](https://github.com/brillQ-today/brillQ-today/tree/main/integration): after every push this library [runs together with the nine others](https://github.com/brillQ-today/brillq-fuse/actions/workflows/family.yml) |
| **Coverage** | [a public page](https://github.com/brillQ-today/brillq-fuse/tree/coverage) shows for every file which lines and branches the tests run |
| **Validation** | [validation/](validation/README.md): the library measured on data and labels made by others, with what it misses; [repeated on GitHub](https://github.com/brillQ-today/brillq-fuse/actions/workflows/validation.yml) after every change of the code |
| **Security** | [SECURITY.md](SECURITY.md): what the library touches, its known limits, and how to report a vulnerability |
| **Contributions** | [CONTRIBUTING.md](CONTRIBUTING.md): where to start, how to set up, and what we look for |
| **Citation** | [CITATION.cff](CITATION.cff), also behind "Cite this repository" on GitHub |

## 📄 Licence

Apache License 2.0. Copyright 2026 brillQ sp. z o.o. The fonts in the reports (Poppins, Caveat, JetBrains Mono) are under the SIL Open Font License 1.1.

Contact: hello@brillq.today

## 🔗 Links

- [brillq.today](https://brillq.today)
