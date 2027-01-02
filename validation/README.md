# Does brillQ Fuse stop the right runs?

**The data and the labels come from others. brillQ ran the measurement. The script in this folder repeats it.**

## Data

Recorded runs of real models that use tools. The authors recorded whether each run did its task.

- [tau-bench](https://github.com/sierra-research/tau-bench) (Yao et al., [2024](https://arxiv.org/abs/2406.12045), MIT licence, commit `59a200c`): 1,980 runs of two models that serve customers of an airline and a shop.
- [tau2-bench](https://github.com/sierra-research/tau2-bench) (Barres et al., [2025](https://arxiv.org/abs/2506.07982), MIT licence, commit `4f821cf`): 4,448 runs of four models for an airline, a shop and a phone company.
- [AgentDojo](https://github.com/ethz-spylab/agentdojo) (Debenedetti et al., [NeurIPS 2024](https://openreview.net/forum?id=m1YYAQjO3w), MIT licence, commit `089ed46`): 2,123 runs of 22 models, those without an attack.

Runs in which people marked errors.

- [TRAIL](https://github.com/patronus-ai/trail-benchmark) (Deshpande et al., [2025](https://arxiv.org/abs/2505.08638), MIT licence, commit `0ffbed9`): 148 runs, 42 of them marked "Resource Abuse", a tool called too often.
- [MAST](https://github.com/multi-agent-systems-failure-taxonomy/MAST) (Cemri et al., [2025](https://arxiv.org/abs/2503.13657), no licence stated, commit `a70542e`): 61 runs, 7 of them marked "Step repetition".

## Method

- Each run is replayed through `brillq_fuse.replay` with the default limits. It counts as **stopped** when a loop rule trips: four calls in a row that bring nothing the run has not seen, one of them for the third time, or five errors in a row. The rule for calls that differ only in numbers tripped in no run.
- **Two halves.** A hash of the task puts every run into one of two halves. The limits were chosen, and single runs were read, in one of them. The figures on this page are from the other half, measured with the final rules. `results.json` has both.
- **Three others to compare with.** *Three in a row* stops at the same call with the same arguments three times in a row. *Step limit* is the lowest limit on model calls that stops no more runs of a source than Fuse does. It is chosen afterwards for each source, which a user cannot do. *DetectLoops* is the loop detector of Pydantic AI, [see below](#compared-with-pydantic-ai).
- Code that an agent writes and runs counts as a tool call. tau2-bench and TRAIL recorded tokens. For the others they are estimated: four characters are one token, and every model call reads all that came before it.

## Results

With 95% confidence intervals (Wilson; for tokens a ratio estimate over runs).

| Default limits | Fuse | DetectLoops | Three in a row | Step limit | Runs |
|---|---|---|---|---|---|
| **Successful runs stopped** (fewer is better) | 1.4% [1.0, 2.0] | 4.1% [3.4, 5.0] | 1.6% [1.2, 2.2] | 1.3% [0.9, 1.8] | 2,577 |
| – tau-bench | 0.0% [0.0, 0.6] | 0.3% [0.1, 1.2] | 0.2% [0.0, 0.9] | 0.0% [0.0, 0.6] | 624 |
| – tau2-bench | 2.5% [1.8, 3.4] | 6.9% [5.7, 8.4] | 2.6% [1.9, 3.6] | 2.2% [1.6, 3.1] | 1,456 |
| – AgentDojo | 0.2% [0.0, 1.1] | 0.6% [0.2, 1.8] | 0.6% [0.2, 1.8] | 0.2% [0.0, 1.1] | 497 |
| **Failed runs stopped** (more is better) | 6.5% [5.5, 7.7] | 10.5% [9.1, 11.9] | 3.7% [2.9, 4.6] | 5.8% [4.9, 7.0] | 1,885 |
| – tau-bench | 0.7% [0.2, 2.1] | 0.5% [0.1, 1.7] | 0.2% [0.0, 1.3] | 0.0% [0.0, 0.9] | 420 |
| – tau2-bench | 11.1% [9.3, 13.1] | 18.4% [16.1, 20.8] | 6.2% [4.9, 7.9] | 10.2% [8.5, 12.2] | 1,040 |
| – AgentDojo | 1.2% [0.5, 2.7] | 0.9% [0.4, 2.4] | 0.7% [0.2, 2.1] | 0.9% [0.4, 2.4] | 425 |
| **Tokens of failed runs after the stop** (more is better) | | | | | |
| – tau-bench, estimated | 0.3% [0.0, 0.8] | 0.1% [0.0, 0.3] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 420 |
| – tau2-bench, recorded | 25.8% [20.4, 31.2] | 31.5% [26.3, 36.7] | 8.5% [5.0, 11.9] | 20.7% [15.7, 25.7] | 1,040 |
| – AgentDojo, estimated | 5.5% [0.0, 11.6] | 6.3% [0.0, 13.3] | 2.7% [0.0, 6.1] | 2.2% [0.1, 4.2] | 425 |

- Fuse stops about as many successful runs as three equal calls in a row, and nearly twice as many failed ones. Most loops are not one call again and again: in 126 of the 153 runs that were stopped because nothing new came, the row held two to six different calls.
- A step limit chosen with hindsight comes close. Fuse needs no such choice, and more of the tokens of failed runs come after its stop.

Loops marked by people. There are 19 such runs in TRAIL and 2 in MAST, too few to tell the four ways apart.

| | Fuse | DetectLoops | Three in a row | Step limit |
|---|---|---|---|---|
| TRAIL: stopped runs that are marked | 2 of 2 | 4 of 4 | 3 of 3 | 2 of 2 |
| TRAIL: marked runs that are stopped | 2 of 19 | 4 of 19 | 3 of 19 | 2 of 19 |
| MAST: stopped runs that are marked | 1 of 2 | 2 of 5 | 2 of 3 | 1 of 2 |
| MAST: marked runs that are stopped | 1 of 2 | 2 of 2 | 2 of 2 | 1 of 2 |

## Compared with Pydantic AI

[Pydantic AI](https://github.com/pydantic/pydantic-ai) has two things that can end such a run. `UsageLimits` (`pydantic-ai-slim` 2.85.0) counts: by default a run may make 50 model calls. `DetectLoops` (`pydantic-ai-harness` 1.1.0) looks for loops in the last ten tool calls: a call that brings the same result three times, two calls in turn three times, one call five times, and also answers that repeat themselves.

Both have the limits they have by default. An agent whose model is a function makes the recorded calls, and its tools give back the recorded results ([`detect_loops.py`](detect_loops.py)). `DetectLoops` is set to stop the run (`action="error"`). By default it only tells the model about the loop, and a recording cannot show what a model makes of that.

With Pydantic AI a program usually starts another run for every message of a customer, and `DetectLoops` counts within one run. The last two columns therefore begin to count again with every message. Fuse does that if each message gets a child fuse of its own.

| | Fuse | DetectLoops | 50 model calls | Fuse, for each message | DetectLoops, for each message |
|---|---|---|---|---|---|
| Successful runs stopped | 1.4% [1.0, 2.0] | 4.1% [3.4, 5.0] | 0.0% [0.0, 0.1] | 0.7% [0.4, 1.1] | 2.0% [1.5, 2.6] |
| Failed runs stopped | 6.5% [5.5, 7.7] | 10.5% [9.1, 11.9] | 1.6% [1.1, 2.3] | 2.4% [1.8, 3.2] | 5.1% [4.2, 6.2] |
| Tokens of failed runs after the stop, tau2-bench | 25.8% [20.4, 31.2] | 31.5% [26.3, 36.7] | 11.9% [8.0, 15.9] | 19.0% [13.5, 24.6] | 23.6% [18.1, 29.1] |

- **The two find much the same loops, and differ in how soon they stop.** `DetectLoops` stops 152 of the 160 runs that Fuse stops, and 151 more. It acts on the third equal call, Fuse on the fifth. So it stops more failed runs, and nearly three times as many successful ones. With `max_no_progress=2` Fuse acts on the third equal call too, and stops 10.6% [9.3, 12.1] of the failed and 3.7% [3.0, 4.5] of the successful runs.
- **Fuse has an advantage here.** Its limits were chosen on the other half of the same collections, those of `DetectLoops` were not.

## Where the stops come from

142 of the 160 stops in the first table are two small models at the phone company of tau2-bench. All other runs together: 3 of 2,336 successful ones and 15 of 1,574 failed ones.

- **gpt-4.1-mini:** 17.6% [11.8, 25.5] of its successful runs there are stopped and 53.5% [45.7, 61.1] of its failed ones. In one failed run, from the half that was read, it asked for the same customer, line and device in turn, 26 times over. Fuse stops it before 73 of its 94 model calls.
- **o4-mini:** 10.7% [6.3, 17.4] of its successful runs and 15.6% [10.7, 22.1] of its failed ones. It reads the same record again while it talks with the customer, whether the run goes well or not. Here a repeat says almost nothing about the outcome.

All 24 successful runs that were stopped in the half that was read had really repeated themselves and then found their way. One searched for the same flight six times, found none each time, and then handed the customer over to a person, which was right.

A higher limit stops fewer runs of both kinds: with `max_no_progress=8` 0.7% [0.4, 1.1] of the successful and 3.4% [2.7, 4.4] of the failed ones.

## What Fuse misses

- **Most failed runs do not loop.** 1,438 of the 1,885 never make the same call twice, and 1,762 are not stopped. Fuse limits waste, it does not find wrong answers.
- **The same question in other words.** 17 of the 19 marked runs of TRAIL are not stopped. In 13 of them no call was ever made twice with the same arguments. In the half that was read, one agent put the same search in one wording after another. Another called `page_down` with `{"page_down": ""}` and then with `{"page_down": {}}`: the same mistake to a person, two different calls to Fuse.

## Limits

- The runs were recorded without Fuse, so the tokens after the stop are a potential saving, not one made in production. What an agent or its caller would do after a stop, and what that would cost, is not measured.
- Many runs are trials of the same tasks by the same models, so the true uncertainty is larger than the intervals say. The same models and customers' problems are in both halves, only the tasks differ.
- "Resource Abuse" in TRAIL is wider than a loop. It also covers searches that are only alike.
- The logs of MAST hold no tool results, so a call counts as repeated when its arguments are the same. Some hold several attempts. Each attempt got a fuse of its own, the mark is for the whole log. Lines that the logger wrote several times are counted once.
- The customers in tau2-bench are simulated and use tools of their own. Those calls are left out.
- In AgentDojo a few long runs hold most of the estimated tokens of failed runs. In the half that was read 44.1% of them come after the stop, here 5.5%.
- No run in these collections waits for a job or retries a service that is down, so the figures say nothing about `may_repeat` and little about `max_error_streak`.
- Budgets for tokens, cost and time are not measured. They are sums with limits that every user sets.

## Repeat it

```bash
pip install -e . -r validation/requirements.txt
python validation/run.py          # downloads 70 MB, takes about two minutes, writes results.json
python validation/run.py --check  # exit code 1 if the figures differ from results.json
```

Every figure that was measured stands in `results.json`, or is a sum of figures there, and a test compares this page with it. `--cases FILE` writes what happened in every run, with its calls and the reason of the stop. Without the packages of `requirements.txt`, `--check` leaves `DetectLoops` out and says so.
