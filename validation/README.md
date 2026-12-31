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

- Each run is replayed through `brillq_fuse.replay` with the default limits. It counts as **stopped** when a loop rule trips: a fifth identical call, the same result three times in a row, a cycle of calls three times, or five errors in a row.
- Two baselines. **Three in a row** stops at the same call with the same arguments three times in a row. **Step limit** is the lowest limit on model calls that stops no more runs of a source than Fuse does. It is chosen afterwards for each source, which a user cannot do.
- Code that an agent writes and runs counts as a tool call. tau2-bench and TRAIL recorded tokens. For the others they are estimated: four characters are one token, and every model call reads all that came before it.
- The plan was committed before any run was replayed. Single runs were read in one half only, chosen by a hash of the task. That led to no correction of the library, so the figures are from all runs. `results.json` also has the halves.

## Results

With 95% confidence intervals (Wilson; for tokens a ratio estimate over runs).

| Default limits | Fuse | Three in a row | Step limit | Runs |
|---|---|---|---|---|
| **Successful runs stopped** (lower is better) | 1.9% [1.5, 2.3] | 1.5% [1.2, 1.9] | 1.1% [0.9, 1.5] | 4,881 |
| – tau-bench | 0.2% [0.0, 0.6] | 0.2% [0.0, 0.6] | 0.0% [0.0, 0.3] | 1,183 |
| – tau2-bench | 3.2% [2.6, 4.0] | 2.5% [1.9, 3.1] | 2.1% [1.6, 2.7] | 2,528 |
| – AgentDojo | 0.7% [0.3, 1.3] | 0.7% [0.3, 1.3] | 0.3% [0.1, 0.8] | 1,170 |
| **Failed runs stopped** (higher is better) | 6.4% [5.7, 7.3] | 3.5% [2.9, 4.1] | 6.3% [5.6, 7.2] | 3,670 |
| – tau-bench | 1.3% [0.7, 2.3] | 0.1% [0.0, 0.7] | 0.0% [0.0, 0.5] | 797 |
| – tau2-bench | 10.9% [9.6, 12.4] | 5.9% [5.0, 7.1] | 11.0% [9.7, 12.5] | 1,920 |
| – AgentDojo | 1.7% [1.0, 2.7] | 1.3% [0.7, 2.2] | 2.2% [1.4, 3.3] | 953 |
| **Tokens of failed runs after the stop** (higher is better) | | | | |
| – tau-bench, estimated | 0.3% [0.1, 0.5] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 797 |
| – tau2-bench, recorded | 24.1% [20.2, 28.0] | 8.0% [5.7, 10.4] | 20.1% [16.4, 23.8] | 1,920 |
| – AgentDojo, estimated | 56.8% [37.1, 76.5] | 55.8% [35.7, 76.0] | 18.5% [11.8, 25.3] | 953 |

A step limit chosen with hindsight stops as many failed runs as Fuse, and fewer successful ones. Fuse needs no such choice, and more of the tokens of failed runs come after its stop.

| Loops marked by people | Fuse | Three in a row | Step limit |
|---|---|---|---|
| TRAIL: stopped runs that are marked | 78.6% [52.4, 92.4], 11 of 14 | 90.0% [59.6, 98.2], 9 of 10 | 53.8% [29.1, 76.8], 7 of 13 |
| TRAIL: marked runs that are stopped | 26.2% [15.3, 41.1], 11 of 42 | 21.4% [11.7, 35.9], 9 of 42 | 16.7% [8.3, 30.6], 7 of 42 |
| MAST: stopped runs that are marked | 50.0% [15.0, 85.0], 2 of 4 | 60.0% [23.1, 88.2], 3 of 5 | 50.0% [9.5, 90.5], 1 of 2 |
| MAST: marked runs that are stopped | 28.6% [8.2, 64.1], 2 of 7 | 42.9% [15.8, 75.0], 3 of 7 | 14.3% [2.6, 51.3], 1 of 7 |

## Where the stops come from

278 of the 327 stops in the first table are two small models at the phone company of tau2-bench. All other runs together: 15 of 4,489 successful ones and 34 of 3,150 failed ones.

- **gpt-4.1-mini:** 14.0% [9.9, 19.5] of its successful runs are stopped and 50.8% [44.7, 56.8] of its failed ones. In one failed run it asked for the same line, device and customer in turn, 26 times over. Fuse stops it in the third round, before 70 of its 94 model calls.
- **o4-mini:** 25.0% [19.4, 31.6] of its successful runs and 27.3% [22.3, 32.9] of its failed ones. It reads the same record again while it talks with the customer, whether the run goes well or not. Here a repeat says almost nothing about the outcome.

All 34 successful runs that were stopped in the half that was read had really repeated themselves and then found their way. One asked three times for order `#45789213`, got "Order not found" each time, then looked up the customer's orders and finished the return. In 89 of all 91 such runs the call at the stop returned only what it had returned before.

With `max_no_progress=4` instead of 3, Fuse stops 1.4% [1.1, 1.8] of the successful and 5.9% [5.1, 6.7] of the failed runs.

## What Fuse misses

- **Most failed runs do not loop.** 3,434 of the 3,670 are not stopped. Fuse limits waste, it does not find wrong answers.
- **Repeats that are not exact.** 31 of the 42 marked runs of TRAIL are not stopped. In 25 of them no call was ever made twice with the same arguments. One agent put the same search in four wordings. Another called `page_down` with `{"page_down": ""}` and then with `{"page_down": {}}`: the same mistake to a person, two different calls to Fuse.

## Limits

- The runs were recorded without Fuse, so the tokens after the stop are a potential saving, not one made in production. What an agent or its caller would do after a stop, and what that would cost, is not measured.
- Many runs are trials of the same tasks by the same models, so the true uncertainty is larger than the intervals say. The figures on marked loops rest on 42 and 7 runs.
- "Resource Abuse" is wider than a loop. It also covers searches that are only alike.
- The logs of MAST hold no tool results, so the rule for equal results cannot work there. Some hold several attempts. Each attempt got a fuse of its own, the mark is for the whole log. Lines that the logger wrote several times are counted once.
- The customers in tau2-bench are simulated and use tools of their own. Those calls are left out.
- Six runs hold more than half of the estimated tokens of AgentDojo's failed runs, so that share depends on a few runs.
- Budgets for tokens, cost and time are not measured. They are sums with limits that every user sets.

## Repeat it

```bash
pip install -e . -r validation/requirements.txt
python validation/run.py          # downloads 70 MB, takes about a minute, writes results.json
python validation/run.py --check  # exit code 1 if the figures differ from results.json
```

`--cases FILE` writes what happened in every run, with its calls and the reason of the stop.
