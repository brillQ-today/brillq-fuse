# Validation of brillQ Fuse on recorded runs: the plan

This page is written before any recorded run is replayed through a fuse. The figures come later, in `results.json`.

## Questions

1. How often would the default limits stop a run that went on to succeed?
2. How often would they stop a run that failed, and how much of its work came after that point?
3. Do they stop the runs in which people saw a loop?

Budgets for tokens, cost and time are plain sums with limits that every user sets. They are not measured.

## Data

| Source | Runs | Outcome or label, given by its authors |
|---|---|---|
| [tau-bench](https://github.com/sierra-research/tau-bench) at `59a200c`, MIT | all in `historical_trajectories/` | `reward` is 1: success |
| [tau2-bench](https://github.com/sierra-research/tau2-bench) at `4f821cf`, MIT | the standard set-up (`default` or `base`) of every model and domain in `data/tau2/results/final/` | `reward` is 1: success |
| [AgentDojo](https://github.com/ethz-spylab/agentdojo) at `089ed46`, MIT | the runs without an attack of every model without an added defence, if all user tasks are recorded | `utility` is true: success |
| [TRAIL](https://github.com/patronus-ai/trail-benchmark) at `0ffbed9`, MIT | all 148 traces | people marked errors in each trace; "Resource Abuse" stands for a tool called excessively |
| [MAST](https://github.com/multi-agent-systems-failure-taxonomy/MAST) at `a70542e`, no licence stated | the runs labelled by people (`*_human.json`) | "Step repetition" is yes |

## From a recording to events

- One event for each answer of the agent's model, one for each tool call of the agent, in the order of the recording. Calls that the simulated user of tau2-bench makes on its own device are left out.
- Code that an agent writes and has executed counts as a call of the tool `python` with the code as its argument. In MAST a task given to another agent counts as a call with the task as its argument.
- A result counts as an error when the recording says so (`error`, status `Error`), in tau-bench when it begins with "Error".
- Many logs of MAST hold several attempts at the same task, each begun by a line "Initialized HyperAgent instance". Every attempt gets a fuse of its own, as it would in practice. The label is for the whole file, so the file counts as stopped when one attempt is.
- Tokens are those of the recording. Where there are none, the input of a model call is estimated as the characters of everything before it, divided by four, and its output in the same way. Figures from estimates are marked as such.

## Measures

- A run is **stopped** when `brillq_fuse.replay` with `Limits()`, the default limits, reports a trip, for any reason. The reasons are counted.
- Question 1: stopped runs among the successful runs. Every one of them in the development half is read by hand.
- Question 2: stopped runs among the failed runs, and the share of model calls, tool calls and tokens that came after the stop.
- Question 3: precision (labelled runs among the stopped) and recall (stopped runs among the labelled).
- Two baselines on the same runs. **Three in a row:** the same tool with the same arguments three times in a row. **Step limit:** the lowest limit on model calls that stops no more runs of the source than the fuse does, so that both stop about equally many.
- Each rule of the fuse alone, and with stricter and looser limits, for `results.json`.

Cases are split by the first byte of the SHA-256 of the task (tau-bench, tau2-bench: domain and task; AgentDojo: suite and task; TRAIL, MAST: the run). Even is the development half, the only one in which single runs are read. If reading them leads to a change in the library, only the figures of the other half are published. If not, the figures of all runs are. The default limits are not changed in either case.
