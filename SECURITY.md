# Security of brillQ Fuse

brillQ Fuse stops an agent run that loops or spends too much. A security problem here is a way past a limit that the fuse was given, or a recorded run that does more than being read.

## Report a vulnerability

Please do not open a public issue for it. Write to [hello@brillq.today](mailto:hello@brillq.today?subject=Security%20of%20brillq-fuse), or use **Report a vulnerability** on the [security page](https://github.com/brillQ-today/brillq-fuse/security) where GitHub shows that button.

A good report names the commit or version you used, the smallest input that shows the problem (made-up data, please), what happens, and what an attacker gains by it.

We aim to answer within five working days, to say whether we can repeat the problem and what happens next. The correction comes with a test that fails without it, and with your name in the changelog if you want it there. The date of publication is agreed with you.

## Versions we look after

The `main` branch and the latest release.

## What counts as a vulnerability

- a call that starts although a limit that can be checked before the call has been reached (steps, tool calls, a budget that is already used up), or after a trip if the fuse does not only watch. This includes calls made at the same time from several threads or tasks, and calls after others that failed, timed out or were cancelled;
- a call that goes through the fuse and is not counted, however it ends;
- usage that a supported provider reports and the fuse leaves out or counts too low, without a warning;
- a recorded run, a file of reports or a price file that makes `replay` or `savings` read or write anything else than the files you named.

In every brillQ library also: a report page that runs a script or loads something, a report written over a file that is not an earlier report, input that reaches the terminal as a control sequence, and a small input that keeps the tool busy without end or fills the memory.

## What it touches

| | |
|---|---|
| Network | none: the fuse never calls a model or a tool by itself |
| Files | reads the recorded run, the reports and the price file you name; writes the report you ask for (never over a file that is not an earlier report) |
| Programs | none |
| Environment | `NO_COLOR`, `FORCE_COLOR`, `CLICOLOR_FORCE` and `TERM` for the colours, `BRILLQ_DEBUG` to show full errors |
| Data run as code | never: no `eval`, `exec` or `pickle`. To compare the arguments and results of your tools, the fuse reads them as `copy` does, which calls methods of these objects |
| Other packages | none at run time |

## Known limits

These follow from how the library works. They are not vulnerabilities, and the [README](README.md) has more of them; ideas for narrowing them are welcome as ordinary [issues](https://github.com/brillQ-today/brillq-fuse/issues).

- **The fuse counts what goes through it.** A model or tool call made around it is not seen. Keep a spending limit in your provider's account as well.
- **One call can go past a token, cost or time budget**, because its size is known only afterwards, and so can calls that are under way at the same time. The next call is stopped.
- **A fuse lives in the memory of one process.** After a restart every budget begins again.
- **Loops are recognised by equal calls with equal results.** The same question in other words hides one, and so does a time stamp in every result. Budgets hold such a run.

## Where the code comes from

Install brillQ Fuse from [this repository](https://github.com/brillQ-today/brillq-fuse). Releases on PyPI are built here, by the [release workflow](.github/workflows/release.yml), and PyPI names this repository as the publisher of each file. A package called `brillq-fuse` that does not show this, or that lies in another place, is not ours.
