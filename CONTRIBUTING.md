# Contributing to brillQ Fuse

Problems, ideas, measurements and pull requests are welcome, in English or Polish.

## Tell us something

- **Something is wrong?** [Open an issue](https://github.com/brillQ-today/brillq-fuse/issues/new/choose) with the smallest example that shows it. For `replay`, a short recording with made-up arguments is the best start.
- **A security problem?** Not in an issue, please: [SECURITY.md](SECURITY.md) says how.
- **You measured it on your own data?** There is a form for that. Results that make us look bad are as useful as good ones.
- **A larger change?** Open an issue first, so that we agree on the direction before you spend time on it.

## Good places to start

- **Another way to report usage.** `usage.py` reads the answers of model providers. A response format that it does not read is easy to add with a sample answer.
- **A recording from another framework** that `replay` does not understand.
- **A loop that gets through, or a good run that is stopped**: the list of calls is enough to make it a test in [`tests/runs.py`](tests/runs.py).

## Set up

You need Python 3.10 or newer and git.

```bash
git clone https://github.com/brillQ-today/brillq-fuse
cd brillq-fuse
python -m venv .venv
source .venv/bin/activate                    # on Windows: .venv\Scripts\activate
python -m pip install --upgrade pip          # dependency groups need pip 25.1 or newer
python -m pip install -e . --group dev
```

## Check your change

```bash
python -m pytest                             # about 10 seconds
ruff check .                                 # style
mypy --strict src                            # types
```

```bash
python -m coverage run -m pytest             # lines and branches that no test reaches
python -m coverage combine
python -m coverage report
```

GitHub runs the same checks for every pull request, on Linux with Python 3.10 to 3.15 and on Windows and macOS with Python 3.13, and runs the library [together with the nine others](https://github.com/brillQ-today/brillQ-today/tree/main/integration). The share of lines and branches that the tests run has to stay at 99% or more; the [coverage page](https://github.com/brillQ-today/brillq-fuse/tree/coverage) shows every file.

## What we look for

- **A test that fails without your change**, with data that you made up or that may be published.
- **No dependencies.** The library uses the standard library only. Tools for tests and style belong in the `dev` group of `pyproject.toml`.
- **Messages that a person can act on.** Wrong input gets one line that says what to do and exit code 2, not a traceback.
- **Honest figures.** A number in the README comes from a run that others can repeat, and it says on which data.
- **Plain words** in names, messages and documents.

## Where things are

| | |
|---|---|
| [`cli.py`](src/brillq_fuse/cli.py) | Command line interface |
| [`fuse.py`](src/brillq_fuse/fuse.py) | The breaker: budgets, loop detection and the trip |
| [`progress.py`](src/brillq_fuse/progress.py) | When a call is the same as another, and which calls bring a run forward |
| [`replay.py`](src/brillq_fuse/replay.py) | Replaying a recorded run through a fuse: where would it have stopped, and what could that have saved? |
| [`savings.py`](src/brillq_fuse/savings.py) | What the reports of many runs say about a fuse in production |
| [`usage.py`](src/brillq_fuse/usage.py) | Token usage read from responses of different model providers |
| [`visual.py`](src/brillq_fuse/visual.py) | The pictures and the reports: a replayed run with the place where a fuse would stop it, and the savings of many runs |
| [`validation/`](validation) | measurements on data made by others |
| [`skills/`](skills) | the skill that teaches coding agents to use the library |
| [`tests/`](tests) | the tests; `test_console.py` and `test_report.py` are the same in every brillQ library |
| `_console.py`, `_stage.py` | terminal output and drawing, the same files in all ten brillQ libraries: please open an issue before you change them |

## Licence of contributions

What you contribute is published under the [Apache License 2.0](LICENSE), like the rest of the project (section 5 of the licence). Please send only work that you may give under it.
