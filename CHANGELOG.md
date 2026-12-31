# Changelog

## 0.1.0

First public release.

- Budgets for input, output and total tokens, cost, time, model calls, tool calls, calls per tool and input tokens per call.
- Loop rules: identical calls, repeating cycles, no progress, error streaks.
- Usage reading for OpenAI Chat Completions and Responses, Anthropic, Gemini and Amazon Bedrock.
- Price tables with glob patterns and cached input and cache write prices.
- Child fuses with a shared parent budget, warnings, flag mode, budget note for prompts, report.
- `brillq-fuse replay` for JSON Lines event logs and OTLP JSON traces, also of agents that work in parallel: calls under way at the stop count as spent, and what had not begun is shown as a potential saving.
- Measured on 8,551 recorded runs of tau-bench, tau2-bench and AgentDojo, and on loops that people marked (`validation/`).
- Agent Skill in `skills/brillq-fuse`.
- `brillq-fuse demo`: a tour on built-in sample data that needs no setup, and an overview when the command is run without arguments.
- Coloured output on terminals (switched off by `NO_COLOR`), one-line messages instead of tracebacks for wrong input, and `python -m brillq_fuse` as a second way to start the tool.
- Visual reports: `brillq-fuse replay run.jsonl --report run.html` saves the result as an animated picture (`.svg`) or a self-contained page (`.html`), in light and dark.
