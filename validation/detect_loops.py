"""DetectLoops of Pydantic AI on a recorded run, for the comparison in run.py: an agent whose model is a function makes the
recorded calls, and its tools give back the recorded results. Needs the packages of requirements.txt."""

from __future__ import annotations

import contextlib
import json
from collections import Counter
from typing import Any

from pydantic_ai import Agent, ModelRetry, RunContext, Tool, UsageLimits
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import DetectLoops
from pydantic_ai_harness.detect_loops import LoopDetectedError

from brillq_fuse import signature
from brillq_fuse.replay import Event


def fields(args: Any) -> dict[str, Any]:
    """Arguments as an agent writes them, a JSON object."""
    if isinstance(args, str):
        with contextlib.suppress(ValueError):
            args = json.loads(args)
    return args if isinstance(args, dict) else {"input": args}


def can_repeat(events: list[Event]) -> bool:
    """Whether DetectLoops can find anything: a call or an answer that comes three times, or a text of 2,000 characters, the
    shortest in which it looks for a passage written again and again. An agent takes 4 ms for every answer, so it is not
    started for the other runs. In the development half it was, and found nothing in them."""
    texts = [str(event.args if event.type == "tool" else event.result or "") for event in events]
    same = Counter(signature(event.name, event.args) if event.type == "tool" else " ".join(text.split()).lower()
                   for event, text in zip(events, texts, strict=True))
    del same[""]  # an answer without words
    return max(same.values(), default=0) >= 3 or max(map(len, texts), default=0) >= 2000


def answers_until_a_loop(events: list[Event]) -> int | None:
    """After how many answers of the model DetectLoops reports a loop, with the limits it has by default."""
    if not can_repeat(events):
        return None
    answers = [*(index for index, event in enumerate(events) if event.type == "llm"), len(events)]
    given = 0

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal given
        if given + 1 == len(answers):
            return ModelResponse(parts=[TextPart("The recording ends here.")])
        begin, end = answers[given:given + 2]
        given += 1
        calls = [ToolCallPart(events[index].name, fields(events[index].args), tool_call_id=str(index)) for index in range(begin + 1, end)]
        said = events[begin].result or ("" if calls else f"Answer {given} has no words.")
        return ModelResponse(parts=[*([TextPart(said)] if said else []), *calls])

    async def tool(ctx: RunContext[None], **_: Any) -> Any:
        event = events[int(ctx.tool_call_id or 0)]
        return event.result if event.error is None else event.error

    names = dict.fromkeys(event.name for event in events if event.type == "tool")
    agent = Agent(FunctionModel(model), retries=len(events), capabilities=[DetectLoops(action="error")],
                  tools=[Tool.from_schema(tool, name, "", {"type": "object"}, takes_ctx=True) for name in names])

    @agent.output_validator
    def go_on(text: str) -> str:
        """An answer that calls no tool goes to the customer, who writes again."""
        if given + 1 < len(answers):
            raise ModelRetry("The customer writes again.")
        return text

    try:
        agent.run_sync("go", usage_limits=UsageLimits(request_limit=None))
    except LoopDetectedError:
        return given
    return None
