"""Token usage read from responses of different model providers.

Providers count differently. OpenAI includes cached tokens in the input
count and reasoning tokens in the output count. Anthropic and Amazon Bedrock
report cache reads and cache writes next to ``input_tokens``. Gemini reports
thinking tokens next to ``candidates_token_count``. :func:`read_usage`
turns all of them into one :class:`Usage` where ``input_tokens`` is every
token sent and ``output_tokens`` every token generated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cached_input_tokens + other.cached_input_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
            self.reasoning_tokens + other.reasoning_tokens,
        )


def _get(obj: Any, *names: str) -> Any:
    for name in names:
        if obj is None:
            return None
        obj = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
    return obj


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _as_mapping(obj: Any) -> Any:
    if isinstance(obj, dict) or obj is None:
        return obj
    dump = getattr(obj, "model_dump", None) or getattr(obj, "to_dict", None)
    if callable(dump):
        try:
            return dump()
        except Exception:
            return obj
    return obj


def read_usage(response: Any) -> Usage | None:
    """Usage from a provider response, a usage object, or a plain dict. None if absent."""
    data = _as_mapping(response)
    if isinstance(data, Usage):
        return data
    usage = _get(data, "usage")
    if usage is None:
        usage = _get(data, "usage_metadata") or _get(data, "usageMetadata")
    if usage is None:
        usage = data
    usage = _as_mapping(usage)
    if usage is None:
        return None

    if _get(usage, "prompt_token_count") is not None or _get(usage, "promptTokenCount") is not None:
        prompt = _int(_get(usage, "prompt_token_count") or _get(usage, "promptTokenCount"))
        tool_prompt = _int(_get(usage, "tool_use_prompt_token_count") or _get(usage, "toolUsePromptTokenCount"))
        candidates = _int(_get(usage, "candidates_token_count") or _get(usage, "candidatesTokenCount"))
        thoughts = _int(_get(usage, "thoughts_token_count") or _get(usage, "thoughtsTokenCount"))
        cached = _int(_get(usage, "cached_content_token_count") or _get(usage, "cachedContentTokenCount"))
        return Usage(prompt + tool_prompt, candidates + thoughts, cached, 0, thoughts)

    if _get(usage, "prompt_tokens") is not None or _get(usage, "completion_tokens") is not None:
        return Usage(
            _int(_get(usage, "prompt_tokens")),
            _int(_get(usage, "completion_tokens")),
            _int(_get(usage, "prompt_tokens_details", "cached_tokens")),
            _int(_get(usage, "prompt_tokens_details", "cache_write_tokens")),
            _int(_get(usage, "completion_tokens_details", "reasoning_tokens")),
        )

    if _get(usage, "inputTokens") is not None:
        read = _int(_get(usage, "cacheReadInputTokens"))
        write = _int(_get(usage, "cacheWriteInputTokens"))
        return Usage(_int(_get(usage, "inputTokens")) + read + write,
                     _int(_get(usage, "outputTokens")), read, write, 0)

    if _get(usage, "input_tokens") is not None or _get(usage, "output_tokens") is not None:
        if (
            _get(usage, "cache_read_input_tokens") is not None
            or _get(usage, "cache_creation_input_tokens") is not None
        ):
            read = _int(_get(usage, "cache_read_input_tokens"))
            write = _int(_get(usage, "cache_creation_input_tokens"))
            return Usage(_int(_get(usage, "input_tokens")) + read + write,
                         _int(_get(usage, "output_tokens")), read, write,
                         _int(_get(usage, "output_tokens_details", "reasoning_tokens")))
        return Usage(
            _int(_get(usage, "input_tokens")),
            _int(_get(usage, "output_tokens")),
            _int(_get(usage, "input_tokens_details", "cached_tokens")),
            _int(_get(usage, "input_tokens_details", "cache_write_tokens")),
            _int(_get(usage, "output_tokens_details", "reasoning_tokens")),
        )
    return None


def read_model(response: Any) -> str | None:
    data = _as_mapping(response)
    for key in ("model", "model_version", "modelVersion", "modelId"):
        value = _get(data, key)
        if isinstance(value, str) and value:
            return value
    return None
