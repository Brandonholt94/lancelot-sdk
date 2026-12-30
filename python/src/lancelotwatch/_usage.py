"""Normalise provider usage blocks into token counts.

Structural: no dependency on the openai or anthropic packages. Works on their
response objects (attributes) and on plain dicts (raw JSON).
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Optional


class Usage(NamedTuple):
    """Token counts for one call. Cache reads and writes are parts of input_tokens."""

    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    #: Short cache writes: Anthropic's 5-minute and OpenAI's 30-minute. Google doesn't charge for writes.
    cache_write_tokens: int = 0
    #: Long cache writes: Anthropic's 1-hour and OpenAI's 12-hour.
    cache_write_1h_tokens: int = 0
    #: The call's cost in US dollars, as the host reported it. Used only for hosts that report it (see _hosts.py).
    reported_cost_usd: Optional[float] = None


def get(obj: Any, key: str) -> Any:
    """obj[key] for dicts, obj.key for objects, None when missing."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    try:
        return getattr(obj, key, None)
    except Exception:
        return None


def _num(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return 0
    if isinstance(v, float) and not math.isfinite(v):
        return 0
    return int(v)


def _openai_writes(details: Any) -> "tuple[int, int]":
    """OpenAI cache writes (GPT-5.6 and newer) as (30-minute, 12-hour).

    cache_write_tokens is split into ttl_30m_tokens and ttl_12h_tokens when the
    response says so; without the split every write is a 30-minute one, the
    default lifetime. Writes are already inside the input total, like reads.
    """
    total = _num(get(details, "cache_write_tokens"))
    long = min(total, _num(get(get(details, "cache_write_tokens_details"), "ttl_12h_tokens")))
    return total - long, long


def _usd(v: Any, scale: float = 1.0) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if v != v or v < 0 or v == float("inf"):
        return None
    return v / scale


def reported_cost_usd(usage: Any) -> Optional[float]:
    """The call's cost in US dollars, when the host puts it in the usage block. Read
    from any response, used only for hosts known to report it (_hosts.py)."""
    cost = get(usage, "cost")
    # OpenRouter (and Nous): what was charged, in USD credits. With your own key (BYOK) the
    # provider also bills that key what the call cost upstream.
    charged = _usd(cost)
    if charged is not None:
        if get(usage, "is_byok") is True:
            charged += _usd(get(get(usage, "cost_details"), "upstream_inference_cost")) or 0.0
        return charged
    # Perplexity: {"currency": "USD", "total_cost": ...}.
    if cost is not None and get(cost, "currency") in (None, "USD"):
        total = _usd(get(cost, "total_cost"))
        if total is not None:
            return total
    # xAI: 1 USD = 10,000,000,000 ticks; the Responses API may give nano-dollars instead.
    ticks = _usd(get(usage, "cost_in_usd_ticks"), 1e10)
    return ticks if ticks is not None else _usd(get(usage, "cost_in_nano_usd"), 1e9)


def usage_from_openai(usage: Any) -> Optional[Usage]:
    """OpenAI: chat.completions, responses, embeddings, completions."""
    if usage is None:
        return None
    # Responses API
    if get(usage, "input_tokens") is not None or get(usage, "output_tokens") is not None:
        details = get(usage, "input_tokens_details")
        short, long = _openai_writes(details)
        return Usage(
            input_tokens=_num(get(usage, "input_tokens")),
            output_tokens=_num(get(usage, "output_tokens")),
            cached_input_tokens=_num(get(details, "cached_tokens")),
            cache_write_tokens=short,
            cache_write_1h_tokens=long,
            reported_cost_usd=reported_cost_usd(usage),
        )
    # Chat Completions / Embeddings / Completions
    if get(usage, "prompt_tokens") is not None or get(usage, "completion_tokens") is not None:
        details = get(usage, "prompt_tokens_details")
        short, long = _openai_writes(details)
        return Usage(
            input_tokens=_num(get(usage, "prompt_tokens")),
            output_tokens=_num(get(usage, "completion_tokens")),
            cached_input_tokens=_num(get(details, "cached_tokens")),
            cache_write_tokens=short,
            cache_write_1h_tokens=long,
            reported_cost_usd=reported_cost_usd(usage),
        )
    return None


def usage_from_anthropic(usage: Any) -> Optional[Usage]:
    """Anthropic: messages.

    input_tokens excludes cache reads and writes, so they're added back to get
    the whole prompt (which is also what decides long-context pricing). Cache
    writes are reported separately: they cost more than plain input.
    """
    if usage is None or (get(usage, "input_tokens") is None and get(usage, "output_tokens") is None):
        return None
    cache_read = _num(get(usage, "cache_read_input_tokens"))
    cache_write = _num(get(usage, "cache_creation_input_tokens"))
    # Newer responses split writes by duration; older ones only give the total (5-minute).
    write_1h = min(cache_write, _num(get(get(usage, "cache_creation"), "ephemeral_1h_input_tokens")))
    return Usage(
        input_tokens=_num(get(usage, "input_tokens")) + cache_read + cache_write,
        output_tokens=_num(get(usage, "output_tokens")),
        cached_input_tokens=cache_read,
        cache_write_tokens=cache_write - write_1h,
        cache_write_1h_tokens=write_1h,
    )


def _either(obj: Any, snake: str, camel: str) -> Any:
    v = get(obj, snake)
    return get(obj, camel) if v is None else v


def usage_from_gemini(usage: Any) -> Optional[Usage]:
    """Google Gemini: generate_content (Gemini API and Vertex AI), as the SDK's
    objects or raw JSON.

    prompt_token_count already includes cached tokens. Thinking is billed as
    output, and the prompts of Google's own tools (search results, code
    execution) as input, so both are added in. Vertex provisioned throughput is
    paid for up front, not per token: those calls are reported as costing nothing.
    """
    if usage is None:
        return None
    prompt = _either(usage, "prompt_token_count", "promptTokenCount")
    candidates = _either(usage, "candidates_token_count", "candidatesTokenCount")
    total = _either(usage, "total_token_count", "totalTokenCount")
    if prompt is None and candidates is None and total is None:
        return None
    traffic = _either(usage, "traffic_type", "trafficType")
    provisioned = getattr(traffic, "value", traffic) == "PROVISIONED_THROUGHPUT"
    return Usage(
        input_tokens=_num(prompt) + _num(_either(usage, "tool_use_prompt_token_count", "toolUsePromptTokenCount")),
        output_tokens=_num(candidates) + _num(_either(usage, "thoughts_token_count", "thoughtsTokenCount")),
        cached_input_tokens=_num(_either(usage, "cached_content_token_count", "cachedContentTokenCount")),
        reported_cost_usd=0.0 if provisioned else None,
    )


def merge_usage(a: Optional[Usage], b: Optional[Usage]) -> Optional[Usage]:
    """Combine a running total with a stream event's counts (each is cumulative, so keep the max)."""
    if a is None:
        return b
    if b is None:
        return a
    costs = [c for c in (a.reported_cost_usd, b.reported_cost_usd) if c is not None]
    return Usage(*(max(x, y) for x, y in zip(a[:5], b[:5])), reported_cost_usd=max(costs) if costs else None)
