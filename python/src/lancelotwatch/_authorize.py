"""Spending authorization (pilot). Off unless you turn it on.

- "shadow": every Anthropic Messages call is also checked against your
  budgets in the background. Nothing waits on it and nothing is blocked;
  Lancelot records what would have been refused.
- "enforce": each billable attempt asks Lancelot first and runs only when
  every applicable budget has room. If Lancelot can't answer in time, a
  hard budget refuses (and a cold start, before Lancelot has ever answered,
  counts as hard); a best-effort budget lets the call through.

Retries are safe: a retried check reuses its key and nonce and gets the
original answer; a permission is used for one dispatch only, and one that
arrives after the SDK gave up is released (verified non-use).

A port of the Node SDK's authorize.ts, speaking the same HTTP API.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

MODES = ("off", "shadow", "enforce")

#: (path, body, timeout seconds) -> (status, body bytes). Raises on a network error.
Post = Callable[[str, Dict[str, Any], float], Tuple[int, bytes]]

#: Request parameters that can't push the cost past the ceiling. Anything else (a parameter newer
#: than this SDK, or one that adds tokens or changes the price: compaction, fallbacks, threads,
#: containers) has no ceiling we can prove.
_BOUNDED = frozenset({
    "model", "max_tokens", "messages", "system", "tools", "tool_choice", "thinking", "stream", "stop_sequences",
    "temperature", "top_p", "top_k", "metadata", "cache_control", "service_tier", "betas", "diagnostics",
    "output_config", "output_format", "speed", "inference_geo", "mcp_servers", "context_management", "user_profile_id", "workspace_id",
})  # fmt: skip
#: The Python clients' own request options: never part of the request body.
_CLIENT_OPTIONS = frozenset({"extra_headers", "extra_query", "timeout"})
_IMAGE_SOURCES = frozenset({"base64", "url", "file"})
#: Provider statuses that mean the request was rejected before any work: not billed.
_REJECTED_BEFORE_WORK = frozenset({400, 401, 403, 404, 413, 422, 429})


class Undescribable(Exception):
    """The request holds something this SDK can't measure, so it has no provable ceiling."""


def _unset(v: Any) -> bool:
    """The provider clients' placeholders for "not given" (NotGiven, Omit) count as absent."""
    return v is None or type(v).__name__ in ("NotGiven", "Omit")


def _json_default(o: Any) -> Any:
    # A pydantic model passed as a parameter, or output_format=SomeModel (sent as its JSON schema).
    dump = getattr(o, "model_dump", None)
    if callable(dump) and not isinstance(o, type):
        return dump(mode="json")
    schema = getattr(o, "model_json_schema", None)
    if isinstance(o, type) and callable(schema):
        return schema()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    raise Undescribable(type(o).__name__)


class _Counts:
    __slots__ = ("images", "documents", "unknown_images")

    def __init__(self) -> None:
        self.images = 0
        self.documents = 0
        self.unknown_images = 0


def _strip_binary(value: Any, counts: _Counts) -> Any:
    """Blocks carrying binary data are counted separately (images) or make the request unbounded (documents)."""
    if isinstance(value, (list, tuple)):
        return [_strip_binary(v, counts) for v in value]
    if not isinstance(value, dict):
        dump = getattr(value, "model_dump", None)
        if callable(dump) and not isinstance(value, type):
            return _strip_binary(dump(mode="json"), counts)
        return value
    t = value.get("type")
    # A tool call's input is the model's own JSON, whatever its fields are called: always counted as text.
    if t == "tool_use":
        return value
    if t == "image":
        source = value.get("source")
        if isinstance(source, dict) and source.get("type") in _IMAGE_SOURCES:
            counts.images += 1
        else:
            counts.unknown_images += 1
        return {"type": "image"}
    if t in ("document", "search_result", "container_upload"):
        counts.documents += 1
        return {"type": t}
    return {k: _strip_binary(v, counts) for k, v in value.items()}


def _unbounded_reason(params: Dict[str, Any], tools: List[Any], counts: _Counts) -> Optional[str]:
    if counts.documents > 0:
        return "documents"
    if counts.unknown_images > 0:
        return "image_source"
    for tool in tools:
        t = tool.get("type") if isinstance(tool, dict) else getattr(tool, "type", None)
        if isinstance(t, str) and t != "custom":
            return "server_tools"
    if isinstance(params.get("mcp_servers"), (list, tuple)) and params["mcp_servers"]:
        return "mcp_servers"
    # Both cost more than the list price: fast mode 2x, US-only inference 1.1x.
    if not _unset(params.get("speed")) and params.get("speed") != "standard":
        return "fast_mode"
    if not _unset(params.get("inference_geo")) and params.get("inference_geo") != "global":
        return "inference_geo"
    config = params.get("output_config")
    if isinstance(config, dict):
        for k, v in config.items():
            if not _unset(v) and k not in ("effort", "format"):
                return f"output_config.{k}"[:60]
    # Clearing old tool results or thinking only shrinks the prompt; anything else there (compaction) is extra billed work.
    cm = params.get("context_management")
    if not _unset(cm):
        edits = cm.get("edits") if isinstance(cm, dict) else None
        if not (isinstance(edits, (list, tuple)) and all(str(e.get("type") if isinstance(e, dict) else "").startswith("clear_") for e in edits)):
            return "context_management"
    if params.get("extra_body"):
        return "extra_body"  # anything sent this way is beyond what the SDK can measure
    for k, v in params.items():
        if not _unset(v) and k not in _BOUNDED and k not in _CLIENT_OPTIONS and k != "extra_body":
            return str(k)[:60]
    return None


def _sent_model(params: Dict[str, Any]) -> Any:
    """The model the request actually sends: the clients merge extra_body over the arguments, so its "model" wins."""
    extra = params.get("extra_body")
    if isinstance(extra, dict) and not _unset(extra.get("model")):
        return extra["model"]
    return params.get("model")


def _router_models(params: Dict[str, Any]) -> List[Any]:
    """Every model a router may serve instead of "model": OpenRouter's and Vercel AI Gateway's "models", and
    Vercel's providerOptions.gateway.models, as arguments or in extra_body (the OpenAI client takes neither as an
    argument). An OpenRouter preset ("preset", or "@preset/" in the model) can carry its own list, unseen here: it
    adds "unknown", which an agent's model rule refuses as model_unknown. Keep in step with routerModels() in the Node SDK."""
    extra = params.get("extra_body")
    merged = {**params, **extra} if isinstance(extra, dict) else params
    out: List[Any] = []
    models = merged.get("models")
    if isinstance(models, (list, tuple)):
        out.extend(models)
    po = merged.get("providerOptions")
    gateway = po.get("gateway") if isinstance(po, dict) else None
    if isinstance(gateway, dict) and isinstance(gateway.get("models"), (list, tuple)):
        out.extend(gateway["models"])
    model = _sent_model(params)
    if not _unset(merged.get("preset")) or (isinstance(model, str) and "@preset/" in model):
        out.append("unknown")
    return out


def describe_anthropic(params: Dict[str, Any]) -> Dict[str, Any]:
    """Describe an Anthropic Messages request for authorization. Everything but
    image data is counted in UTF-8 bytes: a token is never shorter than a byte,
    so the server's bound is a true ceiling. Parts with no ceiling the SDK can
    prove make the request unbounded. Never the request's content.

    Raises Undescribable if the request holds an object it can't measure."""
    counts = _Counts()
    present = {k: v for k, v in params.items() if not _unset(v) and k not in _CLIENT_OPTIONS and k != "extra_body"}
    messages = present.get("messages")
    messages = list(messages) if isinstance(messages, (list, tuple)) else []
    tools_v = present.get("tools")
    tools = list(tools_v) if isinstance(tools_v, (list, tuple)) else []
    text = json.dumps({**present, "messages": _strip_binary(messages, counts)}, ensure_ascii=False, default=_json_default)
    config = present.get("output_config")
    unbounded = _unbounded_reason(params, tools, counts)
    d: Dict[str, Any] = {
        "provider": "anthropic",
        "model": str(_sent_model(params) or ""),
        "input_bytes": len(text.encode("utf-8")),
        "images": counts.images,
        "messages": len(messages),
        # Structured outputs add a system prompt too, like tools do.
        "tools": bool(tools) or (isinstance(config, dict) and not _unset(config.get("format"))) or "output_format" in present,
    }
    mt = present.get("max_tokens")
    if isinstance(mt, (int, float)) and not isinstance(mt, bool) and mt > 0:
        d["max_output_tokens"] = int(mt)
    if unbounded:
        d["unbounded_reason"] = unbounded
    return d


#: Chat Completions parameters that can't push the cost past the ceiling (see _BOUNDED).
_OPENAI_CHAT = frozenset({
    "model", "models", "messages", "max_completion_tokens", "max_tokens", "n", "tools", "tool_choice", "parallel_tool_calls",
    "functions", "function_call", "response_format", "reasoning_effort", "verbosity", "temperature", "top_p",
    "frequency_penalty", "presence_penalty", "seed", "stop", "logprobs", "top_logprobs", "logit_bias", "metadata",
    "store", "user", "safety_identifier", "prompt_cache_key", "prompt_cache_retention", "stream", "stream_options",
    "service_tier", "modalities",
})  # fmt: skip
#: Responses parameters that can't push the cost past the ceiling. text_format is parse()'s schema, sent as text.format.
_OPENAI_RESPONSES = frozenset({
    "model", "models", "input", "instructions", "max_output_tokens", "tools", "tool_choice", "parallel_tool_calls", "reasoning",
    "text", "text_format", "truncation", "include", "metadata", "store", "stream", "stream_options", "temperature",
    "top_p", "top_logprobs", "user", "safety_identifier", "prompt_cache_key", "prompt_cache_retention", "service_tier",
    "max_tool_calls",
})  # fmt: skip
#: Tiers billed at the list price or less. Priority and scale cost more.
_OPENAI_LIST_TIERS = frozenset({"auto", "default", "flex"})
_OPENAI_API = re.compile(r"^https://api\.openai\.com(/|$)", re.IGNORECASE)


class _OpenAICounts:
    __slots__ = ("images", "documents", "unknown_images", "audio", "references")

    def __init__(self) -> None:
        self.images = 0
        self.documents = 0
        self.unknown_images = 0
        self.audio = 0
        self.references = 0


def _strip_openai(value: Any, counts: _OpenAICounts) -> Any:
    """OpenAI parts carrying binary data or content stored elsewhere: images are counted, the rest make the request unbounded."""
    if isinstance(value, (list, tuple)):
        return [_strip_openai(v, counts) for v in value]
    if not isinstance(value, dict):
        dump = getattr(value, "model_dump", None)
        if callable(dump) and not isinstance(value, type):
            return _strip_openai(dump(mode="json"), counts)
        return value
    t = value.get("type")
    if t == "image_url":
        url = value.get("image_url")
        url = url.get("url") if isinstance(url, dict) else None
        if isinstance(url, str) and url:
            counts.images += 1
        else:
            counts.unknown_images += 1
        return {"type": t}
    if t == "input_image":
        if _str_set(value.get("image_url")) or _str_set(value.get("file_id")):
            counts.images += 1
        else:
            counts.unknown_images += 1
        return {"type": t}
    if t in ("file", "input_file"):
        counts.documents += 1
        return {"type": t}
    if t == "input_audio":
        counts.audio += 1
        return {"type": t}
    if t == "item_reference":
        counts.references += 1
        return {"type": t}
    if t == "reasoning" and not _str_set(value.get("encrypted_content")):
        # Sent back by ID alone, OpenAI loads the stored reasoning and bills it as input: unseen here.
        counts.references += 1
    out = {}
    for k, v in value.items():
        # A chat message that points back at earlier audio output.
        if k == "audio" and isinstance(v, dict) and _str_set(v.get("id")):
            counts.references += 1
        out[k] = _strip_openai(v, counts)
    return out


def _str_set(v: Any) -> bool:
    return isinstance(v, str) and bool(v)


def _positive_int(v: Any) -> Optional[int]:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 1:
        return int(v)
    return None


def _openai_unbounded(responses: bool, params: Dict[str, Any], tools: List[Any], counts: _OpenAICounts, base_url: Optional[str]) -> Optional[str]:
    if counts.documents > 0:
        return "documents"
    if counts.audio > 0:
        return "audio"
    if counts.references > 0:
        return "server_state"
    if counts.unknown_images > 0:
        return "image_source"
    for tool in tools:
        t = tool.get("type") if isinstance(tool, dict) else getattr(tool, "type", None)
        if t not in ("function", "custom"):
            return "server_tools"
    if base_url and not _OPENAI_API.match(base_url):
        return "base_url"
    tier = params.get("service_tier")
    if not _unset(tier) and str(tier) not in _OPENAI_LIST_TIERS:
        return "service_tier"
    present = lambda k: not _unset(params.get(k))  # noqa: E731
    if responses:
        if present("previous_response_id") or present("conversation"):
            return "server_state"
        if present("prompt"):
            return "stored_prompt"
        if params.get("background") is True:
            return "background"
    else:
        if present("web_search_options"):
            return "server_tools"
        modalities = params.get("modalities")
        if present("audio") or (isinstance(modalities, (list, tuple)) and "audio" in modalities):
            return "audio"
        if present("prediction"):
            return "prediction"
    extra = params.get("extra_body")
    if extra and not (isinstance(extra, dict) and set(extra) <= {"models"}):
        return "extra_body"  # anything sent this way is beyond what the SDK can measure (OpenRouter's "models" is checked)
    known = _OPENAI_RESPONSES if responses else _OPENAI_CHAT
    for k, v in params.items():
        if not _unset(v) and k not in known and k not in _CLIENT_OPTIONS and k != "extra_body":
            return str(k)[:60]
    return None


#: The most fallback models a check carries (MAX_FALLBACK_MODELS on the server).
MAX_FALLBACK_MODELS = 50


def fallback_models(model: str, models: Any) -> List[str]:
    """OpenRouter's fallback list ("models"), cleaned: the models it may serve instead of model, in
    order, each once. A longer list keeps its first entries and "unknown" in the last place, which an
    agent's model rule refuses as model_unknown: every model the router may serve is checked, or the
    call is. Keep in step with fallbackModels() in the Node SDK."""
    if not isinstance(models, (list, tuple)):
        return []
    out: List[str] = []
    for m in models:
        if not isinstance(m, str):
            continue
        name = m.strip()[:200]
        if name and name != model and name not in out:
            out.append(name)
    return out[: MAX_FALLBACK_MODELS - 1] + ["unknown"] if len(out) > MAX_FALLBACK_MODELS else out


def describe_openai(path: Tuple[str, ...], params: Dict[str, Any], base_url: Optional[str] = None) -> Dict[str, Any]:
    """Describe an OpenAI Chat Completions or Responses request for authorization, like
    describe_anthropic. The output limit is the request's own (max_completion_tokens,
    max_tokens or max_output_tokens, reasoning included), times n for Chat Completions;
    without one the request has no ceiling. base_url is the client's: anything but
    OpenAI's own API may price differently.

    Raises Undescribable if the request holds an object it can't measure."""
    responses = "responses" in path
    counts = _OpenAICounts()
    present = {k: v for k, v in params.items() if not _unset(v) and k not in _CLIENT_OPTIONS and k != "extra_body"}
    field = "input" if responses else "messages"
    items = present.get(field)
    listed = list(items) if isinstance(items, (list, tuple)) else ([] if items is None else [items])
    text = json.dumps({**present, field: _strip_openai(items, counts)}, ensure_ascii=False, default=_json_default)
    tools_v = present.get("tools")
    tools = list(tools_v) if isinstance(tools_v, (list, tuple)) else []
    if responses:
        text_cfg = present.get("text")
        fmt = text_cfg.get("format") if isinstance(text_cfg, dict) else None
        structured = "text_format" in present or (fmt is not None and not (isinstance(fmt, dict) and fmt.get("type") == "text"))
        limit = _positive_int(present.get("max_output_tokens"))
    else:
        rf = present.get("response_format")
        structured = rf is not None and not (isinstance(rf, dict) and rf.get("type") == "text")
        per = _positive_int(present.get("max_completion_tokens")) or _positive_int(present.get("max_tokens"))
        limit = per * (_positive_int(present.get("n")) or 1) if per is not None else None
    functions = present.get("functions")
    # A router serves the first of its fallback list when the request names no "model".
    models = _router_models(params)
    first = models[0] if models and isinstance(models[0], str) else ""
    model = str(_sent_model(params) or first)
    d: Dict[str, Any] = {
        "provider": "openai",
        "model": model,
        "input_bytes": len(text.encode("utf-8")),
        "images": counts.images,
        "messages": len(listed) + (1 if responses and "instructions" in present else 0),
        "tools": bool(tools) or bool(isinstance(functions, (list, tuple)) and functions) or structured,
    }
    if limit is not None:
        d["max_output_tokens"] = limit
    fallbacks = fallback_models(model, models)
    if fallbacks:
        d["fallback_models"] = fallbacks
    unbounded = _openai_unbounded(responses, params, tools, counts, base_url)
    if unbounded:
        d["unbounded_reason"] = unbounded
    return d


def gemini_model(model: str) -> str:
    """"models/gemini-2.5-flash" and Vertex's "publishers/google/models/gemini-2.5-flash" are priced as "gemini-2.5-flash"."""
    i = model.rfind("models/")
    return model[i + len("models/"):] if i >= 0 else model


#: Generation settings that can't push a Gemini request past its ceiling; the rest are checked or make it unbounded.
_GEMINI_CONFIG = frozenset({
    "system_instruction", "temperature", "top_p", "top_k", "candidate_count", "max_output_tokens", "stop_sequences",
    "response_logprobs", "logprobs", "presence_penalty", "frequency_penalty", "seed", "response_mime_type",
    "response_schema", "response_json_schema", "tools", "tool_config", "safety_settings", "labels", "thinking_config",
    "media_resolution", "service_tier", "response_modalities",
})  # fmt: skip
#: The Google SDK's own options: never sent as billed input.
_GEMINI_CLIENT_OPTIONS = frozenset({"http_options", "automatic_function_calling", "should_return_http_response"})
#: Standard, or cheaper (flex): the list price is a ceiling.
_GEMINI_LIST_TIERS = frozenset({"unspecified", "standard", "flex"})
#: Thinking a request may add to its output when it sets no thinking_budget: a Gemini model's whole output budget.
#: Google doesn't say whether max_output_tokens counts thinking on generate_content, so the ceiling adds it.
GEMINI_THINKING_ALLOWANCE = 65_536


def _snake(key: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", key).lower()


class _GeminiCounts:
    __slots__ = ("images", "documents", "audio", "video", "callable")

    def __init__(self) -> None:
        self.images = self.documents = self.audio = self.video = self.callable = 0


def _gemini_media(value: Any, counts: _GeminiCounts) -> Dict[str, Any]:
    mime = str((value.get("mime_type") or value.get("mimeType") or "") if isinstance(value, dict) else getattr(value, "mime_type", "") or "").lower()
    if mime.startswith("image/"):
        counts.images += 1
    elif mime.startswith("audio/"):
        counts.audio += 1
    elif mime.startswith("video/"):
        counts.video += 1
    else:
        counts.documents += 1  # PDFs, text files, or no type: no ceiling the SDK can prove
    return {"mime_type": mime}


def _strip_gemini(value: Any, counts: _GeminiCounts) -> Any:
    """Media is counted (images) or makes the request unbounded; its data is never measured as text."""
    if isinstance(value, (list, tuple)):
        return [_strip_gemini(v, counts) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if not isinstance(value, dict):
        dump = getattr(value, "model_dump", None)
        if callable(dump) and not isinstance(value, type):
            return _strip_gemini(dump(mode="json", exclude_none=True), counts)
        if all(hasattr(value, a) for a in ("save", "size", "mode")):  # a PIL image, sent as one image part
            counts.images += 1
            return {}
        if callable(value):  # a Python function as a tool, when the SDK can't check its loop one request at a time
            counts.callable += 1
            return {}
        return value  # json.dumps raises Undescribable for anything else
    out: Dict[str, Any] = {}
    for k, v in value.items():
        if k in ("inline_data", "inlineData", "file_data", "fileData") and v is not None:
            out[k] = _gemini_media(v, counts)
            continue
        if k in ("video_metadata", "videoMetadata") and v is not None:
            counts.video += 1
        out[k] = _strip_gemini(v, counts)
    return out


def describe_gemini(params: Dict[str, Any]) -> Dict[str, Any]:
    """Describe a Google Gemini generate_content request (Gemini API or Vertex AI) for
    authorization, like describe_openai: the contents and every setting are measured in
    UTF-8 bytes, images counted, other media unbounded. The output limit is the request's
    max_output_tokens plus its thinking_budget, or GEMINI_THINKING_ALLOWANCE when it sets
    none; without max_output_tokens the request has no ceiling.

    Raises Undescribable if the request holds an object it can't measure."""
    raw = params.get("config")
    if raw is not None and not isinstance(raw, dict):
        dump = getattr(raw, "model_dump", None)
        raw = dump(exclude_none=True) if callable(dump) else {}
    config: Dict[str, Any] = {_snake(k): v for k, v in (raw or {}).items() if v is not None}
    counts = _GeminiCounts()
    sent = {k: v for k, v in config.items() if k not in _GEMINI_CLIENT_OPTIONS}
    contents = params.get("contents")
    text = json.dumps(
        {"contents": _strip_gemini(contents, counts), "config": _strip_gemini(sent, counts)}, ensure_ascii=False, default=_json_default
    )
    listed = list(contents) if isinstance(contents, (list, tuple)) else ([] if contents is None else [contents])
    tools_v = config.get("tools")
    tools = list(tools_v) if isinstance(tools_v, (list, tuple)) else []

    def field(obj: Any, name: str) -> Any:
        if isinstance(obj, dict):
            v = obj.get(name)
            return obj.get(re.sub(r"_([a-z])", lambda m: m.group(1).upper(), name)) if v is None else v
        return getattr(obj, name, None)

    budget = field(config.get("thinking_config"), "thinking_budget")
    allowance = int(budget) if isinstance(budget, (int, float)) and not isinstance(budget, bool) and budget >= 0 else GEMINI_THINKING_ALLOWANCE
    limit = _positive_int(config.get("max_output_tokens"))

    def reason() -> Optional[str]:
        if counts.callable:
            return "automatic_function_calling"
        if counts.documents:
            return "documents"
        if counts.audio:
            return "audio"
        if counts.video:
            return "video"
        for tool in tools:
            entries = tool if isinstance(tool, dict) else (tool.model_dump(exclude_none=True) if callable(getattr(tool, "model_dump", None)) else {})
            for k, v in entries.items():
                if v is None or _snake(k) == "function_declarations":
                    continue
                return "mcp_servers" if _snake(k) == "mcp_servers" else "server_tools"
        if "cached_content" in config:
            return "cached_content"
        if config.get("candidate_count", 1) != 1:
            return "candidate_count"
        tier = config.get("service_tier")
        if tier is not None and str(getattr(tier, "value", tier)).lower() not in _GEMINI_LIST_TIERS:
            return "service_tier"
        modalities = config.get("response_modalities")
        if isinstance(modalities, (list, tuple)) and any(str(getattr(m, "value", m)).upper() != "TEXT" for m in modalities):
            return "output_modalities"
        for k in config:
            if k not in _GEMINI_CONFIG and k not in _GEMINI_CLIENT_OPTIONS:
                return k[:60]
        for k, v in params.items():
            if v is not None and k not in ("model", "contents", "config"):
                return str(k)[:60]
        return None

    d: Dict[str, Any] = {
        "provider": "google",
        "model": gemini_model(str(params.get("model") or "")),
        "input_bytes": len(text.encode("utf-8")),
        "images": counts.images,
        "messages": len(listed) + (1 if config.get("system_instruction") is not None else 0),
        "tools": bool(tools) or config.get("response_schema") is not None or config.get("response_json_schema") is not None,
    }
    if limit is not None:
        d["max_output_tokens"] = limit + allowance
    unbounded = reason()
    if unbounded:
        d["unbounded_reason"] = unbounded
    return d


#: The longest reason and step a check carries (MAX_REQUEST_REASON and MAX_REQUEST_STEP on the server).
MAX_REQUEST_REASON = 500
MAX_REQUEST_STEP = 120
_ONE_LINE = re.compile(r"[\s\x00-\x1f\x7f-\x9f]+")
_SURROGATES = re.compile("[\ud800-\udfff]")


def one_line(value: Any, limit: int) -> Optional[str]:
    """A reason or step as the server takes it: one line, trimmed, and at most `limit` UTF-16 units
    (how the server measures it) without splitting a character. None when nothing is left.
    Keep in step with oneLine in the Node SDK."""
    if not isinstance(value, str):
        return None
    s = _ONE_LINE.sub(" ", _SURROGATES.sub("", value)).strip()
    out: List[str] = []
    units = 0
    for ch in s:
        n = 2 if ord(ch) > 0xFFFF else 1
        if units + n > limit:
            break
        out.append(ch)
        units += n
    return "".join(out).strip() or None


def new_attempt_id() -> str:
    return str(uuid.uuid4())


def rejected_before_work(error: BaseException) -> bool:
    """A provider status that means the request was rejected before any work (not billed),
    or a call that never got as far as the network (wrong arguments)."""
    if isinstance(error, TypeError):
        return True
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "status", None)
    return isinstance(status, int) and status in _REJECTED_BEFORE_WORK


class Answer:
    """Lancelot's answer to one check. kind: "answer", "duplicate", "conflict", "unavailable", or
    "reason_required" (the call needs a person's approval and was sent with no reason: nothing was
    reserved, and no one was asked)."""

    __slots__ = ("kind", "decision", "authorization_id", "reason", "detail", "refused_model", "limiting", "offline", "approval", "latency_ms", "error")

    def __init__(self, kind: str, latency_ms: float, **kw: Any) -> None:
        self.kind = kind
        self.latency_ms = latency_ms
        self.decision: Optional[str] = kw.get("decision")
        self.authorization_id: Optional[str] = kw.get("authorization_id")
        self.reason: Optional[str] = kw.get("reason")
        self.detail: Optional[str] = kw.get("detail")
        # A model rule's refusal: the model refused ("provider/model"), a fallback perhaps.
        self.refused_model: Optional[str] = kw.get("refused_model")
        self.limiting: Optional[Dict[str, Any]] = kw.get("limiting")
        self.offline: Optional[str] = kw.get("offline")
        # decision "hold": over the agent's approval threshold, with the request a person decides (Phase 2B).
        self.approval: Optional[Dict[str, Any]] = kw.get("approval")
        self.error: Optional[str] = kw.get("error")


class Authorizer:
    """Talks to /api/v1/authorize, /release and /settle. Never raises into the app."""

    def __init__(self, post: Post, timeout: float, on_error: Callable[[Exception], None]) -> None:
        self._post = post
        self.timeout = max(0.1, float(timeout))
        self._on_error = on_error
        #: What to do for a scope when Lancelot can't answer, from its last answer. Empty on a cold start.
        self._offline: Dict[str, str] = {}
        self._lock = threading.Lock()
        self._pending: Set["Future[Any]"] = set()
        self._pool: Optional[ThreadPoolExecutor] = None
        self._pid = os.getpid()

    # ------------------------------------------------------------ background work

    def _submit(self, fn: Callable[[], Any]) -> "Future[Any]":
        """Run in the background; flush() waits for it. Each request has its own timeout."""
        try:
            with self._lock:
                if self._pool is None or self._pid != os.getpid():
                    self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="lancelot-authz")
                    self._pid = os.getpid()
                    self._pending = set()
                f = self._pool.submit(fn)
                self._pending.add(f)
        except RuntimeError:
            # The interpreter is shutting down and takes no new threads: send it from here instead.
            f = Future()
            try:
                f.set_result(fn())
            except Exception as e:
                f.set_exception(e)
            return f
        f.add_done_callback(self._done)
        return f

    def _done(self, f: "Future[Any]") -> None:
        with self._lock:
            self._pending.discard(f)

    def drain(self, timeout: float = 15.0) -> None:
        """Wait for checks, releases and settlements in flight."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                pending = list(self._pending)
            if not pending:
                return
            for f in pending:
                try:
                    f.result(timeout=max(0.0, deadline - time.monotonic()))
                except Exception:
                    pass

    def reset_after_fork(self) -> None:
        self._lock = threading.Lock()
        self._pending = set()
        self._pool = None
        self._pid = os.getpid()

    # ------------------------------------------------------------------- checks

    @staticmethod
    def _scope(ctx: Dict[str, Optional[str]]) -> str:
        return ctx.get("agent_id") or ""

    def offline_allows(self, ctx: Dict[str, Optional[str]]) -> bool:
        """On an outage: allow only if Lancelot said so for this scope; a cold start counts as hard."""
        return self._offline.get(self._scope(ctx)) == "allow"

    def authorize(
        self,
        key: str,
        nonce: str,
        d: Dict[str, Any],
        ctx: Dict[str, Optional[str]],
        *,
        release_on_give_up: bool = True,
        observe: bool = False,
    ) -> Answer:
        """Ask for permission for one attempt, in this thread. One retry with the same key and nonce on a
        network error or 5xx, within the timeout. If the answer never arrives in time, the permission is
        released in case the server granted it anyway (unless the call runs regardless)."""
        started = time.monotonic()
        body: Dict[str, Any] = {"key": key, "nonce": nonce, **d}
        # Cut to the same lengths as the call's event, so both name the same agent, run and customer.
        for field, limit in (("agent_id", 100), ("run_id", 200), ("workflow", 100), ("customer_id", 200)):
            if ctx.get(field):
                body[field] = str(ctx[field])[:limit]
        # Why the agent needs the money and at which step, for the person asked to approve a held call.
        reason = one_line(ctx.get("reason"), MAX_REQUEST_REASON)
        step = one_line(ctx.get("step"), MAX_REQUEST_STEP)
        if reason:
            body["request_reason"] = reason
        if step:
            body["step"] = step
        if observe:
            body["observe"] = True
        else:
            # This SDK gives reasons: a call that needs a person and has none is answered 400, never held without one.
            body["reason_required"] = True
        last_error = "unavailable"
        for _ in range(2):
            left = self.timeout - (time.monotonic() - started)
            if left <= 0.05:
                break
            try:
                status, raw = self._post("/api/v1/authorize", body, left)
            except Exception as e:
                last_error = str(e) or type(e).__name__
                continue
            latency_ms = (time.monotonic() - started) * 1000
            try:
                j = json.loads(raw or b"{}")
            except ValueError:
                j = {}
            if not isinstance(j, dict):
                j = {}
            if status == 409:
                return Answer("conflict" if j.get("decision") == "conflict" else "duplicate", latency_ms, reason=str(j.get("reason") or ""))
            if status == 400 and j.get("error") == "reason_required":
                # An answer, not an outage: the call is refused whatever the scope does offline.
                return Answer("reason_required", latency_ms)
            if not (200 <= status < 300) or j.get("decision") not in ("allow", "refuse", "hold"):
                if status == 403 and j.get("error") == "insufficient_scope":
                    # A key that can send usage but not authorize spending (its scope is ingest). Not an outage,
                    # but treated as one, like a rejected key: a hard budget refuses, a best-effort one lets the
                    # call run. Say what is wrong.
                    last_error = (
                        f"this API key cannot authorize spending: its scope is {j.get('scope') or 'too narrow'} "
                        f"and {j.get('required') or 'runtime'} is needed. Create a runtime key in Lancelot's Settings"
                    )
                else:
                    last_error = f"authorize {status}"
                if status >= 500:
                    continue
                break
            offline = j.get("offline")
            if offline in ("allow", "refuse"):
                self._offline[self._scope(ctx)] = offline
            limiting = j.get("limiting")
            return Answer(
                "answer",
                latency_ms,
                decision=j["decision"],
                authorization_id=j.get("authorization_id") if isinstance(j.get("authorization_id"), str) else None,
                reason=j.get("reason"),
                detail=j.get("detail") if isinstance(j.get("detail"), str) else None,
                refused_model=j.get("refused_model") if isinstance(j.get("refused_model"), str) else None,
                limiting=limiting if isinstance(limiting, dict) else None,
                offline=offline if offline in ("allow", "refuse") else None,
                approval=j.get("approval") if isinstance(j.get("approval"), dict) and isinstance(j["approval"].get("id"), str) else None,
            )
        # Gave up: whatever the server may have granted is released (this attempt never dispatches).
        # In shadow, and for a best-effort budget in an outage, the call runs anyway: its event settles the grant instead.
        if release_on_give_up:
            self.release_soon(key, nonce)
        self._report(RuntimeError(f"authorization unavailable: {last_error}"))
        return Answer("unavailable", (time.monotonic() - started) * 1000, error=last_error)

    def authorize_in_background(self, key: str, nonce: str, d: Dict[str, Any], ctx: Dict[str, Optional[str]], on_answer: Callable[[Answer], None]) -> None:
        """Shadow: the check runs beside the call and never holds it up."""

        def run() -> None:
            try:
                on_answer(self.authorize(key, nonce, d, ctx, release_on_give_up=False, observe=True))
            except Exception as e:
                self._report(e)

        self._submit(run)

    def release_soon(self, key: str, nonce: str) -> None:
        """Verified non-use. Safe to send before the grant lands: Lancelot then never grants it.
        Sent again after 5 seconds if it didn't get through."""

        def once() -> int:
            try:
                return self._post("/api/v1/authorize/release", {"key": key, "nonce": nonce}, 5.0)[0]
            except Exception:
                return 0

        def run() -> None:
            if once() == 200:
                return
            t = threading.Timer(5.0, lambda: self._submit(once))
            t.daemon = True
            t.start()

        self._submit(run)

    def settle(self, key: str, cost_usd: Optional[float], latency_ms: Optional[float] = None) -> None:
        """Settle explicitly: cost known (a rejected request costs 0), or unknown (None: settles at the maximum). Retried once."""
        s: Dict[str, Any] = {"key": key}
        if cost_usd is not None:
            s["cost_usd"] = cost_usd
        if latency_ms is not None:
            s["latency_ms"] = int(round(latency_ms))

        def run() -> None:
            for attempt in range(2):
                try:
                    status, _ = self._post("/api/v1/settle", {"settlements": [s]}, 5.0)
                    if 200 <= status < 300:
                        return
                    err: Exception = RuntimeError(f"settle {status}")
                except Exception as e:
                    err = e
                # Not settled: the money stays held and turns unresolved, never free.
                if attempt >= 1:
                    self._report(err)

        self._submit(run)

    def _report(self, e: Exception) -> None:
        try:
            self._on_error(e)
        except Exception:
            pass
