"""Report per-customer AI usage to Lancelot (https://lancelot.watch).

Wraps the official OpenAI and Anthropic Python clients, sync and async. No
dependencies. Never raises into your app. Never sees prompt or completion
content, only token counts.

    from openai import OpenAI
    from lancelotwatch import lancelot

    lc = lancelot()  # reads LANCELOT_API_KEY
    openai = lc.wrap_openai(OpenAI(), customer_id=user.id, feature="chat")
"""

from __future__ import annotations

import threading
from typing import Any, Optional

from ._client import CustomerFlags, Lancelot, LancelotBlockedError, LancelotHeldError
from ._run import Run
from ._guard import DEFAULT_BREAKER
from ._usage import Usage, usage_from_anthropic, usage_from_gemini, usage_from_openai
from ._version import __version__
from ._wrap import wrap_anthropic, wrap_gemini, wrap_openai

__all__ = [
    "Lancelot",
    "LancelotBlockedError",
    "LancelotHeldError",
    "Run",
    "CustomerFlags",
    "DEFAULT_BREAKER",
    "Usage",
    "lancelot",
    "usage_from_anthropic",
    "usage_from_gemini",
    "usage_from_openai",
    "wrap_anthropic",
    "wrap_gemini",
    "wrap_openai",
    "__version__",
]

_singleton: Optional[Lancelot] = None
_singleton_lock = threading.Lock()


def lancelot(**options: Any) -> Lancelot:
    """A shared client for the process, configured from LANCELOT_API_KEY.
    Options apply the first time it's created."""
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = Lancelot(**options)
    return _singleton
