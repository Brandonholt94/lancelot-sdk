"""Who bills a call sent with OpenAI's client, read from the client's base URL.

Many hosts take OpenAI's client with their own base URL: open models on
Together, Groq or Fireworks, DeepSeek's and xAI's own APIs, routers such as
OpenRouter. Each sets its own prices, so a call is recorded under the host
that billed it and priced from that host's table, or at the cost the host
reported in its response. A router resells other vendors' models, named
"vendor/model": the server records its calls under the vendor.

Any other host stays "openai", as before: proxies such as Helicone, Portkey
and LiteLLM mostly carry OpenAI's own models at OpenAI's prices. Pass
`provider` to the wrapper when a host isn't listed.

Keep in step with HOSTS in the Node SDK (src/hosts.ts).
"""

import re
from typing import Any, NamedTuple, Optional, Pattern, Tuple
from urllib.parse import urlsplit


class Route(NamedTuple):
    #: The provider a call is recorded and priced under.
    provider: str
    #: The host reports each call's cost in its response: that cost is used as is.
    reports_cost: bool = False


#: Hostname (or the domain it ends with), provider, whether the host reports each call's cost.
HOSTS: Tuple[Tuple[str, str, bool], ...] = (
    ("api.openai.com", "openai", False),  # and regional hosts such as eu.api.openai.com
    # Azure OpenAI: the response names the model, not the deployment.
    ("openai.azure.com", "openai", False),
    ("services.ai.azure.com", "openai", False),
    # Routers: "vendor/model", recorded under the vendor (see ROUTERS on the server).
    ("openrouter.ai", "openrouter", True),  # and us. / eu.openrouter.ai
    ("ai-gateway.vercel.sh", "vercel", False),
    ("gateway.ai.cloudflare.com", "cloudflare", False),
    # Hosts with their own prices.
    ("api.together.ai", "together", False),
    ("api.together.xyz", "together", False),
    ("api.groq.com", "groq", False),
    ("api.fireworks.ai", "fireworks", False),
    ("api.deepseek.com", "deepseek", False),
    ("api.grok.com", "xai", True),  # and us.api.grok.com
    ("api.x.ai", "xai", True),
    ("inference-api.nousresearch.com", "nous", True),
    ("api.mistral.ai", "mistral", False),
    ("api.cerebras.ai", "cerebras", False),
    ("api.perplexity.ai", "perplexity", True),
    ("generativelanguage.googleapis.com", "google", False),
)

OPENAI = Route("openai")

#: Keep in step with CLOUDS in the Node SDK.
CLOUDS: Tuple[Tuple[Pattern[str], str], ...] = (
    # Amazon Bedrock (and its OpenAI-compatible endpoint), private endpoints too, and Claude Platform on AWS.
    (re.compile(r"(?:^|\.)(?:bedrock-(?:runtime|mantle)(?:-fips)?|aws-external-anthropic)\.[a-z0-9-]+\.(?:(?:vpce\.)?amazonaws\.com|api\.aws)\Z"), "aws"),
    # Azure OpenAI and Microsoft Foundry.
    (re.compile(r"\.(?:(?:openai|services\.ai|cognitiveservices)\.azure\.(?:com|us)|models\.ai\.azure\.com|api\.cognitive\.microsoft\.com)\Z"), "azure"),
    # Vertex AI, in one region or global, and the Gemini API.
    (re.compile(r"^(?:[a-z0-9-]+-)?aiplatform\.(?:[a-z0-9-]+\.rep\.)?googleapis\.com\Z"), "gcp"),
    (re.compile(r"^generativelanguage\.googleapis\.com\Z"), "gcp"),
)


def _host(base_url: Any) -> str:
    try:
        return (urlsplit(str(base_url)).hostname or "").lower() if base_url else ""
    except Exception:
        return ""


def cloud_of(base_url: Any) -> Optional[str]:
    """The cloud whose bill has this client's calls, whoever makes the model.
    None: the model's maker bills them, or the host is a proxy."""
    host = _host(base_url)
    return next((cloud for pattern, cloud in CLOUDS if host and pattern.search(host)), None)


def openai_route(base_url: Optional[str]) -> Route:
    """The route for a client's base URL. Unknown or missing: "openai", as before."""
    host = _host(base_url)
    if not host:
        return OPENAI
    for h, provider, reports_cost in HOSTS:
        if host == h or host.endswith("." + h):
            return Route(provider, reports_cost)
    return OPENAI
