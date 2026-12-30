"""Hosts that take OpenAI's client: who bills each call, and the cost a host reports. Mirrors the Node SDK's tests."""

from __future__ import annotations

import json
import unittest
from typing import Any, Dict, List, Optional

from lancelotwatch._hosts import cloud_of, openai_route
from lancelotwatch._usage import reported_cost_usd, usage_from_openai

from test_authorize import Api, allow, new_lc

try:
    import openai

    try:
        import httpx2 as httpx  # the provider clients' HTTP library since 2026
    except ImportError:
        import httpx  # type: ignore[no-redef]
    INSTALLED = True
except ImportError:
    INSTALLED = False

OM = {"model": "gpt-5-mini", "max_completion_tokens": 100, "messages": [{"role": "user", "content": "hi"}]}


class RouteTest(unittest.TestCase):
    def test_a_clients_base_url_names_who_bills_its_calls(self):
        cases = [
            (None, "openai", False),
            ("https://api.openai.com/v1", "openai", False),
            ("https://eu.api.openai.com/v1", "openai", False),
            ("https://my-team.openai.azure.com/openai/v1", "openai", False),
            ("https://my-proj.services.ai.azure.com/openai/v1/", "openai", False),
            ("https://openrouter.ai/api/v1", "openrouter", True),
            ("https://eu.openrouter.ai/api/v1", "openrouter", True),
            ("https://ai-gateway.vercel.sh/v1", "vercel", False),
            ("https://gateway.ai.cloudflare.com/v1/acct/gw/compat", "cloudflare", False),
            ("https://api.together.ai/v1", "together", False),
            ("https://api.together.xyz/v1", "together", False),
            ("https://api.groq.com/openai/v1", "groq", False),
            ("https://api.fireworks.ai/inference/v1", "fireworks", False),
            ("https://api.deepseek.com", "deepseek", False),
            ("https://API.X.AI/v1", "xai", True),
            ("https://us.api.grok.com/v1", "xai", True),
            ("https://inference-api.nousresearch.com/v1", "nous", True),
            ("https://api.mistral.ai/openai/v1", "mistral", False),
            ("https://api.cerebras.ai/v1", "cerebras", False),
            ("https://api.perplexity.ai/v1", "perplexity", True),
            ("https://generativelanguage.googleapis.com/v1beta/openai/", "google", False),
            # Unknown hosts, gateways and proxies keep OpenAI's prices, as before.
            ("https://oai.helicone.ai/v1", "openai", False),
            ("http://localhost:8000/v1", "openai", False),
            ("https://evil-openrouter.ai/api/v1", "openai", False),  # a lookalike domain is not the host
            ("not a url", "openai", False),
        ]
        for url, provider, reports_cost in cases:
            with self.subTest(url=url):
                self.assertEqual(tuple(openai_route(url)), (provider, reports_cost))

    def test_the_cloud_whose_bill_has_a_clients_calls(self):
        # Keep in step with hosts.test.ts in the Node SDK.
        cases = [
            ("https://bedrock-runtime.us-east-1.amazonaws.com", "aws"),
            ("https://bedrock-runtime-fips.us-gov-west-1.amazonaws.com/openai/v1", "aws"),
            ("https://vpce-0ab-1.bedrock-runtime.eu-west-1.vpce.amazonaws.com", "aws"),
            ("https://bedrock-mantle.us-west-2.api.aws/v1", "aws"),
            ("https://aws-external-anthropic.us-east-1.api.aws", "aws"),
            ("https://my-team.openai.azure.com/openai/v1", "azure"),
            ("https://My-Proj.services.ai.azure.com/anthropic/", "azure"),
            ("https://my-team.cognitiveservices.azure.com/openai", "azure"),
            ("https://eastus.api.cognitive.microsoft.com/openai", "azure"),
            ("https://llama-x.eastus2.models.ai.azure.com", "azure"),
            ("https://models.inference.ai.azure.com", None),
            ("https://us-east5-aiplatform.googleapis.com/v1", "gcp"),
            ("https://aiplatform.googleapis.com/v1", "gcp"),
            ("https://aiplatform.us.rep.googleapis.com/v1", "gcp"),
            ("https://generativelanguage.googleapis.com/v1beta/openai/", "gcp"),
            ("https://api.openai.com/v1", None),
            ("https://api.anthropic.com", None),
            ("https://openrouter.ai/api/v1", None),
            ("https://s3.us-east-1.amazonaws.com", None),
            ("https://bedrock-runtime.us-east-1.amazonaws.com.evil.example", None),
            ("https://evil-bedrock-runtime.us-east-1.amazonaws.com", None),
            ("https://notopenai.azure.com", None),
            ("https://openai.azure.com.evil.example", None),
            ("http://localhost:4000", None),
            ("not a url", None),
            (None, None),
        ]
        for url, cloud in cases:
            with self.subTest(url=url):
                self.assertEqual(cloud_of(url), cloud)

    def test_the_cost_a_host_reports_in_its_usage_block(self):
        self.assertEqual(reported_cost_usd({"prompt_tokens": 10, "cost": 0.0012}), 0.0012)
        self.assertAlmostEqual(reported_cost_usd({"cost": 0.0005, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.01}}), 0.0105)
        self.assertEqual(reported_cost_usd({"cost": 0.0012, "is_byok": False, "cost_details": {"upstream_inference_cost": 0.01}}), 0.0012)
        self.assertEqual(reported_cost_usd({"cost": {"currency": "USD", "total_cost": 0.003}}), 0.003)
        self.assertIsNone(reported_cost_usd({"cost": {"currency": "EUR", "total_cost": 0.003}}))
        self.assertAlmostEqual(reported_cost_usd({"cost_in_usd_ticks": 158_000_000}), 0.0158)
        self.assertAlmostEqual(reported_cost_usd({"cost_in_nano_usd": 2_500_000}), 0.0025)
        for u in ({}, {"cost": -1}, {"cost": "0.1"}, {"cost": float("nan")}, {"cost": True}, {"cost_in_usd_ticks": -5}):
            self.assertIsNone(reported_cost_usd(u), u)
        self.assertEqual(usage_from_openai({"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.5}).reported_cost_usd, 0.5)
        self.assertEqual(usage_from_openai({"input_tokens": 10, "output_tokens": 2, "cost_in_usd_ticks": 10**10}).reported_cost_usd, 1)
        self.assertIsNone(usage_from_openai({"prompt_tokens": 10, "completion_tokens": 2}).reported_cost_usd)


@unittest.skipUnless(INSTALLED, "openai not installed")
class RealClientTest(unittest.TestCase):
    """Through the real OpenAI client, pointed at other hosts, on a fake network."""

    def client(self, base_url: Optional[str], extra: Dict[str, Any]) -> Any:
        def handle(request: Any) -> Any:
            body = json.loads(request.content)
            if request.url.path.endswith("/responses"):
                return httpx.Response(200, json={
                    "id": "resp_1", "object": "response", "created_at": 1, "model": body["model"], "status": "completed",
                    "output": [], "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                    "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120, **extra},
                })  # fmt: skip
            usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, **extra}
            if body.get("stream"):
                chunk = lambda **x: {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": body["model"], **x}  # noqa: E731
                lines = [chunk(choices=[{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]), chunk(choices=[], usage=usage)]
                text = "".join(f"data: {json.dumps(x)}\n\n" for x in lines) + "data: [DONE]\n\n"
                return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={
                "id": "c", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}], "usage": usage,
            })  # fmt: skip

        kwargs = {"base_url": base_url} if base_url else {}
        return openai.OpenAI(api_key="x", http_client=httpx.Client(transport=httpx.MockTransport(handle)), max_retries=0, **kwargs)

    def test_another_host_is_recorded_with_its_reported_cost(self):
        api = Api([allow()])
        lc = new_lc(api, "off")
        cost = {"cost": 0.0042, "is_byok": False}
        router = lc.wrap_openai(self.client("https://openrouter.ai/api/v1", cost))
        router.chat.completions.create(**{**OM, "model": "anthropic/claude-sonnet-4.5"})
        for _ in router.chat.completions.create(**{**OM, "model": "anthropic/claude-sonnet-4.5", "stream": True}):
            pass
        router.responses.create(model="nousresearch/hermes-4-405b", input="hi")
        # A host that doesn't report its cost: priced from its table, any cost-like field ignored.
        lc.wrap_openai(self.client("https://api.together.ai/v1", cost)).chat.completions.create(**{**OM, "model": "moonshotai/Kimi-K3"})
        lc.wrap_openai(self.client(None, {})).chat.completions.create(**OM)
        # A host Lancelot doesn't know, named by the wrapper; a copy keeps the name.
        named = lc.wrap_openai(self.client("http://localhost:8000/v1", {}), provider="vLLM")
        named.with_options(timeout=5).chat.completions.create(**{**OM, "model": "Hermes-4-70B"})
        lc.shutdown()
        self.assertEqual(
            [(e["provider"], e["model"], e.get("cost_usd")) for e in api.events()],
            [
                ("openrouter", "anthropic/claude-sonnet-4.5", 0.0042),
                ("openrouter", "anthropic/claude-sonnet-4.5", 0.0042),
                ("openrouter", "nousresearch/hermes-4-405b", 0.0042),
                ("together", "moonshotai/Kimi-K3", None),
                ("openai", "gpt-5-mini", None),
                ("vllm", "Hermes-4-70B", None),
            ],
        )

    def test_shadow_checks_a_call_as_the_provider_that_bills_it(self):
        api = Api([allow()])
        lc = new_lc(api, "shadow")
        groq = lc.wrap_openai(self.client("https://api.groq.com/openai/v1", {}))
        groq.chat.completions.create(**{**OM, "model": "openai/gpt-oss-120b"})
        groq.with_options(timeout=5).chat.completions.create(**{**OM, "model": "openai/gpt-oss-120b"})
        lc.shutdown()
        checks: List[Dict[str, Any]] = api.posts("/api/v1/authorize")
        self.assertEqual([c["provider"] for c in checks], ["groq", "groq"])
        self.assertEqual([e["provider"] for e in api.events()], ["groq", "groq"])

    def test_the_cloud_that_bills_a_call(self):
        api = Api([allow()])
        lc = new_lc(api, "off")
        azure = "https://acme.openai.azure.com/openai/v1"
        lc.wrap_openai(self.client(None, {})).chat.completions.create(**OM)
        lc.wrap_openai(self.client(azure, {})).chat.completions.create(**OM)
        # Naming the provider doesn't lose the cloud, and a copy keeps it.
        lc.wrap_openai(self.client(azure, {}), provider="xai").with_options(timeout=5).chat.completions.create(**OM)
        # A proxy hides the cloud, so the wrapper names it. A wrong name is left out rather than failing the batch.
        lc.wrap_openai(self.client("http://localhost:4000/v1", {}), billed_by="aws").with_options(timeout=5).chat.completions.create(**OM)
        lc.wrap_openai(self.client("http://localhost:4000/v1", {}), billed_by="Amazon").chat.completions.create(**OM)
        lc.track(None, "anthropic", "claude-haiku-4-5", 1, 1, billed_by="aws")
        lc.track_cost("aws", "polly", "characters", 5, cost_usd=0.01, billed_by="aws")
        lc.shutdown()
        self.assertEqual([e.get("billed_by") for e in api.events()], [None, "azure", "azure", "aws", None, "aws", "aws"])
        self.assertEqual(api.events()[2]["provider"], "xai")


class CloudClientTest(unittest.TestCase):
    """Anthropic's own client, pointed at each cloud, and Gemini's."""

    def test_claude_on_each_cloud(self):
        try:
            import anthropic
        except ImportError:
            self.skipTest("anthropic not installed")

        def handle(request: Any) -> Any:
            return httpx.Response(200, json={
                "id": "m", "type": "message", "role": "assistant", "model": "claude-haiku-4-5", "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 2},
            })  # fmt: skip

        api = Api([allow()])
        lc = new_lc(api, "off")
        for url in (None, "https://bedrock-runtime.us-east-1.amazonaws.com", "https://acme.services.ai.azure.com/anthropic/", "https://aiplatform.googleapis.com/v1"):
            kwargs = {"base_url": url} if url else {}
            real = anthropic.Anthropic(api_key="x", http_client=httpx.Client(transport=httpx.MockTransport(handle)), max_retries=0, **kwargs)
            lc.wrap_anthropic(real).messages.create(model="claude-haiku-4-5", max_tokens=10, messages=[{"role": "user", "content": "hi"}])
        lc.shutdown()
        self.assertEqual([(e["provider"], e.get("billed_by")) for e in api.events()], [("anthropic", c) for c in (None, "aws", "azure", "gcp")])


if __name__ == "__main__":
    unittest.main()
