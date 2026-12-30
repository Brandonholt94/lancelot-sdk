import assert from "node:assert/strict";
import { test } from "node:test";
import { cloudOf, openAIRoute } from "../src/hosts.ts";
import { reportedCostUsd, usageFromOpenAI } from "../src/usage.ts";

test("hosts: a client's base URL names who bills its calls", () => {
  const cases: [string | undefined, string, boolean][] = [
    [undefined, "openai", false],
    ["https://api.openai.com/v1", "openai", false],
    ["https://eu.api.openai.com/v1", "openai", false],
    ["https://my-team.openai.azure.com/openai/v1", "openai", false],
    ["https://my-proj.services.ai.azure.com/openai/v1/", "openai", false],
    ["https://openrouter.ai/api/v1", "openrouter", true],
    ["https://eu.openrouter.ai/api/v1", "openrouter", true],
    ["https://ai-gateway.vercel.sh/v1", "vercel", false],
    ["https://gateway.ai.cloudflare.com/v1/acct/gw/compat", "cloudflare", false],
    ["https://api.together.ai/v1", "together", false],
    ["https://api.together.xyz/v1", "together", false],
    ["https://api.groq.com/openai/v1", "groq", false],
    ["https://api.fireworks.ai/inference/v1", "fireworks", false],
    ["https://api.deepseek.com", "deepseek", false],
    ["https://API.X.AI/v1", "xai", true],
    ["https://us.api.grok.com/v1", "xai", true],
    ["https://inference-api.nousresearch.com/v1", "nous", true],
    ["https://api.mistral.ai/openai/v1", "mistral", false],
    ["https://api.cerebras.ai/v1", "cerebras", false],
    ["https://api.perplexity.ai/v1", "perplexity", true],
    ["https://generativelanguage.googleapis.com/v1beta/openai/", "google", false],
    // Unknown hosts, gateways and proxies keep OpenAI's prices, as before.
    ["https://oai.helicone.ai/v1", "openai", false],
    ["http://localhost:8000/v1", "openai", false],
    ["https://evil-openrouter.ai/api/v1", "openai", false], // a lookalike domain is not the host
    ["not a url", "openai", false],
  ];
  for (const [url, provider, reportsCost] of cases) {
    assert.deepEqual(openAIRoute(url), { provider, reportsCost }, String(url));
  }
});

test("hosts: the cost a host reports in its usage block", () => {
  // OpenRouter: credits are US dollars.
  assert.equal(reportedCostUsd({ prompt_tokens: 10, cost: 0.0012 }), 0.0012);
  // With your own key, the provider also bills that key the upstream cost.
  assert.equal(reportedCostUsd({ cost: 0.0005, is_byok: true, cost_details: { upstream_inference_cost: 0.01 } }), 0.0105);
  assert.equal(reportedCostUsd({ cost: 0.0012, is_byok: false, cost_details: { upstream_inference_cost: 0.01 } }), 0.0012);
  // Perplexity: an object in dollars.
  assert.equal(reportedCostUsd({ cost: { currency: "USD", input_cost: 0.001, output_cost: 0.002, total_cost: 0.003 } }), 0.003);
  assert.equal(reportedCostUsd({ cost: { currency: "EUR", total_cost: 0.003 } }), undefined);
  // xAI: 1e10 ticks to the dollar, or nano-dollars.
  assert.equal(reportedCostUsd({ cost_in_usd_ticks: 158_000_000 }), 0.0158);
  assert.equal(reportedCostUsd({ cost_in_nano_usd: 2_500_000 }), 0.0025);
  // Nothing usable.
  for (const u of [{}, { cost: -1 }, { cost: "0.1" }, { cost: Number.NaN }, { cost_in_usd_ticks: -5 }]) assert.equal(reportedCostUsd(u), undefined);
  // Carried through both usage shapes.
  assert.equal(usageFromOpenAI({ prompt_tokens: 10, completion_tokens: 2, cost: 0.5 })?.reportedCostUsd, 0.5);
  assert.equal(usageFromOpenAI({ input_tokens: 10, output_tokens: 2, cost_in_usd_ticks: 1e10 })?.reportedCostUsd, 1);
  assert.equal("reportedCostUsd" in (usageFromOpenAI({ prompt_tokens: 10, completion_tokens: 2 }) ?? {}), false);
});

// Keep in step with test_hosts.py in the Python SDK.
test("hosts: the cloud whose bill has a client's calls", () => {
  const cases: [string | undefined, string | undefined][] = [
    ["https://bedrock-runtime.us-east-1.amazonaws.com", "aws"],
    ["https://bedrock-runtime-fips.us-gov-west-1.amazonaws.com/openai/v1", "aws"],
    ["https://vpce-0ab-1.bedrock-runtime.eu-west-1.vpce.amazonaws.com", "aws"],
    ["https://bedrock-mantle.us-west-2.api.aws/v1", "aws"],
    ["https://aws-external-anthropic.us-east-1.api.aws", "aws"],
    ["https://my-team.openai.azure.com/openai/v1", "azure"],
    ["https://My-Proj.services.ai.azure.com/anthropic/", "azure"],
    ["https://my-team.cognitiveservices.azure.com/openai", "azure"],
    ["https://eastus.api.cognitive.microsoft.com/openai", "azure"],
    ["https://llama-x.eastus2.models.ai.azure.com", "azure"],
    ["https://models.inference.ai.azure.com", undefined],
    ["https://us-east5-aiplatform.googleapis.com/v1", "gcp"],
    ["https://aiplatform.googleapis.com/v1", "gcp"],
    ["https://aiplatform.us.rep.googleapis.com/v1", "gcp"],
    ["https://generativelanguage.googleapis.com/v1beta/openai/", "gcp"],
    ["https://api.openai.com/v1", undefined],
    ["https://api.anthropic.com", undefined],
    ["https://openrouter.ai/api/v1", undefined],
    ["https://s3.us-east-1.amazonaws.com", undefined],
    ["https://bedrock-runtime.us-east-1.amazonaws.com.evil.example", undefined],
    ["https://evil-bedrock-runtime.us-east-1.amazonaws.com", undefined],
    ["https://notopenai.azure.com", undefined],
    ["https://openai.azure.com.evil.example", undefined],
    ["http://localhost:4000", undefined],
    ["not a url", undefined],
    [undefined, undefined],
  ];
  for (const [url, cloud] of cases) assert.equal(cloudOf(url), cloud, String(url));
});
