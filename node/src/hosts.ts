/**
 * Who bills a call sent with OpenAI's client, read from the client's base URL.
 *
 * Many hosts take OpenAI's client with their own base URL: open models on
 * Together, Groq or Fireworks, DeepSeek's and xAI's own APIs, routers such as
 * OpenRouter. Each sets its own prices, so a call is recorded under the host
 * that billed it and priced from that host's table, or at the cost the host
 * reported in its response. A router resells other vendors' models, named
 * "vendor/model": the server records its calls under the vendor.
 *
 * Any other host stays "openai", as before: proxies such as Helicone, Portkey
 * and LiteLLM mostly carry OpenAI's own models at OpenAI's prices. Pass
 * `provider` to the wrapper when a host isn't listed.
 *
 * Keep in step with HOSTS in the Python SDK (lancelotwatch/_hosts.py).
 */
import type { Cloud } from "./types.ts";

export interface OpenAIRoute {
  /** The provider a call is recorded and priced under. */
  provider: string;
  /** The host reports each call's cost in its response: that cost is used as is. */
  reportsCost: boolean;
}

/** Hostname (or the domain it ends with), provider, whether the host reports each call's cost. */
const HOSTS: ReadonlyArray<readonly [host: string, provider: string, reportsCost?: boolean]> = [
  ["api.openai.com", "openai"], // and regional hosts such as eu.api.openai.com
  // Azure OpenAI: the response names the model, not the deployment.
  ["openai.azure.com", "openai"],
  ["services.ai.azure.com", "openai"],
  // Routers: "vendor/model", recorded under the vendor (see ROUTERS on the server).
  ["openrouter.ai", "openrouter", true], // and us. / eu.openrouter.ai
  ["ai-gateway.vercel.sh", "vercel"],
  ["gateway.ai.cloudflare.com", "cloudflare"],
  // Hosts with their own prices.
  ["api.together.ai", "together"],
  ["api.together.xyz", "together"],
  ["api.groq.com", "groq"],
  ["api.fireworks.ai", "fireworks"],
  ["api.deepseek.com", "deepseek"],
  ["api.grok.com", "xai", true], // and us.api.grok.com
  ["api.x.ai", "xai", true],
  ["inference-api.nousresearch.com", "nous", true],
  ["api.mistral.ai", "mistral"],
  ["api.cerebras.ai", "cerebras"],
  ["api.perplexity.ai", "perplexity", true],
  ["generativelanguage.googleapis.com", "google"],
];

const OPENAI: OpenAIRoute = { provider: "openai", reportsCost: false };

function hostname(baseURL: string): string | null {
  try {
    return new URL(baseURL).hostname.toLowerCase();
  } catch {
    return null;
  }
}

/** Keep in step with CLOUDS in the Python SDK. */
const CLOUDS: ReadonlyArray<readonly [host: RegExp, cloud: Cloud]> = [
  // Amazon Bedrock (and its OpenAI-compatible endpoint), private endpoints too, and Claude Platform on AWS.
  [/(?:^|\.)(?:bedrock-(?:runtime|mantle)(?:-fips)?|aws-external-anthropic)\.[a-z0-9-]+\.(?:(?:vpce\.)?amazonaws\.com|api\.aws)$/, "aws"],
  // Azure OpenAI and Microsoft Foundry.
  [/\.(?:(?:openai|services\.ai|cognitiveservices)\.azure\.(?:com|us)|models\.ai\.azure\.com|api\.cognitive\.microsoft\.com)$/, "azure"],
  // Vertex AI, in one region or global, and the Gemini API.
  [/^(?:[a-z0-9-]+-)?aiplatform\.(?:[a-z0-9-]+\.rep\.)?googleapis\.com$/, "gcp"],
  [/^generativelanguage\.googleapis\.com$/, "gcp"],
];

/** The cloud whose bill has this client's calls, whoever makes the model. undefined: the model's maker bills them, or the host is a proxy. */
export function cloudOf(baseURL: unknown): Cloud | undefined {
  const host = typeof baseURL === "string" ? hostname(baseURL) : null;
  return host ? CLOUDS.find(([re]) => re.test(host))?.[1] : undefined;
}

/** The route for a client's base URL. Unknown or missing: "openai", as before. */
export function openAIRoute(baseURL: string | undefined): OpenAIRoute {
  return knownRoute(baseURL) ?? OPENAI;
}

/** The route for a base URL on the list above, or undefined. */
export function knownRoute(baseURL: string | undefined): OpenAIRoute | undefined {
  const host = baseURL ? hostname(baseURL) : null;
  if (!host) return undefined;
  for (const [h, provider, reportsCost] of HOSTS) {
    if (host === h || host.endsWith(`.${h}`)) return { provider, reportsCost: !!reportsCost };
  }
  return undefined;
}
