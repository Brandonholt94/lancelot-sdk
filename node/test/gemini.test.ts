// Google's Gen AI SDK on a fake Gemini API: every request it sends is recorded
// once, including the ones its function-calling loop sends inside a single
// generateContent(), and the ones chats send.
import assert from "node:assert/strict";
import { test } from "node:test";
import { GoogleGenAI } from "@google/genai";
import { Lancelot, LancelotBlockedError, wrapGemini } from "../src/index.ts";
import { GEMINI_THINKING_ALLOWANCE, describeGemini } from "../src/authorize.ts";
import { capOutput } from "../src/wrap.ts";
import { usageFromGemini } from "../src/usage.ts";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Any = any;
type Mode = "off" | "shadow" | "enforce";

const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status, headers: { "content-type": "application/json" } });

/** A fake Gemini API. `toolTurns` answers that many requests with a function call first. */
class Gemini {
  sent = 0;
  toolTurns = 0;
  usage: Any = { promptTokenCount: 100, candidatesTokenCount: 20, thoughtsTokenCount: 30, cachedContentTokenCount: 40, totalTokenCount: 150 };
  paths: string[] = [];

  fetch = async (url: unknown, init: Any): Promise<Response> => {
    this.sent++;
    const u = new URL(String(url));
    this.paths.push(u.pathname);
    JSON.parse(init.body);
    const tool = this.toolTurns-- > 0;
    const parts = tool ? [{ functionCall: { name: "add", args: { a: 1 } } }] : [{ text: "hi" }];
    const answer = (x: Any) => ({ candidates: [{ content: { role: "model", parts }, index: 0, ...x }], modelVersion: "gemini-2.5-flash", responseId: `r${this.sent}` });
    if (!u.pathname.endsWith(":streamGenerateContent")) return json({ ...answer({ finishReason: "STOP" }), usageMetadata: this.usage });
    const chunks = [
      { ...answer({}), usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 5, totalTokenCount: 105 } },
      { ...answer({ finishReason: "STOP" }), usageMetadata: this.usage },
    ];
    return new Response(chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join(""), { headers: { "content-type": "text/event-stream" } });
  };
}

function setup(mode: Mode = "off", decision: "allow" | "refuse" = "allow") {
  const net = new Gemini();
  const events: Any[] = [];
  const checks: Any[] = [];
  const fetch = (async (url: unknown, init: Any) => {
    const path = new URL(String(url)).pathname;
    const body = init?.body ? JSON.parse(init.body) : null;
    if (path.endsWith("/events")) events.push(...body.events);
    if (path.endsWith("/authorize")) {
      checks.push(body);
      return json({ decision, id: "a1", observe: mode === "shadow" });
    }
    return json({ ok: true });
  }) as typeof globalThis.fetch;
  const lc = new Lancelot({ apiKey: "lc_test", baseUrl: "https://lancelot.test", authorization: mode, fetch });
  const ai = new GoogleGenAI({ apiKey: "x", httpOptions: { fetch: net.fetch as Any, retryOptions: { attempts: 1 } } });
  return {
    net,
    events,
    checks,
    lc,
    ai: wrapGemini(lc, ai, { customerId: "c1" }) as Any,
    async done() {
      await new Promise((r) => setTimeout(r, 10));
      await lc.flush();
    },
  };
}

const callable = (calls: string[]) => ({
  tool: async () => ({ functionDeclarations: [{ name: "add", description: "adds", parameters: { type: "OBJECT", properties: {} } }] }),
  callTool: async (fcs: Any[]) => {
    calls.push(...fcs.map((f) => f.name));
    return fcs.map((f) => ({ functionResponse: { name: f.name, response: { result: 2 } } }));
  },
});

test("gemini: generateContent is recorded with thinking as output and cached reads", async () => {
  const x = setup();
  const r = await x.ai.models.generateContent({ model: "gemini-2.5-flash", contents: "hello" });
  assert.equal(r.text, "hi");
  await x.done();
  assert.equal(x.events.length, 1);
  const e = x.events[0];
  assert.equal(e.provider, "google");
  assert.equal(e.model, "gemini-2.5-flash");
  assert.equal(e.customer_id, "c1");
  assert.equal(e.input_tokens, 100);
  assert.equal(e.output_tokens, 50);
  assert.equal(e.cached_input_tokens, 40);
  assert.equal(e.cost_usd, undefined); // priced by Lancelot from the tokens
  assert.equal(x.ai.models, x.ai.models, "one models resource");
});

test("gemini: a stream is recorded once, with the final usage", async () => {
  const x = setup();
  const stream = await x.ai.models.generateContentStream({ model: "models/gemini-2.5-flash", contents: "hello" });
  let text = "";
  for await (const c of stream) text += c.text ?? "";
  assert.equal(text, "hihi");
  await x.done();
  assert.equal(x.events.length, 1);
  assert.equal(x.events[0].output_tokens, 50);
  assert.equal(x.events[0].model, "gemini-2.5-flash");
});

test("gemini: each request automatic function calling sends is recorded", async () => {
  const x = setup();
  x.net.toolTurns = 2;
  const calls: string[] = [];
  const r = await x.ai.models.generateContent({ model: "gemini-2.5-flash", contents: "add", config: { tools: [callable(calls)] } });
  assert.equal(r.text, "hi");
  assert.deepEqual(calls, ["add", "add"]);
  await x.done();
  assert.equal(x.net.sent, 3);
  assert.equal(x.events.length, 3, "one event per request, not one per generateContent()");

  const y = setup();
  y.net.toolTurns = 1;
  const stream = await y.ai.models.generateContentStream({ model: "gemini-2.5-flash", contents: "add", config: { tools: [callable([])] } });
  for await (const _ of stream) void _;
  await y.done();
  assert.equal(y.net.sent, 2);
  assert.equal(y.events.length, 2);
});

test("gemini: chats send through the wrapped client", async () => {
  const x = setup();
  const chat = x.ai.chats.create({ model: "gemini-2.5-flash" });
  await chat.sendMessage({ message: "one" });
  const stream = await chat.sendMessageStream({ message: "two" });
  for await (const _ of stream) void _;
  assert.ok(chat.getHistory().length >= 4, "the chat kept both turns");
  await x.done();
  assert.equal(x.net.sent, 2);
  assert.equal(x.events.length, 2);
  assert.ok(x.events.every((e: Any) => e.customer_id === "c1" && e.provider === "google"));
});

test("gemini: usage, and Vertex provisioned throughput costs nothing per call", () => {
  assert.equal(usageFromGemini({ promptTokenCount: 10, candidatesTokenCount: 2, trafficType: "PROVISIONED_THROUGHPUT" })?.reportedCostUsd, 0);
  assert.equal(usageFromGemini({ promptTokenCount: 10, candidatesTokenCount: 2, trafficType: "ON_DEMAND" })?.reportedCostUsd, undefined);
  assert.deepEqual(usageFromGemini({ promptTokenCount: 10, toolUsePromptTokenCount: 5, candidatesTokenCount: 2 }), { inputTokens: 15, outputTokens: 2, cachedInputTokens: 0 });
  assert.equal(usageFromGemini({}), null);
});

test("gemini: shadow checks each request with its ceiling, and the event carries its key", async () => {
  const x = setup("shadow");
  await x.ai.models.generateContent({ model: "gemini-2.5-flash", contents: "hello", config: { maxOutputTokens: 300, thinkingConfig: { thinkingBudget: 200 } } });
  await x.done();
  assert.equal(x.checks.length, 1);
  assert.equal(x.checks[0].provider, "google");
  assert.equal(x.checks[0].model, "gemini-2.5-flash");
  assert.equal(x.checks[0].unbounded_reason, undefined);
  assert.equal(x.checks[0].max_output_tokens, 500, "the output limit plus the thinking budget");
  assert.equal(x.events.length, 1);
  assert.equal(x.events[0].authorization_key, x.checks[0].key);

  // Each request of the function-calling loop is checked, its tools measured as the declarations Google receives.
  const y = setup("shadow");
  y.net.toolTurns = 1;
  await y.ai.models.generateContent({ model: "gemini-3.1-pro-preview", contents: "add", config: { maxOutputTokens: 300, tools: [callable([])] } });
  await y.done();
  assert.equal(y.checks.length, 2);
  for (const c of y.checks) {
    assert.equal(c.unbounded_reason, undefined);
    assert.equal(c.tools, true);
    assert.equal(c.max_output_tokens, 300 + GEMINI_THINKING_ALLOWANCE);
  }
  assert.ok(y.checks[1].input_bytes > y.checks[0].input_bytes, "the second request carries the call and its result");
});

test("gemini: a request's ceiling, and what leaves it unbounded", () => {
  const d = (config: Any, contents: Any = "hello", extra: Any = {}) => describeGemini({ model: "models/gemini-3-flash-preview", contents, config, ...extra });
  const plain = d({ maxOutputTokens: 100, systemInstruction: "be brief", temperature: 0.2, safetySettings: [], labels: { team: "a" }, httpOptions: { timeout: 5 } });
  assert.deepEqual({ ...plain, input_bytes: 0 }, { provider: "google", model: "gemini-3-flash-preview", input_bytes: 0, images: 0, messages: 2, tools: false, max_output_tokens: 100 + GEMINI_THINKING_ALLOWANCE });
  assert.ok(plain.input_bytes >= "hello".length + "be brief".length);
  assert.equal(d({ maxOutputTokens: 100, thinkingConfig: { thinkingBudget: 0 } }).max_output_tokens, 100);
  assert.equal(d({ maxOutputTokens: 100, thinkingConfig: { thinkingBudget: -1 } }).max_output_tokens, 100 + GEMINI_THINKING_ALLOWANCE, "dynamic thinking");
  assert.equal(d({ maxOutputTokens: 100, thinkingConfig: { thinkingLevel: "LOW" } }).max_output_tokens, 100 + GEMINI_THINKING_ALLOWANCE);
  assert.equal(d({}).max_output_tokens, undefined, "no output limit: the server answers no_max_output");
  assert.equal(d({ maxOutputTokens: 100, serviceTier: "flex" }).unbounded_reason, undefined, "flex costs less than the list price");
  assert.equal(d({ maxOutputTokens: 100, responseModalities: ["TEXT"], responseSchema: { type: "OBJECT" } }).tools, true);

  // Images count; their data is never measured as text. Other media has no ceiling.
  const image = { inlineData: { mimeType: "image/png", data: "A".repeat(100_000) } };
  const withImage = d({ maxOutputTokens: 10 }, [{ role: "user", parts: [{ text: "what is this" }, image, { fileData: { mimeType: "image/jpeg", fileUri: "gs://b/x.jpg" } }] }]);
  assert.equal(withImage.images, 2);
  assert.ok(withImage.input_bytes < 1_000);
  assert.equal(withImage.unbounded_reason, undefined);
  for (const [part, reason] of [
    [{ inlineData: { mimeType: "application/pdf", data: "x" } }, "documents"],
    [{ fileData: { fileUri: "https://x/y" } }, "documents"],
    [{ inlineData: { mimeType: "audio/mp3", data: "x" } }, "audio"],
    [{ fileData: { mimeType: "video/mp4", fileUri: "gs://b/v.mp4" } }, "video"],
  ] as const) {
    assert.equal(d({ maxOutputTokens: 10 }, [part]).unbounded_reason, reason, JSON.stringify(part));
  }
  for (const [config, reason] of [
    [{ tools: [{ googleSearch: {} }] }, "server_tools"],
    [{ tools: [{ codeExecution: {} }] }, "server_tools"],
    [{ tools: [{ urlContext: {} }] }, "server_tools"],
    [{ tools: [{ functionDeclarations: [{ name: "f" }], googleMaps: {} }] }, "server_tools"],
    [{ tools: [{ mcpServers: [{ name: "m" }] }] }, "mcp_servers"],
    [{ cachedContent: "cachedContents/abc" }, "cached_content"],
    [{ candidateCount: 2 }, "candidate_count"],
    [{ serviceTier: "priority" }, "service_tier"],
    [{ responseModalities: ["TEXT", "IMAGE"] }, "output_modalities"],
    [{ speechConfig: { voiceConfig: {} } }, "speechConfig"],
    [{ routingConfig: { autoMode: {} } }, "routingConfig"],
    [{ continuationToken: "t" }, "continuationToken"],
    [{ somethingNew: 1 }, "somethingNew"],
  ] as const) {
    assert.equal(d({ maxOutputTokens: 10, ...config }).unbounded_reason, reason, JSON.stringify(config));
  }
  assert.equal(d({ maxOutputTokens: 10, tools: [{ functionDeclarations: [{ name: "f" }] }] }).unbounded_reason, undefined);
  assert.equal(d({ maxOutputTokens: 10, tools: [callable([])] }).unbounded_reason, "automatic_function_calling", "a loop checked as one request");
  assert.equal(d({ maxOutputTokens: 10 }, "x", { other: 1 }).unbounded_reason, "other");
});

test("gemini: enforce sends nothing that was refused, and refuses what it can't check", async () => {
  const x = setup("enforce", "refuse");
  await assert.rejects(x.ai.models.generateContent({ model: "gemini-2.5-flash", contents: "hello" }), (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_refused");
  assert.equal(x.net.sent, 0);
  assert.throws(() => x.ai.models.embedContent({ model: "gemini-embedding-001", contents: "hi" }), (e: unknown) => e instanceof LancelotBlockedError && e.reason === "authorization_unsupported");

  const y = setup("enforce", "allow");
  await y.ai.models.generateContent({ model: "gemini-2.5-flash", contents: "hello" });
  await y.done();
  assert.equal(y.net.sent, 1);
  assert.equal(y.events.length, 1);
});

test("gemini: an SDK without per-request methods is observed at its public ones", async () => {
  const lcEvents: Any[] = [];
  const fetch = (async (_url: unknown, init: Any) => {
    lcEvents.push(...(JSON.parse(init.body).events ?? []));
    return json({ ok: true });
  }) as typeof globalThis.fetch;
  const lc = new Lancelot({ apiKey: "lc_test", baseUrl: "https://lancelot.test", fetch });
  const response = { usageMetadata: { promptTokenCount: 7, candidatesTokenCount: 3 }, modelVersion: "gemini-3-flash-preview" };
  const ai = wrapGemini(lc, { models: { generateContent: async () => response } }) as Any;
  assert.equal(await ai.models.generateContent({ model: "gemini-3-flash-preview", contents: "x" }), response);
  await lc.flush();
  assert.equal(lcEvents.length, 1);
  assert.equal(lcEvents[0].input_tokens, 7);
});

test("gemini: the answer-length cap leaves calls that think alone", () => {
  const p = (config?: Any) => ({ model: "gemini-2.5-flash", contents: "x", ...(config ? { config } : {}) });
  assert.deepEqual(capOutput("google", ["models", "generateContent"], p(), 100), p());
  assert.deepEqual(capOutput("google", ["models", "generateContent"], p({ maxOutputTokens: 500 }), 100), p({ maxOutputTokens: 500 }));
  const off = { thinkingConfig: { thinkingBudget: 0 } };
  assert.deepEqual(capOutput("google", ["models", "generateContent"], p({ ...off, maxOutputTokens: 500 }), 100), p({ ...off, maxOutputTokens: 100 }));
  assert.deepEqual(capOutput("google", ["models", "generateContent"], p({ ...off, maxOutputTokens: 50 }), 100), p({ ...off, maxOutputTokens: 50 }));
  assert.deepEqual(capOutput("google", ["models", "generateContent"], p(off), 100), p({ ...off, maxOutputTokens: 100 }));
});
