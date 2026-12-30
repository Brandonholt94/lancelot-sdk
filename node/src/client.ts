import { type ApprovalInfo, type AuthorizationMode, Authorizer, approvalInfo } from "./authorize.ts";
import type { ConfirmedBy, CostEvent, CustomerFlags, LancelotOptions, Outcome, OutcomeDetails, RunHandle, RunOptions, UsageEvent, WrapOptions } from "./types.ts";

const CONFIRMERS: ReadonlySet<string> = new Set<ConfirmedBy>(["code", "human", "customer", "evaluator"]);
import { type GuardSignal, Guard, type WirePolicy } from "./guard.ts";
import { type RunState, currentRun, handleFor, newRunState, runWithin } from "./run.ts";
import { SDK_VERSION } from "./version.ts";

export type BlockedReason =
  | "paused"
  | "throttled"
  | "runaway"
  | "budget"
  /** Spending authorization refused this attempt: a budget had no room, the request had no provable ceiling, or its agent may not use that model. */
  | "authorization_refused"
  /** Lancelot couldn't answer in time and a hard budget (or a cold start) applies. */
  | "authorization_unavailable"
  /** This attempt's permission was already granted to another attempt, or the request changed under its key. */
  | "authorization_duplicate"
  /** This kind of call can't be authorized before it starts (messages.stream()); use messages.create({ stream: true }) or messages.parse(). */
  | "authorization_unsupported"
  /** Over the agent's approval threshold: held, with nothing spent, until a person approves. Thrown as LancelotHeldError. */
  | "authorization_held"
  /** Over the agent's approval threshold, with no reason to show the person asked: set `reason` in lc.run() or the wrapper's options. */
  | "authorization_reason_required";

/** Tracked calls older than this are history (backfills, imports), not live spend. */
const LIVE_WINDOW_MS = 5 * 60_000;

const REASON_TEXT: Record<BlockedReason, string> = {
  paused: "is paused",
  throttled: "is over their calls-per-minute limit",
  runaway: "was stopped by Lancelot's emergency stop (runaway usage)",
  budget: "has reached their AI budget",
  authorization_refused: "was refused by a Lancelot spending check",
  authorization_unavailable: "couldn't be authorized: Lancelot didn't answer and a hard budget applies",
  authorization_duplicate: "reused a permission another attempt holds",
  authorization_unsupported: "can't be authorized before it starts; use messages.create({ stream: true })",
  authorization_held: "is waiting for a person to approve it",
  authorization_reason_required: "needs a person's approval and gave no reason: set reason in lc.run(), run.reason() or the wrapper's options",
};

/**
 * Thrown before a model call when the customer is paused, over their
 * calls-per-minute limit ("throttled"), stopped by the emergency stop
 * ("runaway"), or over their hourly or daily budget ("budget"). Catch it to
 * show your own message.
 */
export class LancelotBlockedError extends Error {
  readonly customerId: string;
  readonly reason: BlockedReason;
  /**
   * For authorization refusals: why ("budget", "missing_run_id", "approval_denied", the part with no ceiling such as
   * "no_max_output", or an agent's model rule: "model_not_allowed", "vendor_not_allowed", "model_unknown").
   * A plain string: newer servers may send reasons this version doesn't list.
   */
  readonly detail?: string;
  /** For authorization refusals: the budget that stopped the call (scope, period, mode, available). */
  readonly limiting?: Record<string, unknown> | null;
  /** For a model rule's refusal: the model refused ("provider/model"). It may be a fallback in OpenRouter's "models" list. */
  readonly refusedModel?: string;
  constructor(
    customerId: string,
    reason: BlockedReason,
    extra: { detail?: string; limiting?: Record<string, unknown> | null; refusedModel?: string } = {},
  ) {
    const why = [extra.detail, extra.refusedModel].filter(Boolean).join(": ");
    super(`Lancelot: ${customerId ? `customer ${customerId}` : "this call"} ${REASON_TEXT[reason]}${why ? ` (${why})` : ""}`);
    this.name = "LancelotBlockedError";
    this.customerId = customerId;
    this.reason = reason;
    this.detail = extra.detail;
    this.limiting = extra.limiting;
    if (extra.refusedModel) this.refusedModel = extra.refusedModel;
  }
}

/**
 * Thrown before a call that would take an agent past its approval threshold.
 * Nothing was sent or spent. A person approves or denies at `approvalUrl`
 * (or in Slack); then retry the same call, e.g. after lc.waitForApproval(e).
 * The retry is checked from scratch: budgets still apply.
 */
export class LancelotHeldError extends LancelotBlockedError {
  readonly approvalId: string;
  readonly approvalUrl: string | null;
  readonly expiresAt: string | null;
  readonly approval: ApprovalInfo;
  constructor(customerId: string, approval: ApprovalInfo) {
    super(customerId, "authorization_held", { detail: approval.url ?? undefined });
    this.name = "LancelotHeldError";
    this.approval = approval;
    this.approvalId = approval.id;
    this.approvalUrl = approval.url;
    this.expiresAt = approval.expiresAt;
  }
}

/** Lancelot's own error, or the one the Vercel AI SDK wrapped when a retry was refused. */
function refusalIn(e: unknown): LancelotBlockedError | undefined {
  const wrapped = e as { lastError?: unknown; cause?: unknown } | null | undefined;
  return [e, wrapped?.lastError, wrapped?.cause].find((x) => x instanceof LancelotBlockedError);
}

/** Where a request ends up: pending is only returned when waitForApproval timed out. */
export type ApprovalStatus = "pending" | "approved" | "denied" | "expired" | "used";

type WireFlags = {
  customer_id: string;
  throttled?: boolean;
  paused?: boolean;
  throttle_cpm?: number | null;
  downgrade?: { from_model: string; to_model: string } | null;
  max_output_tokens?: number | null;
};

/** Older servers send only throttled: true. Treat that as this many calls per minute. */
const DEFAULT_THROTTLE_CPM = 10;

type WireEvent = {
  customer_id?: string;
  provider: string;
  model: string;
  input_tokens: number;
  output_tokens: number;
  cached_input_tokens: number;
  cache_write_input_tokens?: number;
  cache_write_1h_input_tokens?: number;
  feature?: string;
  occurred_at: string;
  idempotency_key?: string;
  unit?: string;
  quantity?: number;
  cost_usd?: number;
  workflow?: string;
  run_id?: string;
  step?: string;
  attempt?: number;
  agent_id?: string;
  owner?: { type: string; id: string };
  tags?: Record<string, string>;
  authorization_key?: string;
  authorization_latency_ms?: number;
  billed_by?: string;
};

type WireOutcome = {
  run_id: string;
  customer_id?: string;
  workflow?: string;
  agent_id?: string;
  owner?: { type: string; id: string };
  outcome: Outcome;
  confirmed_by?: ConfirmedBy;
  label?: string;
  units_delivered?: number;
  human_review_seconds?: number;
  human_review_cost_usd?: number;
  completed_at: string;
};

const CLOUDS = new Set(["aws", "azure", "gcp"]);
const UNIT = /^[a-z][a-z0-9_]{1,31}$/;
const TAG_KEY = /^[a-z][a-z0-9_]{0,39}$/;

// SDK traffic has its own host, separate from the dashboard (app.lancelot.watch),
// so ingestion can move to other infrastructure without customers changing
// anything. lancelot.watch was bought 2026-11-20; scripts/check-domain.mjs
// refuses to publish until this host actually serves Lancelot.
const DEFAULT_BASE_URL = "https://api.lancelot.watch";

/**
 * Implemented in index.ts. Declared here, next to the class, because the built
 * type file is one module: a `declare module "./client.ts"` in index.ts doesn't
 * reach it, and customers saw "Property 'wrapOpenAI' does not exist".
 */
export interface Lancelot {
  wrapOpenAI<T extends object>(client: T, options?: WrapOptions<Record<string, unknown>>): T;
  wrapAnthropic<T extends object>(client: T, options?: WrapOptions<Record<string, unknown>>): T;
  wrapGemini<T extends object>(client: T, options?: WrapOptions<Record<string, unknown>>): T;
  wrapModel<T extends object>(model: T, options?: WrapOptions<Record<string, unknown>>): T;
}

/**
 * Buffers usage events and ships them in batches. Fire-and-forget by design:
 * nothing in here ever throws into the host application, and an outage on
 * our side costs you at most some dropped events.
 */
export class Lancelot {
  private readonly apiKey: string | undefined;
  private readonly baseUrl: string;
  private readonly flushIntervalMs: number;
  private readonly maxBatchSize: number;
  private readonly maxQueueSize: number;
  private readonly disabled: boolean;
  private readonly fetchImpl: typeof fetch;
  private readonly onError: (e: Error) => void;

  private queue: WireEvent[] = [];
  private outcomes: WireOutcome[] = [];
  private timer: ReturnType<typeof setTimeout> | null = null;
  /** The send in progress; resolves to whether to keep sending (false: failed or told to wait). */
  private inflight: Promise<boolean> | null = null;
  /** Set when the server answers 429: hold sends until then, keeping the queue. */
  private backoffUntil = 0;
  private lastWarn = 0;

  private flags = new Map<string, CustomerFlags>();
  /** Per-customer token buckets for throttling. Per process, so approximate across instances. */
  private buckets = new Map<string, { tokens: number; at: number; cpm: number }>();
  private flagsTimer: ReturnType<typeof setInterval> | null = null;
  readonly flagsEnabled: boolean;
  /** Emergency stop and budgets, enforced locally (see guard.ts). */
  readonly guard: Guard;
  /** Phase 2A spending authorization (pilot): off, shadow or enforce. See authorize.ts. */
  readonly authorizationMode: AuthorizationMode;
  readonly authorizer: Authorizer;

  constructor(options: LancelotOptions = {}) {
    this.apiKey = options.apiKey ?? readEnv("LANCELOT_API_KEY");
    this.baseUrl = (options.baseUrl ?? readEnv("LANCELOT_BASE_URL") ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.flushIntervalMs = options.flushIntervalMs ?? 2000;
    this.maxBatchSize = Math.min(500, Math.max(1, options.maxBatchSize ?? 100));
    this.maxQueueSize = options.maxQueueSize ?? 10_000;
    this.disabled = options.disabled ?? false;
    this.fetchImpl = options.fetch ?? globalThis.fetch;
    this.onError =
      options.onError ??
      ((e) => {
        const now = Date.now();
        if (now - this.lastWarn > 60_000) {
          this.lastWarn = now;
          console.warn(`[lancelot] ${e.message}`);
        }
      });
    this.flagsEnabled = options.enableFlags ?? false;
    this.guard = new Guard(options.breaker, (s) => void this.sendSignal(s));
    this.authorizationMode = this.disabled || !this.apiKey ? "off" : (options.authorization ?? "off");
    this.authorizer = new Authorizer(
      (path, body, timeoutMs) =>
        this.fetchImpl(`${this.baseUrl}${path}`, {
          method: "POST",
          headers: { "content-type": "application/json", authorization: `Bearer ${this.apiKey}`, "user-agent": `lancelot-node/${SDK_VERSION}` },
          body: JSON.stringify(body),
          signal: AbortSignal.timeout(timeoutMs),
        }),
      options.authorizationTimeoutMs ?? 1_500,
      (e) => this.onError(e),
    );

    if (!this.apiKey && !this.disabled) {
      this.onError(new Error("no API key: set LANCELOT_API_KEY or pass apiKey. Events will be dropped."));
    }
    if (this.flagsEnabled && !this.disabled) {
      void this.refreshFlags();
      this.flagsTimer = setInterval(() => void this.refreshFlags(), options.flagsIntervalMs ?? 60_000);
      // Never keep a process alive just for us.
      if (typeof this.flagsTimer === "object" && "unref" in this.flagsTimer) this.flagsTimer.unref();
    }
  }

  /**
   * Record one model call. Returns immediately. Inside lc.run(), the run's
   * customer, workflow, agent, owner, run ID and attempt fill in whatever the
   * event leaves out.
   */
  track(event: UsageEvent): void {
    this.trackResolved(withRun(event));
  }

  /**
   * Record a cost that isn't a wrapped LLM call: voice minutes, characters,
   * images, video, search, a paid API. Pass costUsd when you know it;
   * otherwise Lancelot prices it with your workspace's rate for the unit.
   *
   *   lc.trackCost({ customerId: user.id, provider: "elevenlabs", model: "eleven_v3",
   *                  unit: "characters", quantity: 1840, costUsd: 0.0552 })
   */
  trackCost(event: CostEvent): void {
    const unit = String(event.unit ?? "").toLowerCase();
    if (!UNIT.test(unit) || unit === "tokens") {
      this.onError(new Error(`trackCost: unit "${event.unit}" is not valid (lowercase letters, digits, underscores; not "tokens")`));
      return;
    }
    this.trackResolved(
      withRun({ ...event, unit, inputTokens: 0, outputTokens: 0, quantity: Math.max(0, Number(event.quantity) || 0) }),
    );
  }

  /**
   * Run one unit of work, e.g. one invoice extracted or one ticket answered.
   * Every wrapped call and trackCost() inside it, across awaits, is tagged
   * with the run and its attempt. The outcome is recorded when it ends:
   * completed if your function returns (it ran; nobody has confirmed the
   * result yet), failure if it throws (the error is rethrown unchanged), or
   * whatever you set with run.outcome(). Confirm a result with
   * run.outcome("success", { confirmedBy: "code" }), or later with lc.outcome().
   *
   *   const result = await lc.run({ customerId: user.id, workflow: "invoice_extraction" }, async (run) => {
   *     const draft = await openai.chat.completions.create(...)
   *     if (!valid(draft)) run.retry()
   *     ...
   *   })
   */
  async run<T>(options: RunOptions, fn: (run: RunHandle) => T | Promise<T>): Promise<T> {
    const state = newRunState(options);
    const handle = handleFor(state);
    let result: T;
    try {
      result = await runWithin(state, () => fn(handle));
    } catch (e) {
      // A spending refusal is a policy decision, not a failed run: recorded apart, never in cost per success.
      const refusal = refusalIn(e);
      if (refusal?.reason.startsWith("authorization_") && !state.outcome) {
        this.recordOutcome(state, "abandoned", { label: refusal.reason === "authorization_held" ? "held" : `refused_${refusal.reason}` });
      } else {
        this.recordOutcome(state, state.outcome?.outcome ?? "failure", state.outcome?.details);
      }
      throw e;
    }
    this.recordOutcome(state, state.outcome?.outcome ?? "completed", state.outcome?.details);
    return result;
  }

  /**
   * Record or replace a run's outcome after it ended, e.g. confirm it once the
   * customer accepts the answer or the ticket closes without reopening:
   *
   *   lc.outcome(runId, "success", { confirmedBy: "customer" })
   *
   * The run keeps the customer, workflow and agent it was recorded with.
   */
  outcome(runId: string, outcome: Outcome, details?: OutcomeDetails): void {
    if (!runId) return;
    this.recordOutcome({ runId: String(runId).slice(0, 200) }, outcome, details);
  }

  private recordOutcome(
    state: Pick<RunState, "runId" | "customerId" | "workflow" | "agentId" | "owner">,
    outcome: Outcome,
    details: OutcomeDetails | undefined,
  ): void {
    if (this.disabled || !this.apiKey) return;
    const o: WireOutcome = { run_id: state.runId, outcome, completed_at: new Date().toISOString() };
    if (state.customerId) o.customer_id = String(state.customerId).slice(0, 200);
    if (state.workflow) o.workflow = String(state.workflow).slice(0, 100);
    if (state.agentId) o.agent_id = String(state.agentId).slice(0, 100);
    if (state.owner?.type && state.owner.id) o.owner = { type: state.owner.type, id: String(state.owner.id).slice(0, 200) };
    if (outcome !== "completed" && details?.confirmedBy && CONFIRMERS.has(details.confirmedBy)) o.confirmed_by = details.confirmedBy;
    if (details?.label) o.label = String(details.label).slice(0, 60);
    if (isNonNeg(details?.unitsDelivered)) o.units_delivered = details.unitsDelivered;
    if (isNonNeg(details?.humanReviewSeconds)) o.human_review_seconds = Math.round(details.humanReviewSeconds);
    if (isNonNeg(details?.humanReviewCostUsd)) o.human_review_cost_usd = details.humanReviewCostUsd;
    if (this.outcomes.length >= this.maxQueueSize) this.outcomes.shift();
    this.outcomes.push(o);
    this.schedule();
  }

  private schedule(): void {
    if (this.queue.length + this.outcomes.length >= this.maxBatchSize) {
      void this.flushQueue();
    } else if (!this.timer) {
      this.timer = setTimeout(() => void this.flushQueue(), this.flushIntervalMs);
      if (typeof this.timer === "object" && "unref" in this.timer) this.timer.unref();
    }
  }

  /** Record an event whose attribution is already settled (the wrappers capture it when the call starts). */
  trackResolved(event: UsageEvent): void {
    if (this.disabled || !this.apiKey) return;
    if (!event.model || !event.provider) return;
    const unit = event.unit ? String(event.unit).toLowerCase() : "tokens";
    const tokens = unit === "tokens";
    const input = tokens ? clampInt(event.inputTokens) : 0;
    const cached = Math.min(input, clampInt(event.cachedInputTokens ?? 0));
    const wire: WireEvent = {
      provider: String(event.provider).toLowerCase().slice(0, 50),
      model: String(event.model).slice(0, 200),
      input_tokens: input,
      output_tokens: tokens ? clampInt(event.outputTokens) : 0,
      cached_input_tokens: cached,
      occurred_at: (event.occurredAt ?? new Date()).toISOString(),
    };
    if (event.customerId) wire.customer_id = String(event.customerId).slice(0, 200);
    if (!tokens) {
      wire.unit = unit;
      wire.quantity = Math.min(1e12, Math.max(0, Number(event.quantity) || 0));
    }
    if (isNonNeg(event.costUsd)) wire.cost_usd = Math.min(100_000, event.costUsd);
    if (event.workflow) wire.workflow = String(event.workflow).slice(0, 100);
    if (event.runId) wire.run_id = String(event.runId).slice(0, 200);
    if (event.step) wire.step = String(event.step).slice(0, 100);
    if (Number.isInteger(event.attempt) && (event.attempt as number) >= 1) wire.attempt = Math.min(1000, event.attempt as number);
    if (event.agentId) wire.agent_id = String(event.agentId).slice(0, 100);
    if (event.owner?.type && event.owner.id) wire.owner = { type: event.owner.type, id: String(event.owner.id).slice(0, 200) };
    const tags = cleanTags(event.tags);
    if (tags) wire.tags = tags;
    // Cache writes are parts of the prompt too; sent only when there are some.
    const write5m = tokens ? Math.min(input - cached, clampInt(event.cacheWriteTokens ?? 0)) : 0;
    const write1h = tokens ? Math.min(input - cached - write5m, clampInt(event.cacheWrite1hTokens ?? 0)) : 0;
    if (write5m > 0) wire.cache_write_input_tokens = write5m;
    if (write1h > 0) wire.cache_write_1h_input_tokens = write1h;
    // An unknown name would have the server refuse the whole batch, so it's left out.
    if (event.billedBy && CLOUDS.has(event.billedBy)) wire.billed_by = event.billedBy;
    if (event.feature) wire.feature = String(event.feature).slice(0, 100);
    if (event.idempotencyKey) wire.idempotency_key = String(event.idempotencyKey).slice(0, 200);
    if (event.authorizationKey) wire.authorization_key = String(event.authorizationKey).slice(0, 200);
    if (isNonNeg(event.authorizationLatencyMs)) wire.authorization_latency_ms = Math.min(600_000, Math.round(event.authorizationLatencyMs));

    // Feed the local guard (only when enforcing; it needs the server's prices).
    // Only live calls count: a backfill or import of older usage is history,
    // and must not trip the emergency stop or use up today's budget.
    const live = !event.occurredAt || Date.now() - event.occurredAt.getTime() <= LIVE_WINDOW_MS;
    if (this.flagsEnabled && live && wire.customer_id) {
      // A cost you reported counts as is; voice, images and other units count only when you report their cost.
      const usd =
        wire.cost_usd !== undefined
          ? wire.cost_usd
          : tokens
            ? this.guard.costUsd(wire.provider, wire.model, {
                input: wire.input_tokens,
                output: wire.output_tokens,
                cached: wire.cached_input_tokens,
                cacheWrite: write5m,
                cacheWrite1h: write1h,
              })
            : null;
      if (usd !== null) this.guard.noteSpend(wire.customer_id, usd);
    }

    if (this.queue.length >= this.maxQueueSize) this.queue.shift();
    this.queue.push(wire);
    this.schedule();
  }

  /** Send everything buffered. Safe to call any time; resolves when the send finishes. */
  async flush(): Promise<void> {
    await this.flushQueue();
    // Spending checks, releases and settlements still on their way.
    await this.authorizer.drain();
  }

  private async flushQueue(): Promise<void> {
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    if (this.inflight) await this.inflight;
    if ((this.queue.length === 0 && this.outcomes.length === 0) || this.disabled || !this.apiKey) return;
    const wait = this.backoffUntil - Date.now();
    if (wait > 0) {
      // Rate limited: try again once the server's Retry-After has passed.
      this.timer = setTimeout(() => void this.flushQueue(), wait);
      if (typeof this.timer === "object" && "unref" in this.timer) this.timer.unref();
      return;
    }

    // Events first, so a run's calls land before its outcome.
    const sending =
      this.queue.length > 0
        ? this.send(this.queue.splice(0, this.maxBatchSize))
        : this.sendOutcomes(this.outcomes.splice(0, 500));
    this.inflight = sending.finally(() => {
      this.inflight = null;
    });
    const keepGoing = await this.inflight;
    const left = this.queue.length > 0 || this.outcomes.length > 0;
    // Keep draining only after a successful send. After a failure or a 429 the
    // batch is back in the queue: try again on the timer, never in a loop, so
    // flush() and shutdown() return during an outage.
    if (left && keepGoing && Date.now() >= this.backoffUntil) await this.flushQueue();
    else if (left) this.schedule();
  }

  /** Flush and stop timers. Call on process exit or at the end of a serverless invocation. */
  /**
   * Stop polling and deliver everything queued. If Lancelot asked the SDK to
   * slow down (429), wait as told, up to timeoutMs, so a script or function
   * that exits right after doesn't lose events. Anything still undelivered
   * then is reported through onError.
   */
  async shutdown(timeoutMs = 30_000): Promise<void> {
    if (this.flagsTimer) clearInterval(this.flagsTimer);
    this.flagsTimer = null;
    const deadline = Date.now() + timeoutMs;
    for (;;) {
      await this.flush();
      if ((this.queue.length === 0 && this.outcomes.length === 0) || this.disabled || !this.apiKey) return;
      const wait = Math.max(250, this.backoffUntil - Date.now());
      if (Date.now() + wait > deadline) break;
      await sleep(wait);
    }
    this.onError(
      new Error(`shutdown: ${this.queue.length} events and ${this.outcomes.length} outcomes could not be delivered in time and were dropped`),
    );
  }

  /** Current throttle/pause state for a customer. Unknown customers are allowed. */
  getFlags(customerId: string): CustomerFlags {
    return this.flags.get(customerId) ?? { throttled: false, paused: false };
  }

  /**
   * Throws LancelotBlockedError if the customer is paused, or is throttled and has used up
   * this minute's calls. Each allowed call under a throttle uses one call from the budget.
   */
  assertAllowed(customerId: string): void {
    const f = this.getFlags(customerId);
    if (f.paused) throw new LancelotBlockedError(customerId, "paused");
    const stop = this.guard.check(customerId);
    if (stop) throw new LancelotBlockedError(customerId, stop);
    const cpm = f.throttleCpm ?? (f.throttled ? DEFAULT_THROTTLE_CPM : null);
    if (cpm && !this.takeToken(customerId, cpm)) throw new LancelotBlockedError(customerId, "throttled");
    this.guard.noteCall(customerId);
    // The call that crosses the emergency limit is the first one refused, so
    // "80 a minute" lets exactly 80 through.
    const tripped = this.guard.check(customerId);
    if (tripped) throw new LancelotBlockedError(customerId, tripped);
  }

  /** The model to actually call for this customer: the cheaper one if Lancelot set a swap. */
  modelFor(customerId: string, requestedModel: string): string {
    const d = this.getFlags(customerId).downgrade;
    return d && d.fromModel === requestedModel ? d.toModel : requestedModel;
  }

  /** The answer-length cap for this customer in output tokens per call, or null. */
  outputCapFor(customerId: string): number | null {
    return this.getFlags(customerId).maxOutputTokens ?? null;
  }

  private takeToken(customerId: string, cpm: number): boolean {
    const now = Date.now();
    let b = this.buckets.get(customerId);
    if (!b || b.cpm !== cpm) {
      b = { tokens: cpm, at: now, cpm };
      this.buckets.set(customerId, b);
    }
    b.tokens = Math.min(cpm, b.tokens + ((now - b.at) / 60_000) * cpm);
    b.at = now;
    if (b.tokens < 1) return false;
    b.tokens -= 1;
    return true;
  }

  /**
   * Wait for a person to approve or deny a held call, then retry it yourself:
   *
   *   try { await openai.chat.completions.create(req) }
   *   catch (e) {
   *     if (!(e instanceof LancelotHeldError)) throw e
   *     if ((await lc.waitForApproval(e)) === "approved") await openai.chat.completions.create(req)
   *   }
   *
   * Checks every `intervalMs` (default 5 s) until `timeoutMs` (default 10
   * minutes, 0 to check once) and returns "pending" if no one has answered.
   * Network errors count as no answer yet.
   */
  async waitForApproval(
    approval: string | LancelotHeldError,
    options: { timeoutMs?: number; intervalMs?: number; signal?: AbortSignal } = {},
  ): Promise<ApprovalStatus> {
    const id = typeof approval === "string" ? approval : approval.approvalId;
    if (!/^[0-9a-f-]{36}$/i.test(id)) throw new Error("Lancelot: waitForApproval needs an approval id");
    if (this.disabled || !this.apiKey) return "pending";
    const deadline = Date.now() + Math.max(0, options.timeoutMs ?? 600_000);
    const interval = Math.max(1_000, options.intervalMs ?? 5_000);
    for (;;) {
      try {
        const res = await this.fetchImpl(`${this.baseUrl}/api/v1/approvals/${id}`, {
          headers: { authorization: `Bearer ${this.apiKey}`, "user-agent": `lancelot-node/${SDK_VERSION}` },
          signal: AbortSignal.timeout(5000),
        });
        if (res.status === 404) return "expired";
        if (res.ok) {
          const a = approvalInfo(((await res.json()) as { approval?: unknown }).approval);
          if (a && a.status !== "pending") return a.status as ApprovalStatus;
        }
      } catch (e) {
        this.onError(e instanceof Error ? e : new Error(String(e)));
      }
      const left = deadline - Date.now();
      if (left <= 0 || options.signal?.aborted) return "pending";
      await new Promise<void>((resolve) => {
        const t = setTimeout(resolve, Math.min(interval, left));
        options.signal?.addEventListener("abort", () => (clearTimeout(t), resolve()), { once: true });
      });
    }
  }

  /** Re-fetch flags now. Fails open: on any error the previous flags are kept. */
  async refreshFlags(): Promise<void> {
    if (this.disabled || !this.apiKey) return;
    try {
      const res = await this.fetchImpl(`${this.baseUrl}/api/v1/flags`, {
        // The version tells Lancelot which decisions this SDK can apply (the answer-length cap needs 0.4.0).
        headers: { authorization: `Bearer ${this.apiKey}`, "user-agent": `lancelot-node/${SDK_VERSION}` },
        signal: AbortSignal.timeout(5000),
      });
      if (!res.ok) throw new Error(`flags request failed: ${res.status}`);
      const body = (await res.json()) as { flags?: WireFlags[]; policy?: WirePolicy };
      this.guard.setPolicy(body.policy);
      this.guard.prune();
      const next = new Map<string, CustomerFlags>();
      for (const f of body.flags ?? []) {
        const cpm = typeof f.throttle_cpm === "number" && f.throttle_cpm > 0 ? f.throttle_cpm : null;
        next.set(f.customer_id, {
          throttled: !!f.throttled || cpm !== null,
          paused: !!f.paused,
          throttleCpm: cpm,
          downgrade:
            f.downgrade && typeof f.downgrade.from_model === "string" && typeof f.downgrade.to_model === "string"
              ? { fromModel: f.downgrade.from_model, toModel: f.downgrade.to_model }
              : null,
          maxOutputTokens:
            typeof f.max_output_tokens === "number" && Number.isInteger(f.max_output_tokens) && f.max_output_tokens >= 256
              ? f.max_output_tokens
              : null,
        });
      }
      this.flags = next;
    } catch (e) {
      this.onError(e instanceof Error ? e : new Error(String(e)));
    }
  }

  /**
   * Tell Lancelot right away that the emergency stop tripped or a budget was
   * hit, so the founder hears about it in minutes. Fire and forget.
   */
  private async sendSignal(signal: GuardSignal): Promise<void> {
    if (this.disabled || !this.apiKey) return;
    try {
      const res = await this.fetchImpl(`${this.baseUrl}/api/v1/signals`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${this.apiKey}`,
          "user-agent": `lancelot-node/${SDK_VERSION}`,
        },
        body: JSON.stringify({ signals: [signal] }),
        signal: AbortSignal.timeout(5000),
      });
      if (!res.ok) throw new Error(`signal request failed: ${res.status}`);
    } catch (e) {
      this.onError(e instanceof Error ? e : new Error(String(e)));
    }
  }

  private async sendOutcomes(batch: WireOutcome[], attempt = 0): Promise<boolean> {
    try {
      const res = await this.fetchImpl(`${this.baseUrl}/api/v1/outcomes`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${this.apiKey}`,
          "user-agent": `lancelot-node/${SDK_VERSION}`,
        },
        body: JSON.stringify({ outcomes: batch }),
        signal: AbortSignal.timeout(10_000),
      });
      if (res.status === 401 || res.status === 400) {
        const text = res.status === 400 ? await res.text().catch(() => "") : "";
        this.onError(new Error(`outcomes rejected (${res.status}) ${text.slice(0, 300)}`.trim()));
        return true; // dropped for good; the rest can still go
      }
      if (res.status === 429) {
        const after = Number(res.headers.get("retry-after"));
        const seconds = Number.isFinite(after) && after > 0 ? Math.min(60, after) : 5;
        this.backoffUntil = Date.now() + seconds * 1000;
        this.outcomes = [...batch, ...this.outcomes].slice(-this.maxQueueSize);
        return false;
      }
      if (!res.ok) throw new Error(`outcomes request failed: ${res.status}`);
      return true;
    } catch (e) {
      if (attempt < 2) {
        await sleep(250 * 2 ** attempt);
        return this.sendOutcomes(batch, attempt + 1);
      }
      this.outcomes = [...batch, ...this.outcomes].slice(-this.maxQueueSize);
      this.onError(e instanceof Error ? e : new Error(String(e)));
      return false;
    }
  }

  private async send(batch: WireEvent[], attempt = 0): Promise<boolean> {
    try {
      const res = await this.fetchImpl(`${this.baseUrl}/api/v1/events`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${this.apiKey}`,
          "user-agent": `lancelot-node/${SDK_VERSION}`,
        },
        body: JSON.stringify({ events: batch }),
        signal: AbortSignal.timeout(10_000),
      });
      if (res.status === 401) {
        this.onError(new Error("API key rejected (401). Events are being dropped."));
        return true;
      }
      if (res.status === 429) {
        // Over the workspace's rate limit. Keep the events and wait as told (1–60s).
        const after = Number(res.headers.get("retry-after"));
        const seconds = Number.isFinite(after) && after > 0 ? Math.min(60, after) : 5;
        this.backoffUntil = Date.now() + seconds * 1000;
        this.queue = [...batch, ...this.queue].slice(-this.maxQueueSize);
        this.onError(new Error(`rate limited (429); retrying in ${seconds}s`));
        return false;
      }
      if (res.status === 400) {
        const text = await res.text().catch(() => "");
        this.onError(new Error(`events rejected (400): ${text.slice(0, 300)}`));
        return true;
      }
      if (!res.ok) throw new Error(`events request failed: ${res.status}`);
      return true;
    } catch (e) {
      if (attempt < 2) {
        await sleep(250 * 2 ** attempt);
        return this.send(batch, attempt + 1);
      }
      // Put them back (bounded) so the next flush retries.
      this.queue = [...batch, ...this.queue].slice(-this.maxQueueSize);
      this.onError(e instanceof Error ? e : new Error(String(e)));
      return false;
    }
  }
}

/** Inside lc.run(), fill in what the event leaves out from the run. */
function withRun(event: UsageEvent): UsageEvent {
  const run = currentRun();
  if (!run) return event;
  return {
    ...event,
    customerId: event.customerId ?? run.customerId,
    workflow: event.workflow ?? run.workflow,
    agentId: event.agentId ?? run.agentId,
    owner: event.owner ?? run.owner,
    runId: event.runId ?? run.runId,
    attempt: event.attempt ?? (event.runId === undefined || event.runId === run.runId ? run.attempt : undefined),
    tags: event.tags ?? run.tags,
  };
}

function isNonNeg(n: unknown): n is number {
  return typeof n === "number" && Number.isFinite(n) && n >= 0;
}

/** At most 10 tags with lowercase keys and short string values; anything else is dropped. */
function cleanTags(tags: unknown): Record<string, string> | undefined {
  if (!tags || typeof tags !== "object") return undefined;
  const out: Record<string, string> = {};
  let n = 0;
  for (const [k, v] of Object.entries(tags as Record<string, unknown>)) {
    if (n >= 10) break;
    if (!TAG_KEY.test(k) || (typeof v !== "string" && typeof v !== "number" && typeof v !== "boolean")) continue;
    out[k] = String(v).slice(0, 100);
    n++;
  }
  return n > 0 ? out : undefined;
}

function clampInt(n: unknown): number {
  const v = typeof n === "number" ? n : Number(n);
  if (!Number.isFinite(v) || v < 0) return 0;
  return Math.min(100_000_000, Math.floor(v));
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

function readEnv(name: string): string | undefined {
  try {
    return (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env?.[name];
  } catch {
    return undefined;
  }
}
