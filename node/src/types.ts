export type Provider = "openai" | "anthropic" | "google" | (string & {});

/** A cloud that sells other companies' models on its own bill: Amazon Bedrock, Azure (Foundry), Google Cloud (Vertex AI, Gemini API). */
export type Cloud = "aws" | "azure" | "gcp";

/** Who carries a cost when it isn't (only) a customer. */
export type OwnerType = "employee" | "team" | "department" | "project" | "cost_center" | "application" | "organization";
export interface Owner {
  type: OwnerType;
  /** Your own ID for them. For employees use an internal ID, not an email. */
  id: string;
}

/**
 * The result of a workflow run. `completed`: it ran, but nobody confirmed the
 * result (the default when your function returns). `success`: the result was
 * confirmed. `corrected`: confirmed after a person fixed it. `failure`,
 * `abandoned`: no usable result. Only confirmed results count as delivered.
 */
export type Outcome = "completed" | "success" | "failure" | "corrected" | "abandoned";

/** Who confirmed a result: your own check, a person, a customer signal (ticket closed), or an automated grader. */
export type ConfirmedBy = "code" | "human" | "customer" | "evaluator";

/** Attribution any event can carry, on top of (or instead of) a customer. */
export interface Attribution {
  /** A type of work, e.g. "invoice_extraction". Groups runs and costs. */
  workflow?: string;
  /** One run of a workflow. Set for you inside lc.run(). */
  runId?: string;
  /** A step inside a run, e.g. "extract_line_items". */
  step?: string;
  /** Which try this call is (1 = first). Set for you inside lc.run(). */
  attempt?: number;
  /** The AI agent making the call. */
  agentId?: string;
  /** Who carries the cost internally (a department, team, project, ...). */
  owner?: Owner;
  /** Up to 10 short labels, e.g. { env: "prod" }. Never put personal data or content here. */
  tags?: Record<string, string>;
}

/** One model call, attributed to one of your customers, an agent or an internal owner. */
export interface UsageEvent extends Attribution {
  /**
   * Your ID for the customer. Must match Stripe customer metadata.customer_id or their email.
   * Optional since 0.5.0: internal tools and agents can attribute to an owner or agent instead.
   */
  customerId?: string;
  provider: Provider;
  model: string;
  inputTokens: number;
  outputTokens: number;
  /** Prompt tokens served from the provider's cache (billed cheaper). Subset of inputTokens. */
  cachedInputTokens?: number;
  /** Prompt tokens written to a short cache, billed at a premium: Anthropic's 5-minute or OpenAI's 30-minute. Subset of inputTokens. */
  cacheWriteTokens?: number;
  /** Prompt tokens written to a long cache: Anthropic's 1-hour or OpenAI's 12-hour. Subset of inputTokens. */
  cacheWrite1hTokens?: number;
  /** Optional feature tag, e.g. "summarize" or "chat". Shows up as cost-per-feature. */
  feature?: string;
  /** Defaults to now. */
  occurredAt?: Date;
  /** Set by the SDK in spending-authorization mode: the authorization this call spent. */
  authorizationKey?: string;
  /** How long the SDK waited for that authorization, in milliseconds. */
  authorizationLatencyMs?: number;
  /** Set this to dedupe retries. Provider response IDs are a good choice. */
  idempotencyKey?: string;
  /** What was consumed. Default "tokens". Anything else (seconds, minutes, characters, images, requests, ...) needs quantity. */
  unit?: string;
  quantity?: number;
  /** The cost you know, in US dollars. Wins over any price Lancelot has. */
  costUsd?: number;
  /** The cloud whose bill has this call. Leave out when the model's maker bills you directly. */
  billedBy?: Cloud;
}

/** A cost that isn't a wrapped LLM call: voice minutes, images, video, search, a paid API. */
export interface CostEvent extends Attribution {
  customerId?: string;
  /** The vendor, e.g. "elevenlabs", "replicate", "vapi". */
  provider: string;
  /** The vendor's product or model, e.g. "eleven_v3". */
  model: string;
  /** What was consumed, e.g. "characters", "minutes", "images", "requests". */
  unit: string;
  quantity: number;
  /** The cost in US dollars, if you know it. Without it, Lancelot uses your workspace's price for the unit. */
  costUsd?: number;
  feature?: string;
  occurredAt?: Date;
  idempotencyKey?: string;
  /** The cloud whose bill has this cost, if one does. */
  billedBy?: Cloud;
}

/** Who a run is for, and what it is. */
export interface RunOptions {
  customerId?: string;
  workflow?: string;
  agentId?: string;
  owner?: Owner;
  /** Your own ID for the run. Default: a random one. */
  runId?: string;
  tags?: Record<string, string>;
  /**
   * Why this run needs to spend, in a sentence (up to 500 characters). Sent with each spending check
   * and shown to the person asked to approve a call over the agent's approval threshold. Under
   * "enforce" such a call is refused without one. Change it as the run goes with run.reason().
   */
  reason?: string;
  /** The step of the work the spend is for (up to 120 characters), shown with the reason. */
  step?: string;
}

/** Details recorded with a run's outcome. */
export interface OutcomeDetails {
  /** Who confirmed the result (with success, corrected or failure). */
  confirmedBy?: ConfirmedBy;
  /** A short label of your own, e.g. "fixed totals". */
  label?: string;
  /** How many results the run produced (default 1 when confirmed as success or corrected). */
  unitsDelivered?: number;
  /** Time a person spent reviewing or correcting the result. */
  humanReviewSeconds?: number;
  /** That review's cost in US dollars, if you know it (otherwise your workspace's hourly rate is used). */
  humanReviewCostUsd?: number;
}

/** Handed to your function inside lc.run(). */
export interface RunHandle {
  readonly runId: string;
  /** The current try, starting at 1. */
  readonly attempt: number;
  /** Start the next try: later calls count as attempt 2, 3, ... */
  retry(): void;
  /** Record the outcome yourself. Without this, a run that returns counts as success and one that throws as failure. */
  outcome(outcome: Outcome, details?: OutcomeDetails): void;
  /**
   * Say why the run's next calls need to spend, and at which step. Sent with each spending check
   * from here on; the person asked to approve a held call sees the first reason given for it.
   */
  reason(reason: string, step?: string): void;
}

export interface LancelotOptions {
  /** lc_live_… or lc_test_… from your Lancelot dashboard. Defaults to process.env.LANCELOT_API_KEY. */
  apiKey?: string;
  /** Defaults to https://api.lancelot.watch. Override for self-hosting or testing. */
  baseUrl?: string;
  /** How long to buffer events before sending. Default 2000ms. */
  flushIntervalMs?: number;
  /** Max events per request. Default 100, hard max 500. */
  maxBatchSize?: number;
  /** Max events held in memory while the API is unreachable. Oldest are dropped. Default 10,000. */
  maxQueueSize?: number;
  /** Poll /flags for throttle and pause decisions. Default false. */
  enableFlags?: boolean;
  /**
   * Spending authorization (pilot). "shadow" checks every Anthropic Messages
   * call against your budgets in the background and blocks nothing; "enforce"
   * asks first and runs a call only when every budget has room. Default "off".
   */
  authorization?: "off" | "shadow" | "enforce";
  /** How long an enforced call waits for Lancelot's answer. Default 1,500ms. */
  authorizationTimeoutMs?: number;
  /** Flag poll interval. Default 60,000ms. */
  flagsIntervalMs?: number;
  /** Called on delivery problems. Default: console.warn once per minute. Never throws into your code. */
  onError?: (error: Error) => void;
  /** Disable all network activity (e.g. in tests). Events are dropped. */
  disabled?: boolean;
  /** Custom fetch, for environments without a global one. */
  fetch?: typeof fetch;
  /**
   * Emergency stop for runaway usage, applied when flags are enforced. Lancelot
   * sends the limits you set in the dashboard; values here override them for
   * this process, and false turns the stop off. Defaults: 600 calls a minute or
   * $50 in 5 minutes per customer, then a 5-minute stop.
   */
  breaker?:
    | false
    | {
        enabled?: boolean;
        maxCallsPerMinute?: number;
        maxSpendUsd5m?: number;
        cooldownSeconds?: number;
      };
}

export interface CustomerFlags {
  /** True when a calls-per-minute limit is set. */
  throttled: boolean;
  paused: boolean;
  /** Calls per minute allowed for this customer, or null for no limit. */
  throttleCpm?: number | null;
  /** Cheaper model to use instead of fromModel for this customer. */
  downgrade?: { fromModel: string; toModel: string } | null;
  /** Most output tokens a call may ask for, for this customer. Lancelot only lowers max_tokens, never raises it. */
  maxOutputTokens?: number | null;
}

/** Attribution for a wrapped client. */
export interface WrapOptions<TParams = unknown> {
  /** Fixed customer ID, or a function that derives one from the call's params. */
  customerId?: string | ((params: TParams) => string | undefined);
  /** Fixed feature tag, or a function that derives one from the call's params. */
  feature?: string | ((params: TParams) => string | undefined);
  /** Fixed workflow, or a function of the call's params. Inside lc.run() the run's workflow is used. */
  workflow?: string | ((params: TParams) => string | undefined);
  /** The agent making these calls. */
  agentId?: string | ((params: TParams) => string | undefined);
  /** Who carries the cost internally. */
  owner?: Owner | ((params: TParams) => Owner | undefined);
  /**
   * Apply Lancelot's decisions before each model call: throw LancelotBlockedError when the
   * customer is paused or over their calls-per-minute limit, and swap in a cheaper model when
   * one is set for them. Default: true when flags are enabled.
   */
  enforceFlags?: boolean;
  /**
   * Who bills these calls, for a host Lancelot doesn't recognize from the client's base URL
   * (a self-hosted model, a new provider): "vllm", "together". Calls are priced as this provider.
   */
  provider?: string;
  /**
   * The cloud whose bill has these calls: "aws", "azure" or "gcp". Read from the client's base URL;
   * set it when calls go through a proxy or gateway on the way to Bedrock, Azure or Vertex AI.
   */
  billedBy?: Cloud;
  /**
   * Why these calls need to spend, fixed or from the call's params (up to 500 characters). Sent with each
   * spending check and shown to the person asked to approve a call over the agent's approval threshold.
   * Under "enforce" such a call is refused without one. Inside lc.run() the run's reason is the default.
   */
  reason?: string | ((params: TParams) => string | undefined);
  /** The step of the work the spend is for (up to 120 characters), shown with the reason. */
  step?: string | ((params: TParams) => string | undefined);
}
