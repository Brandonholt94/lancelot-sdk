/**
 * Runtime guard: stops runaway AI spend inside the founder's app, in seconds,
 * with no network call on the hot path.
 *
 * - Emergency stop ("runaway"): a customer making too many calls, or spending
 *   too fast, is paused for a cooldown and Lancelot is told at once.
 * - Budgets ("budget"): an hourly or daily dollar limit per customer.
 *
 * Counts are per process (each server instance keeps its own), so across many
 * instances a limit is approximate; Lancelot's server-side detectors catch the
 * rest. Memory is fixed per active customer: four sliding-window counters.
 */

/** Settings the server sends with the flags (all optional; older servers send none). */
export type WirePolicy = {
  version?: number;
  breaker?: {
    enabled?: boolean;
    max_calls_per_minute?: number;
    max_spend_usd_5m?: number;
    cooldown_seconds?: number;
  } | null;
  budgets?: { customer_id: string; usd_per_hour?: number | null; usd_per_day?: number | null }[];
  /**
   * USD per million tokens, keyed "provider/model":
   * [input, output, cache read, short cache write, long cache write,
   *  long-context threshold in prompt tokens, long input, long output].
   * Servers before 2026-11 send only the first three.
   */
  prices?: Record<string, WirePrice>;
  /** Same, matched by the longest prefix of "provider/model". */
  prefix_prices?: Record<string, WirePrice>;
  /** Keys of prefix_prices that match only the model or a dated snapshot of it. */
  snapshot_keys?: string[];
};

export type WirePrice = [number, number, number | null, ...(number | null)[]];

/** Token counts for one call. Cache reads and writes are parts of input. */
export type CallTokens = {
  input: number;
  output: number;
  cached?: number;
  cacheWrite?: number;
  cacheWrite1h?: number;
};

/** Same rule as the server (apps/web/src/lib/pricing.ts): a date, "-latest" or a 3-digit version. */
const SNAPSHOT_SUFFIX = /^(?:[-@](?:\d{4}-\d{2}-\d{2}|\d{8}|latest)|-\d{3})$/;

export type BreakerConfig = {
  enabled: boolean;
  maxCallsPerMinute: number;
  maxSpendUsd5m: number;
  cooldownSeconds: number;
};

/** Generous defaults: they catch loops and scripts, not busy customers. */
export const DEFAULT_BREAKER: BreakerConfig = {
  enabled: true,
  maxCallsPerMinute: 600,
  maxSpendUsd5m: 50,
  cooldownSeconds: 300,
};

export type GuardSignal = {
  kind: "runaway" | "budget";
  customer_id: string;
  at: string;
  /** What tripped it: calls or spend in the window, the limit, and how long the stop lasts. */
  detail: Record<string, number | string>;
};

export type BlockReason = "runaway" | "budget";

/**
 * Sliding window approximated with two fixed windows (the current one and the
 * previous one, weighted by overlap). O(1) memory, accurate enough for limits.
 */
export class SlidingCounter {
  private start = -1;
  private cur = 0;
  private prev = 0;
  constructor(readonly sizeMs: number) {}

  private roll(now: number): void {
    if (this.start < 0) {
      this.start = Math.floor(now / this.sizeMs) * this.sizeMs;
      return;
    }
    const steps = Math.floor((now - this.start) / this.sizeMs);
    if (steps <= 0) return;
    this.prev = steps === 1 ? this.cur : 0;
    this.cur = 0;
    this.start += steps * this.sizeMs;
  }

  add(v: number, now: number): void {
    this.roll(now);
    this.cur += v;
  }

  value(now: number): number {
    this.roll(now);
    const into = (now - this.start) / this.sizeMs;
    return this.prev * Math.max(0, 1 - into) + this.cur;
  }
}

type CustomerState = {
  calls1m: SlidingCounter;
  spend5m: SlidingCounter;
  spend1h: SlidingCounter;
  spend1d: SlidingCounter;
  stoppedUntil: number;
  lastSeen: number;
  lastSignal: Record<BlockReason, number>;
};

const HOUR = 3_600_000;
const DAY = 24 * HOUR;

export class Guard {
  private breaker: BreakerConfig;
  private readonly local: Partial<BreakerConfig> | false;
  private budgets = new Map<string, { hour: number | null; day: number | null }>();
  private prices = new Map<string, WirePrice>();
  private prefixPrices: [string, WirePrice, boolean][] = [];
  private state = new Map<string, CustomerState>();

  /**
   * @param local the developer's own override (`breaker` option): false turns
   * the emergency stop off; values win over the server's.
   * @param emit called once per stop or budget hit (deduplicated per window).
   */
  constructor(local: Partial<BreakerConfig> | false | undefined, private readonly emit: (s: GuardSignal) => void) {
    this.local = local ?? {};
    this.breaker = this.merge(undefined);
  }

  private merge(server: WirePolicy["breaker"] | undefined): BreakerConfig {
    const s = server ?? {};
    const pick = (v: unknown, d: number, min: number) => (typeof v === "number" && Number.isFinite(v) && v >= min ? v : d);
    const fromServer: BreakerConfig = {
      enabled: s.enabled !== false,
      maxCallsPerMinute: pick(s.max_calls_per_minute, DEFAULT_BREAKER.maxCallsPerMinute, 1),
      maxSpendUsd5m: pick(s.max_spend_usd_5m, DEFAULT_BREAKER.maxSpendUsd5m, 0.01),
      cooldownSeconds: pick(s.cooldown_seconds, DEFAULT_BREAKER.cooldownSeconds, 1),
    };
    if (this.local === false) return { ...fromServer, enabled: false };
    return { ...fromServer, ...this.local };
  }

  /** Apply the policy from the latest flags poll. Unknown or bad fields are ignored. */
  setPolicy(p: WirePolicy | undefined | null): void {
    if (!p || typeof p !== "object") return;
    this.breaker = this.merge(p.breaker);
    const budgets = new Map<string, { hour: number | null; day: number | null }>();
    for (const b of Array.isArray(p.budgets) ? p.budgets : []) {
      if (!b || typeof b.customer_id !== "string") continue;
      const hour = typeof b.usd_per_hour === "number" && b.usd_per_hour > 0 ? b.usd_per_hour : null;
      const day = typeof b.usd_per_day === "number" && b.usd_per_day > 0 ? b.usd_per_day : null;
      if (hour !== null || day !== null) budgets.set(b.customer_id, { hour, day });
    }
    this.budgets = budgets;
    const optNum = (x: unknown) => x === undefined || x === null || (typeof x === "number" && Number.isFinite(x));
    const valid = (v: unknown): v is WirePrice =>
      Array.isArray(v) && typeof v[0] === "number" && typeof v[1] === "number" && (v[2] === null || typeof v[2] === "number") && v.slice(3).every(optNum);
    if (p.prices && typeof p.prices === "object") {
      this.prices = new Map(Object.entries(p.prices).filter(([, v]) => valid(v)));
    }
    if (p.prefix_prices && typeof p.prefix_prices === "object") {
      const snapshot = new Set(Array.isArray(p.snapshot_keys) ? p.snapshot_keys : []);
      // Snapshot before plain prefix, then the longer key: the server's order.
      this.prefixPrices = Object.entries(p.prefix_prices)
        .filter(([, v]) => valid(v))
        .map(([k, v]): [string, WirePrice, boolean] => [k, v, snapshot.has(k)])
        .sort((a, b) => Number(b[2]) - Number(a[2]) || b[0].length - a[0].length);
    }
  }

  get config(): Readonly<BreakerConfig> {
    return this.breaker;
  }

  private customer(id: string, now: number): CustomerState {
    let s = this.state.get(id);
    if (!s) {
      s = {
        calls1m: new SlidingCounter(60_000),
        spend5m: new SlidingCounter(5 * 60_000),
        spend1h: new SlidingCounter(HOUR),
        spend1d: new SlidingCounter(DAY),
        stoppedUntil: 0,
        lastSeen: now,
        lastSignal: { runaway: 0, budget: 0 },
      };
      this.state.set(id, s);
    }
    s.lastSeen = now;
    return s;
  }

  /** Why this customer must not call the model right now, or null. Hot path: no I/O. */
  check(customerId: string, now = Date.now()): BlockReason | null {
    const s = this.state.get(customerId);
    if (s && s.stoppedUntil > now) return "runaway";
    const b = this.budgets.get(customerId);
    if (b && s) {
      if (b.hour !== null && s.spend1h.value(now) >= b.hour) return "budget";
      if (b.day !== null && s.spend1d.value(now) >= b.day) return "budget";
    }
    return null;
  }

  /** Count a call that is about to go out; may trip the emergency stop. */
  noteCall(customerId: string, now = Date.now()): void {
    if (!this.breaker.enabled) return;
    const s = this.customer(customerId, now);
    s.calls1m.add(1, now);
    const calls = s.calls1m.value(now);
    if (calls > this.breaker.maxCallsPerMinute) {
      this.trip(customerId, s, now, { trigger: "calls", calls: Math.round(calls), limit: this.breaker.maxCallsPerMinute, window_seconds: 60 });
    }
  }

  /** Estimated cost in USD of one call, or null when the model has no price. Mirrors the server's pricing. */
  costUsd(provider: string, model: string, t: CallTokens): number | null {
    const key = `${provider}/${model}`.toLowerCase(); // prices are keyed in lower case, like the server matches
    const p =
      this.prices.get(key) ??
      this.prefixPrices.find(([k, , snap]) => key.startsWith(k) && (!snap || key.length === k.length || SNAPSHOT_SUFFIX.test(key.slice(k.length))))?.[1];
    if (!p) return null;
    const [inPerM, outPerM, cachedPerM, write5mPerM, write1hPerM, longAbove, longIn, longOut] = p;
    const input = Math.max(0, t.input);
    let left = input;
    const take = (n: number | undefined) => {
      const v = Math.min(Math.max(0, n ?? 0), left);
      left -= v;
      return v;
    };
    const cached = take(t.cached);
    const w5 = take(t.cacheWrite);
    const w1 = take(t.cacheWrite1h);
    const w5Rate = write5mPerM ?? inPerM;
    let inputSide = left * inPerM + cached * (cachedPerM ?? inPerM) + w5 * w5Rate + w1 * (write1hPerM ?? w5Rate);
    let outRate = outPerM;
    if (typeof longAbove === "number" && typeof longIn === "number" && typeof longOut === "number" && input > longAbove) {
      inputSide = inPerM > 0 ? (inputSide * longIn) / inPerM : left * longIn;
      outRate = longOut;
    }
    return (inputSide + Math.max(0, t.output) * outRate) / 1_000_000;
  }

  /** Add a finished call's cost; may trip the stop or hit a budget. */
  noteSpend(customerId: string, usd: number, now = Date.now()): void {
    if (!(usd > 0)) return;
    const s = this.customer(customerId, now);
    s.spend5m.add(usd, now);
    s.spend1h.add(usd, now);
    s.spend1d.add(usd, now);
    const recent = s.spend5m.value(now);
    if (this.breaker.enabled && recent > this.breaker.maxSpendUsd5m) {
      this.trip(customerId, s, now, {
        trigger: "spend",
        spend_usd: round2(recent),
        limit_usd: this.breaker.maxSpendUsd5m,
        window_seconds: 300,
      });
    }
    const b = this.budgets.get(customerId);
    if (!b) return;
    const hour = s.spend1h.value(now);
    const day = s.spend1d.value(now);
    const over =
      b.hour !== null && hour >= b.hour
        ? { period: "hour", spend_usd: round2(hour), budget_usd: b.hour }
        : b.day !== null && day >= b.day
          ? { period: "day", spend_usd: round2(day), budget_usd: b.day }
          : null;
    if (over && now - s.lastSignal.budget > (over.period === "hour" ? HOUR : DAY)) {
      s.lastSignal.budget = now;
      this.emit({ kind: "budget", customer_id: customerId, at: new Date(now).toISOString(), detail: over });
    }
  }

  private trip(customerId: string, s: CustomerState, now: number, detail: Record<string, number | string>): void {
    const cooldownMs = this.breaker.cooldownSeconds * 1000;
    const wasStopped = s.stoppedUntil > now;
    s.stoppedUntil = now + cooldownMs;
    if (wasStopped || now - s.lastSignal.runaway < cooldownMs) return;
    s.lastSignal.runaway = now;
    this.emit({
      kind: "runaway",
      customer_id: customerId,
      at: new Date(now).toISOString(),
      detail: { ...detail, cooldown_seconds: this.breaker.cooldownSeconds },
    });
  }

  /** Forget customers idle for over a day, so memory follows active customers only. */
  prune(now = Date.now()): void {
    for (const [id, s] of this.state) if (now - s.lastSeen > DAY + HOUR && s.stoppedUntil < now) this.state.delete(id);
  }

  get trackedCustomers(): number {
    return this.state.size;
  }
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}
