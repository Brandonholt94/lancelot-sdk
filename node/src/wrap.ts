import { type AttemptDescription, type AuthorizationContext, newAttemptId, rejectedBeforeWork } from "./authorize.ts";
import type { OpenAIRoute } from "./hosts.ts";
import { type Lancelot, LancelotBlockedError, LancelotHeldError } from "./client.ts";
import { currentRun } from "./run.ts";
import type { Cloud, Owner, WrapOptions } from "./types.ts";
import { mergeUsage, type NormalisedUsage } from "./usage.ts";

type AnyFn = (...args: unknown[]) => unknown;
type AnyRecord = Record<string, unknown>;

/** What a resource proxy stands in for. */
const LC_TARGET = Symbol("lancelot.target");

export interface ProviderAdapter {
  provider: string;
  /** Method paths to intercept, e.g. ["chat","completions","create"]. */
  methods: string[][];
  /**
   * Provider helpers that send their own requests (parse, tool runners). They run
   * against the wrapped client, so each request inside is intercepted on its own:
   * a tool loop records every call, and an answer that fails its schema is still recorded.
   */
  helpers?: string[][];
  /** Billable method paths that spending authorization can't cover: refused under "enforce". */
  unauthorizable?: string[][];
  /** Method paths spending authorization checks. A stream() among them can't wait for an answer: refused under "enforce". */
  authorizes?: string[][];
  /** Who bills a call through this client, when that depends on its host. `thisArg` is the provider resource the call goes to. */
  route?(thisArg: object): OpenAIRoute;
  /** The cloud whose bill has this client's calls, if one does. */
  billedBy?(thisArg: object): Cloud | undefined;
  /** What the server needs to price one attempt's ceiling. `thisArg` is the provider resource the call goes to. */
  describe?(path: string[], params: AnyRecord, thisArg: object): AttemptDescription;
  /** Mutate params before the call (e.g. request usage in streams). */
  prepareParams?(path: string[], params: AnyRecord): AnyRecord;
  /** Usage from a complete (non-stream) response. */
  usageFromResponse(path: string[], response: unknown): NormalisedUsage | null;
  /** Usage from one stream chunk/event. */
  usageFromChunk(path: string[], chunk: unknown): NormalisedUsage | null;
  /** Whether this chunk carries the call's final usage. A stream stopped before it has only partial usage. */
  isFinalUsage?(chunk: unknown): boolean;
  /** Resolved model name from a response or chunk, if present. */
  modelFrom(value: unknown): string | undefined;
  /** Fallback customer ID from params (OpenAI's `user` field). */
  customerFromParams?(params: AnyRecord): string | undefined;
  /** Idempotency key from a response, if present. */
  idFrom(value: unknown): string | undefined;
  /** The model name as priced, from the one a request names (Google's "models/..." paths). */
  normalizeModel?(model: string): string;
  /**
   * A stand-in for the provider resource at `path`, for an SDK whose public
   * methods send several requests each: built from the provider's own classes,
   * with the per-request methods going through `s.intercept`. Its subtree is
   * then not matched against `methods` (each request is already seen), only
   * against the paths refused under "enforce". undefined: proxy as usual.
   */
  substitute?(path: string[], target: object, s: Substitution): object | undefined;
  /** What a call says about itself in its params. It wins over the wrapper's options and the run. */
  attributionFromParams?(params: AnyRecord): CallAttribution;
  /** The model a call goes to, for an SDK that names it on the resource instead of in the params. */
  modelOf?(thisArg: object): string;
  /** That resource for another model (Lancelot's model swap). undefined: it can't be swapped, so it isn't. */
  withModel?(thisArg: object, model: string): object | undefined;
  /** Lower the request's output limit to `cap`, for params capOutput() doesn't know. */
  capOutput?(params: AnyRecord, cap: number, thisArg: object): AnyRecord;
  /** That resource, able to send one request only: a permission covers one. undefined: use it as is. */
  singleRequest?(thisArg: object): object | undefined;
  /** A response that carries its stream in a field: the same response, with the stream read through `watch`. undefined: not one. */
  watchResponse?(response: AnyRecord, params: AnyRecord, watch: StreamWatch): unknown;
}

export interface CallAttribution {
  customerId?: string;
  feature?: string;
  workflow?: string;
  agentId?: string;
}

/** Follows one stream to its end, then reports it once. */
export interface StreamWatch {
  chunk(value: unknown): void;
  /** The stream ended, broke off or was stopped. Safe to call twice. */
  finish(): void;
}

export interface Substitution {
  /** Send one provider request through Lancelot, as the method at `path`. */
  intercept(path: string[], thisArg: object, fn: AnyFn, args: unknown[]): unknown;
  /** The wrapped client. */
  root(): object;
}

/** Everything a call is attributed to, settled when the call starts (a stream may finish much later). */
interface CallContext {
  /** Who billed the call: the adapter's provider, the client's host, or the wrapper's `provider` option. */
  provider: string;
  /** Use the cost the host reported in its response. */
  reportsCost: boolean;
  /** The cloud whose bill has the call: the wrapper's `billedBy` option, or the client's host. */
  billedBy?: Cloud;
  customerId?: string;
  feature?: string;
  requestedModel: string;
  workflow?: string;
  agentId?: string;
  owner?: Owner;
  runId?: string;
  attempt?: number;
  tags?: Record<string, string>;
  /** Why the call needs to spend and at which step: sent with its spending check only. */
  reason?: string;
  step?: string;
  /** Spending authorization this call spent (shadow or enforce), and how long the check took. */
  authz?: { key: string; latencyMs?: number; unbounded?: boolean };
  /** The params as the app passed them. */
  params: AnyRecord;
}

/**
 * Wraps a provider client in a Proxy. The client is untouched; the proxy only
 * intercepts the listed method paths and forwards everything else as-is.
 */
export function wrapClient<T extends object>(
  lc: Lancelot,
  client: T,
  adapter: ProviderAdapter,
  options: WrapOptions<AnyRecord>,
): T {
  const enforce = options.enforceFlags ?? lc.flagsEnabled;
  const s: Substitution = {
    intercept: (path, thisArg, fn, args) => intercept(lc, adapter, options, enforce, path, thisArg, fn, args),
    root: () => root,
  };
  const subs = new WeakMap<object, object>();
  const root: object = proxyPath(client, [], lc, adapter, options, enforce, () => root, { s, subs }, false);
  return root as T;
}

/** One wrapped client's stand-ins (adapter.substitute), each built once, so a resource keeps its identity. */
interface Substitutes {
  s: Substitution;
  subs: WeakMap<object, object>;
}

function substituteFor(adapter: ProviderAdapter, path: string[], value: object, st: Substitutes): object | undefined {
  if (!adapter.substitute) return undefined;
  if (st.subs.has(value)) return st.subs.get(value);
  let sub: object | undefined;
  try {
    sub = adapter.substitute(path, value, st.s);
  } catch {
    sub = undefined; // an SDK shaped differently: its public methods are observed instead
  }
  if (sub) st.subs.set(value, sub);
  return sub;
}

function proxyPath(
  target: object,
  path: string[],
  lc: Lancelot,
  adapter: ProviderAdapter,
  options: WrapOptions<AnyRecord>,
  enforce: boolean,
  root: () => object,
  st: Substitutes,
  substituted: boolean,
): object {
  const helpers = adapter.helpers ?? [];
  const guarded = lc.authorizationMode === "enforce" ? (adapter.unauthorizable ?? []) : [];
  const proxies = new Map<string, object>();
  return new Proxy(target, {
    get(obj, prop, receiver) {
      if (prop === LC_TARGET) return obj;
      const value = Reflect.get(obj, prop); // getters run on the real object: they may read its private fields
      if (typeof prop !== "string") return value;
      const nextPath = [...path, prop];

      if (typeof value === "function") {
        if (guarded.some((m) => samePath(m, nextPath))) {
          return () => {
            throw new LancelotBlockedError("", "authorization_unsupported", { detail: nextPath.join(".") });
          };
        }
        // A copy of the client stays wrapped: its calls would go unrecorded, and past any budget.
        if (path.length === 0 && prop === "withOptions") {
          return (...args: unknown[]) => wrapClient(lc, (value as AnyFn).apply(obj, args) as object, adapter, options);
        }
        if (helpers.some((m) => samePath(m, nextPath))) {
          const enforced = lc.authorizationMode === "enforce" && !!adapter.describe;
          return (...args: unknown[]) => (value as AnyFn).apply(helperThis(receiver as object, root(), enforced ? nextPath : null), args);
        }
        const matched = !substituted && adapter.methods.some((m) => samePath(m, nextPath));
        if (!matched) return value.bind(obj);
        return (...args: unknown[]) => intercept(lc, adapter, options, enforce, nextPath, obj, value as AnyFn, args);
      }

      if (value && typeof value === "object") {
        const sub = substituted ? undefined : substituteFor(adapter, nextPath, value, st);
        if (sub || [adapter.methods, helpers, guarded].some((m) => isPrefixOfAny(nextPath, m))) {
          // The same proxy each time: code that compares resources, or holds one, sees one object.
          const seen = proxies.get(prop);
          if (seen && Reflect.get(seen, LC_TARGET) === (sub ?? value)) return seen;
          const p = proxyPath(sub ?? value, nextPath, lc, adapter, options, enforce, root, st, substituted || !!sub);
          proxies.set(prop, p);
          return p;
        }
      }
      return value;
    },
  });
}

/**
 * `this` for a provider helper: its resource and client are the wrapped ones, so
 * the requests it sends are seen. With `enforced` (the helper's path), a helper
 * that posts directly instead of through create() is refused: it would skip the check.
 */
function helperThis(resource: object, client: object, enforced: string[] | null): object {
  const seen = !enforced
    ? client
    : new Proxy(client, {
        get(obj, prop) {
          if (prop === "post" || prop === "request") throw new LancelotBlockedError("", "authorization_unsupported", { detail: enforced.join(".") });
          return Reflect.get(obj, prop, obj);
        },
      });
  return new Proxy(resource, {
    get: (obj, prop) => (prop === "_client" ? seen : Reflect.get(obj, prop, obj)),
  });
}

/**
 * Observe a provider call's result without changing its type. The provider
 * SDKs return a promise with extras (withResponse(), asResponse()) that a plain
 * .then() would drop, breaking code that uses them; _thenUnwrap keeps them.
 */
function observeResult(
  result: PromiseLike<unknown>,
  observeValue: (value: unknown) => unknown,
  onError?: (e: unknown) => void,
): PromiseLike<unknown> {
  const p = result as unknown as Partial<ApiPromise>;
  if (typeof p._thenUnwrap === "function") {
    // Not asResponse(): calling it turns off the provider's own retry of a dropped response.
    if (onError) void p.responsePromise?.then(undefined, onError);
    return p._thenUnwrap((value) => observeValue(value)) as unknown as PromiseLike<unknown>;
  }
  return result.then(observeValue, (e: unknown) => {
    onError?.(e);
    throw e;
  });
}

interface ApiPromise {
  responsePromise: Promise<unknown>;
  _thenUnwrap(transform: (value: unknown) => unknown): unknown;
  asResponse(): Promise<unknown>;
  withResponse(): Promise<unknown>;
}

export function intercept(
  lc: Lancelot,
  adapter: ProviderAdapter,
  options: WrapOptions<AnyRecord>,
  enforce: boolean,
  path: string[],
  thisArg: object,
  fn: AnyFn,
  args: unknown[],
): unknown {
  const params = (args[0] && typeof args[0] === "object" ? { ...(args[0] as AnyRecord) } : {}) as AnyRecord;

  const run = currentRun();
  const own = adapter.attributionFromParams?.(params);
  const customerId =
    own?.customerId ?? resolve(options.customerId, params) ?? run?.customerId ?? adapter.customerFromParams?.(params) ?? undefined;
  const feature = own?.feature ?? resolve(options.feature, params);

  if (customerId && enforce) lc.assertAllowed(customerId);

  let prepared = adapter.prepareParams ? adapter.prepareParams(path, params) : params;
  // Lancelot's model swap: only ever from the founder-approved model to its cheaper pair.
  const asked = adapter.modelOf ? adapter.modelOf(thisArg) : prepared.model;
  if (customerId && enforce && typeof asked === "string") {
    const model = lc.modelFor(customerId, asked);
    if (model !== asked) {
      if (adapter.withModel) thisArg = adapter.withModel(thisArg, model) ?? thisArg;
      else prepared = { ...prepared, model };
    }
  }
  // Lancelot's answer-length cap: only ever lowers the limit the request asks for.
  if (customerId && enforce) {
    const cap = lc.outputCapFor(customerId);
    if (cap) prepared = adapter.capOutput ? adapter.capOutput(prepared, cap, thisArg) : capOutput(adapter.provider, path, prepared, cap);
  }
  if (args.length > 0 && args[0] && typeof args[0] === "object") args[0] = prepared;

  // Every call is reported. One with no customer, agent or owner counts as the
  // organization's own spend, so the total matches the bill.
  const route = options.provider ? { provider: options.provider.toLowerCase(), reportsCost: false } : (adapter.route?.(thisArg) ?? null);
  const model = adapter.modelOf ? adapter.modelOf(thisArg) : String(prepared.model ?? "");
  const ctx: CallContext = {
    provider: route?.provider ?? adapter.provider,
    reportsCost: route?.reportsCost ?? false,
    billedBy: options.billedBy ?? adapter.billedBy?.(thisArg),
    customerId,
    feature,
    requestedModel: adapter.normalizeModel ? adapter.normalizeModel(model) : model,
    workflow: own?.workflow ?? resolve(options.workflow, params) ?? run?.workflow,
    agentId: own?.agentId ?? resolve(options.agentId, params) ?? run?.agentId,
    owner: resolve(options.owner, params) ?? run?.owner,
    runId: run?.runId,
    attempt: run?.attempt,
    tags: run?.tags,
    reason: resolve(options.reason, params) ?? run?.reason,
    step: resolve(options.step, params) ?? run?.step,
    params,
  };

  if (lc.authorizationMode !== "off" && adapter.describe && adapter.authorizes?.some((m) => samePath(m, path))) {
    const authorized = authorizeCall(lc, adapter, path, ctx, prepared, thisArg, fn, args, (value) => observe(lc, adapter, path, ctx, value));
    if (authorized !== NOT_AUTHORIZED) return authorized;
  }

  const result = fn.apply(thisArg, args);

  if (isPromiseLike(result)) {
    const { authz } = ctx;
    return observeResult(
      result,
      (value) => observe(lc, adapter, path, ctx, value),
      // Shadow: a request the provider rejected cost nothing, so it doesn't sit unresolved.
      authz && ((e) => void (rejectedBeforeWork(e) && lc.authorizer.settle(authz.key, 0, authz.latencyMs))),
    );
  }
  return observe(lc, adapter, path, ctx, result);
}

function observe(lc: Lancelot, adapter: ProviderAdapter, path: string[], ctx: CallContext, value: unknown): unknown {
  if (!value || typeof value !== "object") return value;

  const watched = adapter.watchResponse?.(value as AnyRecord, ctx.params, watchStream(lc, adapter, path, ctx));
  if (watched !== undefined) return watched;

  // Anthropic's MessageStream has finalMessage(). OpenAI's ChatCompletionStream has one too, but only
  // its finalChatCompletion() carries usage, so that one is looked for first.
  const v = value as AnyRecord;
  const finalizer =
    typeof v.finalChatCompletion === "function"
      ? (v.finalChatCompletion as () => Promise<unknown>)
      : typeof v.finalMessage === "function"
        ? (v.finalMessage as () => Promise<unknown>)
        : typeof v.finalResponse === "function"
          ? (v.finalResponse as () => Promise<unknown>)
          : null;
  if (finalizer) {
    void Promise.resolve()
      .then(() => finalizer.call(value))
      .then((final) => report(lc, adapter, path, ctx, adapter.usageFromResponse(path, final), final))
      .catch((e: unknown) => {
        if (rejectedBeforeWork(e)) {
          if (ctx.authz) lc.authorizer.settle(ctx.authz.key, 0, ctx.authz.latencyMs);
          return;
        }
        // Stopped part way: report what had arrived. It is less than what is
        // billed, so a permission settles at its maximum (see wrapStream).
        const partial = v.currentMessage ?? v.currentChatCompletionSnapshot;
        const usage = partial ? adapter.usageFromResponse(path, partial) : null;
        if (ctx.authz && (v.aborted === true || usage)) lc.authorizer.settle(ctx.authz.key, undefined, ctx.authz.latencyMs);
        if (usage) report(lc, adapter, path, { ...ctx, authz: undefined }, usage, partial);
      })
      .catch(() => {});
    return value;
  }

  // Plain async iterable stream: wrap iteration and accumulate usage.
  if (typeof (v as unknown as AsyncIterable<unknown>)[Symbol.asyncIterator] === "function") {
    return wrapStream(lc, adapter, path, ctx, value as unknown as AsyncIterable<unknown>);
  }

  report(lc, adapter, path, ctx, adapter.usageFromResponse(path, value), value);
  return value;
}

/** Adds up a stream's usage as its chunks go by, and reports it once when the stream ends. */
function watchStream(lc: Lancelot, adapter: ProviderAdapter, path: string[], ctx: CallContext): StreamWatch {
  let reported = false;
  let usage: NormalisedUsage | null = null;
  // Model and ID usually arrive in the first chunk, usage in the last. Keep
  // whichever chunk first carried each so the final report has both.
  let modelSource: unknown = undefined;
  let idSource: unknown = undefined;
  let sawFinalUsage = false;

  return {
    chunk(value) {
      usage = mergeUsage(usage, adapter.usageFromChunk(path, value));
      if (adapter.isFinalUsage?.(value)) sawFinalUsage = true;
      if (modelSource === undefined && adapter.modelFrom(value)) modelSource = value;
      if (idSource === undefined && adapter.idFrom(value)) idSource = value;
    },
    finish() {
      if (reported) return;
      reported = true;
      let reportCtx = ctx;
      if (ctx.authz && !ctx.authz.unbounded && usage && adapter.isFinalUsage && !sawFinalUsage) {
        // Stopped before the final usage arrived. What we saw is less than what
        // is billed, so the permission settles at its maximum, not at that. (With
        // no maximum, what we saw is the best figure there is.)
        lc.authorizer.settle(ctx.authz.key, undefined, ctx.authz.latencyMs);
        reportCtx = { ...ctx, authz: undefined };
      }
      report(lc, adapter, path, reportCtx, usage, modelSource, idSource);
    },
  };
}

function wrapStream<S extends AsyncIterable<unknown>>(
  lc: Lancelot,
  adapter: ProviderAdapter,
  path: string[],
  ctx: CallContext,
  stream: S,
): S {
  const original = stream[Symbol.asyncIterator].bind(stream);
  const watch = watchStream(lc, adapter, path, ctx);

  return new Proxy(stream, {
    get(obj, prop, receiver) {
      if (prop === Symbol.asyncIterator) {
        return () => {
          const it = original();
          return {
            async next() {
              let r: IteratorResult<unknown>;
              try {
                r = await it.next();
              } catch (e) {
                // Broke off part way: report what arrived, and hold the rest (see watchStream).
                watch.finish();
                throw e;
              }
              if (r.done) watch.finish();
              else watch.chunk(r.value);
              return r;
            },
            async return(v?: unknown) {
              watch.finish();
              return it.return ? it.return(v) : { done: true as const, value: v };
            },
            async throw(e?: unknown) {
              watch.finish();
              if (it.throw) return it.throw(e);
              throw e;
            },
            [Symbol.asyncIterator]() {
              return this;
            },
          };
        };
      }
      const value = Reflect.get(obj, prop);
      if (typeof value !== "function") return value;
      // The provider SDK's toReadableStream() reads through the iterator, so give it the observed one.
      return value.bind(prop === "toReadableStream" ? receiver : obj);
    },
  }) as S;
}

function report(
  lc: Lancelot,
  adapter: ProviderAdapter,
  _path: string[],
  ctx: CallContext,
  usage: NormalisedUsage | null,
  source: unknown,
  idSource: unknown = source,
): void {
  const model = adapter.modelFrom(source) ?? ctx.requestedModel;
  if (!usage || !model) {
    // A permission was spent but no usage came back: settle it at its maximum rather than leave it open.
    if (ctx.authz) lc.authorizer.settle(ctx.authz.key, undefined, ctx.authz.latencyMs);
    return;
  }
  lc.trackResolved({
    customerId: ctx.customerId,
    workflow: ctx.workflow,
    agentId: ctx.agentId,
    owner: ctx.owner,
    runId: ctx.runId,
    attempt: ctx.attempt,
    tags: ctx.tags,
    provider: ctx.provider,
    billedBy: ctx.billedBy,
    model,
    costUsd: ctx.reportsCost ? usage.reportedCostUsd : undefined,
    inputTokens: usage.inputTokens,
    outputTokens: usage.outputTokens,
    cachedInputTokens: usage.cachedInputTokens,
    cacheWriteTokens: usage.cacheWriteTokens,
    cacheWrite1hTokens: usage.cacheWrite1hTokens,
    feature: ctx.feature,
    idempotencyKey: adapter.idFrom(idSource),
    authorizationKey: ctx.authz?.key,
    authorizationLatencyMs: ctx.authz?.latencyMs,
  });
}

const NOT_AUTHORIZED = Symbol("not authorized");

/**
 * Spending authorization for one attempt (Phase 2A pilot): Anthropic Messages,
 * OpenAI Chat Completions and Responses.
 *
 * shadow: the check runs in the background; the call goes out at once and is
 * never blocked. Its event carries the authorization key, which settles it.
 *
 * enforce: messages.create waits for permission, then dispatches exactly once
 * (the provider client's own retries are turned off for this call: each retry
 * would be a new billable attempt). A refusal throws LancelotBlockedError and
 * nothing is sent. A request the provider rejects before any work settles at
 * zero; any other failure after dispatch stays reserved until Lancelot can
 * reconcile it. The stream() helpers return their stream synchronously, so they
 * can't wait for permission and are refused under enforce.
 */
function authorizeCall(
  lc: Lancelot,
  adapter: ProviderAdapter,
  path: string[],
  ctx: CallContext,
  params: AnyRecord,
  thisArg: object,
  fn: AnyFn,
  args: unknown[],
  observeValue: (value: unknown) => unknown,
): unknown {
  const method = path[path.length - 1];
  const actx: AuthorizationContext = {
    agentId: ctx.agentId,
    runId: ctx.runId,
    workflow: ctx.workflow,
    customerId: ctx.customerId,
    reason: ctx.reason,
    step: ctx.step,
  };
  const key = newAttemptId();
  const nonce = newAttemptId();
  let d;
  try {
    // A request option "body" replaces the body the provider client sends: check what is actually sent.
    const body = args[1] && typeof args[1] === "object" ? (args[1] as AnyRecord).body : undefined;
    d = adapter.describe!(path, body && typeof body === "object" && !Array.isArray(body) ? (body as AnyRecord) : params, thisArg);
    // Priced as the provider that bills it: a host Lancelot can't bound yet is checked as unbounded.
    if (d.provider !== ctx.provider) d = { ...d, provider: ctx.provider };
  } catch {
    d = null;
  }

  if (lc.authorizationMode === "shadow") {
    if (!d) return NOT_AUTHORIZED;
    const holder: { key: string; latencyMs?: number; unbounded?: boolean } = { key, unbounded: !!d.unbounded_reason };
    ctx.authz = holder;
    void lc.authorizer
      .authorize(key, nonce, d, actx, { releaseOnGiveUp: false, observe: true })
      .then((a) => {
        holder.latencyMs = a.latencyMs;
      })
      .catch(() => {});
    return NOT_AUTHORIZED;
  }

  // enforce
  if (method === "stream") throw new LancelotBlockedError(ctx.customerId ?? "", "authorization_unsupported", { detail: path.join(".") });
  if (!d) throw new LancelotBlockedError(ctx.customerId ?? "", "authorization_refused", { detail: "the request couldn't be described" });
  const description = d;

  // A best-effort scope runs through an outage, so a permission that lands late is settled by the call, not released.
  const bestEffort = lc.authorizer.offlineAllows(actx);
  const sent = lc.authorizer.authorize(key, nonce, description, actx, { releaseOnGiveUp: !bestEffort }).then((a) => {
    if (a.kind === "duplicate" || a.kind === "conflict") {
      throw new LancelotBlockedError(ctx.customerId ?? "", "authorization_duplicate", { detail: a.kind });
    }
    // Needs a person's approval, and the caller gave no reason to show them. Nothing reserved, nothing sent.
    if (a.kind === "reason_required") throw new LancelotBlockedError(ctx.customerId ?? "", "authorization_reason_required");
    if (a.kind === "unavailable") {
      if (!bestEffort) throw new LancelotBlockedError(ctx.customerId ?? "", "authorization_unavailable");
      // Best effort: Lancelot said this scope may run without it. Its event still carries the key, in case the answer was lost, not the grant.
      ctx.authz = { key, latencyMs: a.latencyMs, unbounded: !!description.unbounded_reason };
      return { call: observeResult(asPromiseLike(fn.apply(thisArg, args)), observeValue) };
    }
    if (a.kind !== "answer") throw new LancelotBlockedError(ctx.customerId ?? "", "authorization_unavailable");
    if (a.decision === "hold") {
      // Over the agent's approval threshold: nothing reserved, nothing sent. A person decides; the app retries.
      if (a.approval) throw new LancelotHeldError(ctx.customerId ?? "", a.approval);
      throw new LancelotBlockedError(ctx.customerId ?? "", "authorization_refused", { detail: "approval_required" });
    }
    if (a.decision === "refuse") {
      throw new LancelotBlockedError(ctx.customerId ?? "", "authorization_refused", {
        detail: a.detail ?? a.reason ?? undefined,
        limiting: a.limiting ?? null,
        ...(a.refusedModel ? { refusedModel: a.refusedModel } : {}),
      });
    }
    ctx.authz = { key, latencyMs: a.latencyMs, unbounded: !!description.unbounded_reason };
    const callArgs = [...args];
    while (callArgs.length < 1) callArgs.push({});
    const reqOpts = callArgs[1] && typeof callArgs[1] === "object" ? (callArgs[1] as AnyRecord) : {};
    callArgs[1] = { ...reqOpts, maxRetries: 0 };
    let dispatched: unknown;
    try {
      // Nothing to hold to one request when there is no ceiling either.
      const target = description.unbounded_reason ? thisArg : (adapter.singleRequest?.(thisArg) ?? thisArg);
      dispatched = fn.apply(target, callArgs);
    } catch (e) {
      // Thrown before anything went out.
      lc.authorizer.settle(key, 0, a.latencyMs);
      throw e;
    }
    return {
      call: observeResult(asPromiseLike(dispatched), observeValue, (e) => {
        if (rejectedBeforeWork(e)) lc.authorizer.settle(key, 0, a.latencyMs);
      }),
    };
  });
  return permittedCall(sent);
}

/**
 * The promise an enforced call returns: the answer, or the provider's withResponse() and asResponse() once
 * permitted. _thenUnwrap() is how OpenAI's parse() helpers read the answer: it chains on the permitted call.
 */
function permittedCall(sent: Promise<{ call: PromiseLike<unknown> }>): Promise<unknown> {
  // Boxed, because reading the answer uses up the body asResponse() hands over.
  let raw = false;
  const answer = sent.then((s) => (raw ? undefined : s.call));
  const handOver = () => {
    raw = true;
    answer.catch(() => {}); // reported by the promise returned here instead
  };
  const via = (method: "withResponse" | "asResponse") => () => {
    handOver();
    return sent.then((s) => (s.call as unknown as ApiPromise)[method]());
  };
  const thenUnwrap = (transform: (value: unknown, props: unknown) => unknown) => {
    handOver();
    return permittedCall(
      sent.then((s) => {
        const call = s.call as unknown as Partial<ApiPromise>;
        return {
          call: (typeof call._thenUnwrap === "function"
            ? call._thenUnwrap(transform as (value: unknown) => unknown)
            : Promise.resolve(s.call).then((v) => transform(v, {}))) as PromiseLike<unknown>,
        };
      }),
    );
  };
  return Object.assign(answer, { withResponse: via("withResponse"), asResponse: via("asResponse"), _thenUnwrap: thenUnwrap });
}

function resolve<T>(v: T | ((p: AnyRecord) => T | undefined) | undefined, params: AnyRecord): T | undefined {
  if (typeof v === "function") {
    try {
      return (v as (p: AnyRecord) => T | undefined)(params);
    } catch {
      return undefined;
    }
  }
  return v;
}

function samePath(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((s, i) => s === b[i]);
}

function isPrefixOfAny(path: string[], methods: string[][]): boolean {
  return methods.some((m) => m.length > path.length && path.every((s, i) => s === m[i]));
}

function asPromiseLike(v: unknown): PromiseLike<unknown> {
  return isPromiseLike(v) ? v : Promise.resolve(v);
}

function isPromiseLike(v: unknown): v is PromiseLike<unknown> {
  return !!v && typeof (v as PromiseLike<unknown>).then === "function";
}

/** Reasoning models count thinking in the output limit, so a cap there could cut the thinking itself. */
export const REASONING_MODEL = /^(o\d|gpt-5|codex)/i;

/**
 * Lower a request's output limit to `cap`. Never raises a limit, and leaves
 * requests alone where a cap would cut thinking rather than the answer:
 * Anthropic calls with thinking on, OpenAI reasoning models. Embeddings have
 * no output. On anything unexpected the params pass through unchanged.
 */
export function capOutput(provider: string, path: string[], params: AnyRecord, cap: number): AnyRecord {
  try {
    const lower = (key: string): AnyRecord | null =>
      typeof params[key] === "number" && (params[key] as number) > cap ? { ...params, [key]: cap } : null;
    if (provider === "anthropic") {
      const thinking = params.thinking as AnyRecord | undefined;
      if (thinking && thinking.type !== "disabled") return params;
      return lower("max_tokens") ?? params;
    }
    if (provider === "openai") {
      const kind = path[0] === "beta" ? path[1] : path[0];
      if (kind === "embeddings" || path[path.length - 1] === "compact") return params; // no output limit to lower
      const model = typeof params.model === "string" ? params.model : "";
      const reasoning = REASONING_MODEL.test(model) || params.reasoning_effort !== undefined || params.reasoning !== undefined;
      if (kind === "responses") {
        if (typeof params.max_output_tokens === "number") return lower("max_output_tokens") ?? params;
        return reasoning ? params : { ...params, max_output_tokens: cap };
      }
      if (kind === "chat") {
        if (typeof params.max_completion_tokens === "number") return lower("max_completion_tokens") ?? params;
        if (typeof params.max_tokens === "number") return lower("max_tokens") ?? params;
        return reasoning ? params : { ...params, max_completion_tokens: cap };
      }
      return lower("max_tokens") ?? params; // legacy completions
    }
    if (provider === "google") {
      // Gemini's output limit counts its thinking too, so only calls with thinking turned off are capped.
      const config = (params.config && typeof params.config === "object" ? params.config : {}) as AnyRecord;
      const thinking = config.thinkingConfig as AnyRecord | undefined;
      if (thinking?.thinkingBudget !== 0) return params;
      const max = config.maxOutputTokens;
      if (typeof max === "number" && max <= cap) return params;
      return { ...params, config: { ...config, maxOutputTokens: cap } };
    }
    return params;
  } catch {
    return params;
  }
}
