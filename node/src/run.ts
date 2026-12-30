import type { Outcome, OutcomeDetails, Owner, RunHandle, RunOptions } from "./types.ts";

/** One run of a workflow, as seen by every call made inside lc.run(). */
export interface RunState {
  runId: string;
  customerId?: string;
  workflow?: string;
  agentId?: string;
  owner?: Owner;
  tags?: Record<string, string>;
  /** Why the run needs to spend and at which step: sent with its spending checks, never with its events. */
  reason?: string;
  step?: string;
  attempt: number;
  outcome?: { outcome: Outcome; details?: OutcomeDetails };
}

/** The part of AsyncLocalStorage the SDK uses. */
interface RunStore {
  getStore(): RunState | undefined;
  run<T>(state: RunState, fn: () => T): T;
}

type AlsClass = new () => RunStore;

/**
 * Where the current run lives. The SDK has no imports from node:, so it keeps
 * loading in any runtime with fetch: Node, Bun, Deno, Vercel Edge, Cloudflare.
 *   1. A global AsyncLocalStorage (Vercel Edge, Cloudflare with nodejs_compat, Deno).
 *   2. node:async_hooks through process.getBuiltinModule (Node 20.16+, 22.3+, Bun).
 *   3. Otherwise a plain variable set for the run's lifetime: correct for one
 *      run at a time; concurrent runs in the same process may share tags.
 */
function createStore(): RunStore {
  const g = globalThis as { AsyncLocalStorage?: AlsClass; process?: { getBuiltinModule?: (id: string) => unknown } };
  try {
    if (typeof g.AsyncLocalStorage === "function") return new g.AsyncLocalStorage();
    const hooks = g.process?.getBuiltinModule?.("node:async_hooks") as { AsyncLocalStorage?: AlsClass } | undefined;
    if (hooks && typeof hooks.AsyncLocalStorage === "function") return new hooks.AsyncLocalStorage();
  } catch {
    // fall through to the plain store
  }
  let current: RunState | undefined;
  return {
    getStore: () => current,
    run<T>(state: RunState, fn: () => T): T {
      const previous = current;
      current = state;
      let result: T;
      try {
        result = fn();
      } catch (e) {
        current = previous;
        throw e;
      }
      if (result && typeof (result as { then?: unknown }).then === "function") {
        // Async run: keep the tags until it settles, then put back what was there.
        const restore = () => {
          if (current === state) current = previous;
        };
        (result as unknown as Promise<unknown>).then(restore, restore);
      } else {
        current = previous;
      }
      return result;
    },
  };
}

const store = createStore();

/** The run the current code is inside, if any. Survives awaits and callbacks. */
export function currentRun(): RunState | undefined {
  return store.getStore();
}

export function runWithin<T>(state: RunState, fn: () => T): T {
  return store.run(state, fn);
}

export function newRunState(options: RunOptions): RunState {
  return {
    runId: (options.runId ?? randomRunId()).slice(0, 200),
    customerId: options.customerId,
    workflow: options.workflow,
    agentId: options.agentId,
    owner: options.owner,
    tags: options.tags,
    reason: options.reason,
    step: options.step,
    attempt: 1,
  };
}

export function handleFor(state: RunState): RunHandle {
  return {
    get runId() {
      return state.runId;
    },
    get attempt() {
      return state.attempt;
    },
    retry() {
      state.attempt = Math.min(1000, state.attempt + 1);
    },
    outcome(outcome: Outcome, details?: OutcomeDetails) {
      state.outcome = { outcome, details };
    },
    reason(reason: string, step?: string) {
      state.reason = reason;
      if (step !== undefined) state.step = step;
    },
  };
}

function randomRunId(): string {
  const c = (globalThis as { crypto?: { randomUUID?: () => string } }).crypto;
  if (c?.randomUUID) return `run_${c.randomUUID()}`;
  return `run_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 12)}`;
}
