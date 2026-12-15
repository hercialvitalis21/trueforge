export interface RSIPolicy {
  enabled: boolean;
  maxRefinements: number;
  maxReviews: number;
  maxTokens: number;
  maxCostMicros: number;
  maxDurationMs: number;
}

export type RSIAction =
  | 'review'
  | 'refine'
  | 'record_learning'
  | 'propose_change'
  | 'apply_change'
  | 'expand_permissions'
  | 'change_governance';
export interface RSIReservation {
  action: RSIAction;
  tokens: number;
  costMicros: number;
}
export type RSIDecision =
  | { allowed: true }
  | {
      allowed: false;
      reason:
        | 'disabled'
        | 'cancelled'
        | 'deadline'
        | 'forbidden'
        | 'approval_required'
        | 'invalid_budget'
        | 'budget_exhausted'
        | 'iteration_limit';
    };

function validLimit(value: number): boolean {
  return Number.isSafeInteger(value) && value >= 0;
}

/** Per-task admission control. Callers must reserve worst-case usage before dispatch and enforce it at the provider boundary. */
export class RSIGovernance {
  private readonly policy: Readonly<RSIPolicy>;
  private readonly started = performance.now();
  private readonly controller = new AbortController();
  private readonly deadlineTimer: ReturnType<typeof setTimeout> | undefined;
  private refinements = 0;
  private reviews = 0;
  private tokens = 0;
  private costMicros = 0;

  constructor(policy: RSIPolicy) {
    if (
      ![policy.maxRefinements, policy.maxReviews, policy.maxTokens, policy.maxCostMicros, policy.maxDurationMs].every(
        validLimit,
      )
    ) {
      throw new Error('Invalid RSI policy limits');
    }
    if (policy.maxDurationMs > 2_147_483_647) {
      throw new Error('RSI duration exceeds supported timer range');
    }
    this.policy = Object.freeze({ ...policy });
    this.deadlineTimer = policy.enabled
      ? setTimeout(() => {
          this.stop();
        }, policy.maxDurationMs)
      : undefined;
    this.deadlineTimer?.unref();
  }

  get signal(): AbortSignal {
    return this.controller.signal;
  }

  stop(): void {
    clearTimeout(this.deadlineTimer);
    this.controller.abort();
  }

  reserve(request: RSIReservation): RSIDecision {
    if (!this.policy.enabled) {
      return { allowed: false, reason: 'disabled' };
    }
    if (this.signal.aborted) {
      return { allowed: false, reason: 'cancelled' };
    }
    if (performance.now() - this.started >= this.policy.maxDurationMs) {
      this.stop();
      return { allowed: false, reason: 'deadline' };
    }
    if (request.action === 'expand_permissions' || request.action === 'change_governance') {
      return { allowed: false, reason: 'forbidden' };
    }
    if (
      request.action === 'apply_change' ||
      request.action === 'propose_change' ||
      request.action === 'record_learning'
    ) {
      return { allowed: false, reason: 'approval_required' };
    }
    if (!new Set<string>(['review', 'refine']).has(request.action)) {
      return { allowed: false, reason: 'forbidden' };
    }
    if (
      !validLimit(request.tokens) ||
      !validLimit(request.costMicros) ||
      request.tokens === 0 ||
      request.costMicros === 0
    ) {
      return { allowed: false, reason: 'invalid_budget' };
    }
    if (
      request.tokens > this.policy.maxTokens - this.tokens ||
      request.costMicros > this.policy.maxCostMicros - this.costMicros
    ) {
      return { allowed: false, reason: 'budget_exhausted' };
    }
    if (
      (request.action === 'review' && this.reviews >= this.policy.maxReviews) ||
      (request.action === 'refine' && this.refinements >= this.policy.maxRefinements)
    ) {
      return { allowed: false, reason: 'iteration_limit' };
    }
    this.tokens += request.tokens;
    this.costMicros += request.costMicros;
    if (request.action === 'review') {
      this.reviews++;
    } else {
      this.refinements++;
    }
    return { allowed: true };
  }

  snapshot() {
    return {
      reviews: this.reviews,
      refinements: this.refinements,
      reservedTokens: this.tokens,
      reservedCostMicros: this.costMicros,
      stopped: this.signal.aborted,
    };
  }
}
