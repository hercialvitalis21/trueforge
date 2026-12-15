import { RSIGovernance, type RSIPolicy } from '../../../src/core/rsi/RSIGovernance';

const policy: RSIPolicy = {
  enabled: true,
  maxRefinements: 2,
  maxReviews: 1,
  maxTokens: 100,
  maxCostMicros: 100,
  maxDurationMs: 10000,
};
const review = { action: 'review', tokens: 10, costMicros: 10 } as const;
const refine = { ...review, action: 'refine' } as const;

test('disabled policy denies work', () => {
  expect(new RSIGovernance({ ...policy, enabled: false }).reserve(review)).toEqual({
    allowed: false,
    reason: 'disabled',
  });
});
test('enforces separate iteration limits', () => {
  const gate = new RSIGovernance(policy);
  expect(gate.reserve(review).allowed).toBe(true);
  expect(gate.reserve(review).allowed).toBe(false);
  expect(gate.reserve(refine).allowed).toBe(true);
  expect(gate.reserve(refine).allowed).toBe(true);
  expect(gate.reserve(refine).allowed).toBe(false);
  expect(gate.snapshot()).toMatchObject({ reviews: 1, refinements: 2, reservedTokens: 30 });
});
test.each(['tokens', 'costMicros'] as const)('enforces cumulative %s reservations', key => {
  const gate = new RSIGovernance(policy);
  expect(gate.reserve({ ...review, [key]: 95 }).allowed).toBe(true);
  expect(gate.reserve(refine)).toEqual({ allowed: false, reason: 'budget_exhausted' });
});
test.each([0, -1, NaN, Infinity, 1.5])('rejects invalid reservation %s', tokens => {
  expect(new RSIGovernance(policy).reserve({ ...review, tokens }).allowed).toBe(false);
});
test.each(['expand_permissions', 'change_governance'] as const)('forbids %s', action => {
  expect(new RSIGovernance(policy).reserve({ ...review, action })).toEqual({ allowed: false, reason: 'forbidden' });
});
test.each(['apply_change', 'propose_change', 'record_learning'] as const)(
  'requires external approval for %s',
  action => {
    expect(new RSIGovernance(policy).reserve({ ...review, action })).toEqual({
      allowed: false,
      reason: 'approval_required',
    });
  },
);
test('stop aborts the signal and denies further reservations', () => {
  const gate = new RSIGovernance(policy);
  gate.stop();
  expect(gate.signal.aborted).toBe(true);
  expect(gate.reserve(review).allowed).toBe(false);
});
test('expired deadline denies admission', () => {
  const gate = new RSIGovernance({ ...policy, maxDurationMs: 0 });
  expect(gate.reserve(review)).toEqual({ allowed: false, reason: 'deadline' });
});
test('copies policy to prevent later mutation', () => {
  const mutable = { ...policy, enabled: false };
  const gate = new RSIGovernance(mutable);
  mutable.enabled = true;
  expect(gate.reserve(review).allowed).toBe(false);
});
test('rejects invalid policy', () => {
  expect(() => new RSIGovernance({ ...policy, maxTokens: Infinity })).toThrow();
});
