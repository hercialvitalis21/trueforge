import { RSIGovernance } from '../../../src/core/rsi/RSIGovernance';
import { RSITaskSupervisor } from '../../../src/core/rsi/RSITaskSupervisor';

const policy = {
  enabled: true,
  maxRefinements: 2,
  maxReviews: 1,
  maxTokens: 100,
  maxCostMicros: 100,
  maxDurationMs: 10000,
};
const review = { action: 'review', tokens: 10, costMicros: 10 } as const;

test('stop latch cancels all admitted tasks and rejects new tasks', () => {
  const supervisor = new RSITaskSupervisor(policy, 2);
  const a = supervisor.start('a');
  const b = supervisor.start('b');
  supervisor.stopAll();
  expect(a.signal.aborted && b.signal.aborted).toBe(true);
  expect(a.reserve(review).allowed).toBe(false);
  expect(() => supervisor.start('c')).toThrow();
  expect(supervisor.snapshot()).toEqual({ stopped: true, activeTasks: 0 });
});

test('rejects duplicate and over-capacity tasks and releases finished slots', () => {
  const supervisor = new RSITaskSupervisor(policy, 1);
  const a = supervisor.start('a');
  expect(() => supervisor.start('a')).toThrow();
  expect(() => supervisor.start('b')).toThrow();
  supervisor.finish('a');
  expect(a.signal.aborted).toBe(true);
  expect(() => supervisor.start('a')).toThrow();
  expect(supervisor.start('b').signal.aborted).toBe(false);
  supervisor.stopAll();
});

test('disabled supervisor cannot start tasks', () => {
  expect(() => new RSITaskSupervisor({ ...policy, enabled: false }, 1).start('a')).toThrow();
});

test('active deadline aborts without another reservation', async () => {
  const gate = new RSIGovernance({ ...policy, maxDurationMs: 5 });
  await new Promise<void>(resolve => setTimeout(resolve, 30));
  expect(gate.signal.aborted).toBe(true);
  expect(gate.reserve(review).allowed).toBe(false);
});

test('rejects unsupported timer duration instead of overflowing', () => {
  expect(() => new RSIGovernance({ ...policy, maxDurationMs: 2_147_483_648 })).toThrow();
});
