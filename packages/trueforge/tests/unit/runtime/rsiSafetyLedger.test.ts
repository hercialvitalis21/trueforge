import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { RSISafetyLedger } from '../../../src/runtime/rsi/RSISafetyLedger';

let dir: string;
let path: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rsi-ledger-'));
  path = join(dir, 'ledger.sqlite');
});
afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});
const reservation = { reservationId: 'a', tokens: 6, costMicros: 6 };

test('missing ledger fails closed', () => {
  expect(() => new RSISafetyLedger(path)).toThrow();
});
test('reservations and stop survive reopening', () => {
  RSISafetyLedger.provision(path, { tokens: 10, costMicros: 10 });
  const first = new RSISafetyLedger(path);
  expect(first.reserve(reservation)).toBe(true);
  first.close();
  const second = new RSISafetyLedger(path);
  expect(second.reserve(reservation)).toBe(false);
  expect(second.reserve({ ...reservation, reservationId: 'b' })).toBe(false);
  second.stop();
  second.close();
  const third = new RSISafetyLedger(path);
  expect(third.reserve({ reservationId: 'c', tokens: 1, costMicros: 1 })).toBe(false);
  third.close();
});
test('two connections share the same budget and stop state', () => {
  RSISafetyLedger.provision(path, { tokens: 10, costMicros: 10 });
  const first = new RSISafetyLedger(path);
  const second = new RSISafetyLedger(path);
  expect(first.reserve(reservation)).toBe(true);
  expect(second.reserve({ ...reservation, reservationId: 'b' })).toBe(false);
  first.stop();
  expect(second.reserve({ reservationId: 'c', tokens: 1, costMicros: 1 })).toBe(false);
  first.close();
  second.close();
});
test('reprovisioning cannot reset a stopped ledger', () => {
  RSISafetyLedger.provision(path, { tokens: 10, costMicros: 10 });
  const ledger = new RSISafetyLedger(path);
  ledger.stop();
  ledger.close();
  expect(() => RSISafetyLedger.provision(path, { tokens: 100, costMicros: 100 })).toThrow();
  const reopened = new RSISafetyLedger(path);
  expect(reopened.reserve(reservation)).toBe(false);
  reopened.close();
});
