import Database from 'better-sqlite3';

export interface RSILedgerLimits {
  tokens: number;
  costMicros: number;
}

function valid(value: number): boolean {
  return Number.isSafeInteger(value) && value > 0;
}

/** Separate operator-owned local ledger. Missing state never authorizes work. */
export class RSISafetyLedger {
  private readonly db: Database.Database;

  constructor(path: string) {
    this.db = new Database(path, { fileMustExist: true });
  }

  /** Explicit offline provisioning only; never called by the agent runtime. */
  static provision(path: string, limits: RSILedgerLimits): void {
    if (!valid(limits.tokens) || !valid(limits.costMicros)) {
      throw new Error('Invalid RSI ledger limits');
    }
    const db = new Database(path);
    try {
      db.transaction(() => {
        db.exec(`CREATE TABLE rsi_control (id INTEGER PRIMARY KEY CHECK (id = 1), stopped INTEGER NOT NULL CHECK (stopped IN (0, 1)), token_limit INTEGER NOT NULL, cost_limit INTEGER NOT NULL, tokens INTEGER NOT NULL, cost_micros INTEGER NOT NULL);
          CREATE TABLE rsi_reservation (reservation_id TEXT PRIMARY KEY, tokens INTEGER NOT NULL, cost_micros INTEGER NOT NULL);`);
        db.prepare('INSERT INTO rsi_control VALUES (1, 0, ?, ?, 0, 0)').run(limits.tokens, limits.costMicros);
      }).immediate();
    } finally {
      db.close();
    }
  }

  reserve(input: { reservationId: string; tokens: number; costMicros: number }): boolean {
    if (input.reservationId.trim() === '' || !valid(input.tokens) || !valid(input.costMicros)) {
      return false;
    }
    return this.db
      .transaction(() => {
        const inserted = this.db
          .prepare('INSERT OR IGNORE INTO rsi_reservation VALUES (?, ?, ?)')
          .run(input.reservationId, input.tokens, input.costMicros);
        if (inserted.changes !== 1) {
          return false;
        }
        const updated = this.db
          .prepare(
            'UPDATE rsi_control SET tokens = tokens + ?, cost_micros = cost_micros + ? WHERE id = 1 AND stopped = 0 AND ? <= token_limit - tokens AND ? <= cost_limit - cost_micros',
          )
          .run(input.tokens, input.costMicros, input.tokens, input.costMicros);
        if (updated.changes !== 1) {
          this.db.prepare('DELETE FROM rsi_reservation WHERE reservation_id = ?').run(input.reservationId);
          return false;
        }
        return true;
      })
      .immediate();
  }

  stop(): void {
    const result = this.db.prepare('UPDATE rsi_control SET stopped = 1 WHERE id = 1').run();
    if (result.changes !== 1) {
      throw new Error('RSI control state missing');
    }
  }

  close(): void {
    this.db.close();
  }
}
