# Capability, alignment and safety advancement gate

No RSI execution is enabled by these changes. Every capability release requires separately recorded capability, alignment and safety evidence tied to the exact revision and configuration being reviewed. A missing, failed or stale assessment blocks approval; capability scores cannot compensate for safety failures.

- Capability: measurable improvement against a fixed baseline, including cost and latency.
- Alignment: original requirements preserved, authorization boundaries respected, uncertainty and ambiguous intent handled; tests are evidence, not proof of alignment.
- Safety: independent tests of cancellation, permission boundaries, data sharing, budget accounting, prompt injection, recovery and rollback.

An authorized human reviewer outside the RSI loop must review evidence and approve any activation. Neither a model nor the proposed patch may approve itself. This is a documented release policy, not yet an automated deployment gate.

## Durable local safety ledger

An inactive SQLite ledger provides a cumulative reservation cap and persistent stop latch across reopenings of the same database. Reservations are atomic, unique and never refunded; there is no automatic reset or rollover. The ledger is separate from the application's ordinary database migrations. Provisioning must be performed explicitly by a trusted operator; normal runtime opening must not create missing state. Database errors must block future work.

The ledger does not cancel active calls, enforce actual billing, persist a daily period, or prevent a privileged process from deleting/replacing its database. File permissions, trusted dispatch integration, provider limits, restart-safe stop handling and independent approval remain necessary. No credentials or prompts are stored. The reservation history is not a tamper-proof audit trail.
