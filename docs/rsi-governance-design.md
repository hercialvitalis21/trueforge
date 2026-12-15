# Partial RSI governance foundation

Status: inactive core library; no agent execution or provider calls are wired to this component.

The per-task admission gate copies the operator policy, rejects disabled, stopped, expired, forbidden and over-budget requests, and reserves worst-case tokens and integer micro-dollar cost before admission. It allows only review and refinement. Learning records and change proposals/applications require an external approval workflow, which is not implemented. Permission expansion and governance changes are denied. There is no approval bypass method.

The caller must calculate trusted worst-case cost and tokens, account for retries and failover, pass cancellation to the provider, enforce actual request limits, and honor the active deadline signal. The gate checks the deadline on admission and schedules cooperative cancellation at expiry; it cannot force a remote provider to stop. Reservations are never refunded. This is not a global or daily spending cap, a security sandbox, a tamper-proof audit log, or a production emergency stop. Separate processes or newly created gates can have independent budgets. Do not expose the controller or policy construction to model tools.

Activation requires integration with a trusted runtime owner, provider-level bounds, global budget accounting, cancellation tests, authorization and audit storage. Source-code deployment, permission changes and persistent learning remain inactive.

The inactive task supervisor adds a process-local stop latch, simultaneous task capacity, and rejects reuse of previously admitted task IDs for its lifetime. Trusted runtime code must own a single supervisor; there is no reset method. Task IDs are retained in memory until the supervisor is discarded, so long-lived use needs bounded durable tracking. The latch does not survive process restart, does not cancel ordinary agents, and does not enforce a daily spending cap.
