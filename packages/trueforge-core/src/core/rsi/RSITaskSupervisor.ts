import { RSIGovernance, type RSIPolicy } from './RSIGovernance';

/** Owned by trusted runtime code, never exposed as a model tool. One instance per runtime. */
export class RSITaskSupervisor {
  private readonly tasks = new Map<string, RSIGovernance>();
  private readonly admitted = new Set<string>();
  private stopped = false;
  private readonly policy: Readonly<RSIPolicy>;

  constructor(
    policy: RSIPolicy,
    private readonly maxTasks: number,
  ) {
    if (!Number.isSafeInteger(maxTasks) || maxTasks < 1) {
      throw new Error('Invalid RSI task capacity');
    }
    this.policy = Object.freeze({ ...policy });
  }

  start(taskId: string): RSIGovernance {
    if (this.stopped || !this.policy.enabled) {
      throw new Error('RSI supervisor disabled or stopped');
    }
    if (taskId.trim() === '' || this.admitted.has(taskId) || this.tasks.size >= this.maxTasks) {
      throw new Error('Invalid, duplicate or over-capacity RSI task');
    }
    const gate = new RSIGovernance(this.policy);
    this.admitted.add(taskId);
    this.tasks.set(taskId, gate);
    return gate;
  }

  finish(taskId: string): void {
    const gate = this.tasks.get(taskId);
    gate?.stop();
    this.tasks.delete(taskId);
  }

  stopAll(): void {
    this.stopped = true;
    for (const gate of this.tasks.values()) {
      gate.stop();
    }
    this.tasks.clear();
  }

  snapshot() {
    return { stopped: this.stopped, activeTasks: this.tasks.size };
  }
}
