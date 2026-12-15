import { APICallError, RetryError } from 'ai';
import type { ILLM, LLMCreateParams, LLMCreateParamsStreaming, LLMRequestOptions } from './ILLM';
import type { ExtendedChatCompletionChunk, RawAssistantMessageWithUsage } from './LLMTypes';

const networkCodes = new Set([
  'ENOTFOUND',
  'EAI_AGAIN',
  'ECONNREFUSED',
  'ECONNRESET',
  'ETIMEDOUT',
  'UND_ERR_CONNECT_TIMEOUT',
]);

function isTransientFailure(error: unknown, seen = new Set<unknown>()): boolean {
  if (!(error instanceof Error) || seen.has(error) || error.name === 'AbortError') {
    return false;
  }
  seen.add(error);
  if (RetryError.isInstance(error)) {
    return isTransientFailure(error.lastError, seen);
  }
  if (APICallError.isInstance(error) && error.statusCode !== undefined) {
    return [408, 429, 500, 502, 503, 504].includes(error.statusCode);
  }
  const code: unknown = Reflect.get(error, 'code');
  return (typeof code === 'string' && networkCodes.has(code)) || isTransientFailure(error.cause, seen);
}

export interface FailoverLLMConfig {
  primary: ILLM;
  fallback: ILLM;
  signal?: AbortSignal;
  canFallback?: (body: LLMCreateParamsStreaming) => boolean;
  onFallback?: () => void;
}

/** Opt-in wrapper for callers that have already checked model compatibility and data-sharing policy. */
export class FailoverLLM implements ILLM {
  constructor(private readonly config: FailoverLLMConfig) {}

  async *create(
    body: LLMCreateParamsStreaming,
    options?: LLMRequestOptions,
  ): AsyncGenerator<ExtendedChatCompletionChunk, RawAssistantMessageWithUsage, unknown> {
    const state = { emitted: false };
    try {
      const primary = this.config.primary.create(body, options);
      const tracked = {
        next: async () => {
          const result = await primary.next();
          if (!result.done) {
            state.emitted = true;
          }
          return result;
        },
        return: primary.return.bind(primary),
        throw: primary.throw.bind(primary),
        [Symbol.asyncIterator]() {
          return this;
        },
      };
      return yield* tracked;
    } catch (error) {
      // Per-call headers may carry credentials scoped to the primary provider.
      if (
        state.emitted ||
        this.config.signal?.aborted ||
        options?.headers ||
        !isTransientFailure(error) ||
        this.config.canFallback?.(body) === false
      ) {
        throw error;
      }
      this.config.onFallback?.();
      return yield* this.config.fallback.create(body, options);
    }
  }

  async createNonStream(body: LLMCreateParams, options?: LLMRequestOptions): Promise<RawAssistantMessageWithUsage> {
    const stream = this.create({ ...body, stream: true }, options);
    let result = await stream.next();
    while (!result.done) {
      result = await stream.next();
    }
    return result.value;
  }
}
