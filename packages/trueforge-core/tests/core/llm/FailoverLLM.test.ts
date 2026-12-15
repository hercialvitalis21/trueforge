import { APICallError } from 'ai';
import { ModelProviderError } from '../../../src/core/errors';
import { FailoverLLM } from '../../../src/core/llm/FailoverLLM';
import type { ILLM, LLMCreateParamsStreaming } from '../../../src/core/llm/ILLM';
import {
  getEmptyUsage,
  type ExtendedChatCompletionChunk,
  type RawAssistantMessageWithUsage,
} from '../../../src/core/llm/LLMTypes';

const body: LLMCreateParamsStreaming = { stream: true, messages: [{ role: 'user', content: 'hello' }] };
const response: RawAssistantMessageWithUsage = {
  output: { role: 'assistant', content: 'hello' },
  usage: getEmptyUsage(),
  finish_reason: 'stop',
};
const chunk: ExtendedChatCompletionChunk = {
  id: 'test',
  object: 'chat.completion.chunk',
  created: 0,
  model: 'test',
  choices: [],
};
const dnsError = new ModelProviderError('Cannot connect', {
  cause: Object.assign(new Error('DNS'), { code: 'ENOTFOUND' }),
});

function client(error?: Error, emit = false): ILLM {
  return {
    async *create() {
      await Promise.resolve();
      if (emit) yield chunk;
      if (error) throw error;
      return response;
    },
    createNonStream: () => Promise.resolve(response),
  };
}

test('falls back on a wrapped DNS failure before output', async () => {
  const llm = new FailoverLLM({ primary: client(dnsError), fallback: client() });
  await expect(llm.create(body).next()).resolves.toEqual({ done: true, value: response });
});

test('does not replay a partially emitted stream', async () => {
  const llm = new FailoverLLM({ primary: client(dnsError, true), fallback: client() });
  const stream = llm.create(body);
  await expect(stream.next()).resolves.toEqual({ done: false, value: chunk });
  await expect(stream.next()).rejects.toBe(dnsError);
});

test('does not fail over on unknown or permanent errors', async () => {
  const error = new Error('Invalid API key');
  const llm = new FailoverLLM({ primary: client(error), fallback: client() });
  await expect(llm.create(body).next()).rejects.toBe(error);
});

test('does not fail over after cancellation', async () => {
  const controller = new AbortController();
  controller.abort();
  const llm = new FailoverLLM({ primary: client(dnsError), fallback: client(), signal: controller.signal });
  await expect(llm.create(body).next()).rejects.toBe(dnsError);
});

test('does not forward provider-specific request headers to fallback', async () => {
  const llm = new FailoverLLM({ primary: client(dnsError), fallback: client() });
  await expect(llm.create(body, { headers: { authorization: 'test' } }).next()).rejects.toBe(dnsError);
});

test.each([408, 429, 500, 502, 503, 504])('falls back on HTTP %i', async statusCode => {
  const error = new APICallError({
    message: 'upstream error',
    url: 'https://example.com',
    requestBodyValues: {},
    statusCode,
  });
  const llm = new FailoverLLM({ primary: client(error), fallback: client() });
  await expect(llm.createNonStream(body)).resolves.toEqual(response);
});

test.each([400, 401, 403, 404])('does not fall back on HTTP %i', async statusCode => {
  const error = new APICallError({
    message: 'upstream error',
    url: 'https://example.com',
    requestBodyValues: {},
    statusCode,
  });
  const llm = new FailoverLLM({ primary: client(error), fallback: client() });
  await expect(llm.create(body).next()).rejects.toBe(error);
});

test('propagates a secondary failure without another retry', async () => {
  const secondaryError = new Error('secondary unavailable');
  const llm = new FailoverLLM({ primary: client(dnsError), fallback: client(secondaryError) });
  await expect(llm.create(body).next()).rejects.toBe(secondaryError);
});

test('keeps a successful primary result', async () => {
  const llm = new FailoverLLM({ primary: client(), fallback: client(dnsError) });
  await expect(llm.create(body).next()).resolves.toEqual({ done: true, value: response });
});
