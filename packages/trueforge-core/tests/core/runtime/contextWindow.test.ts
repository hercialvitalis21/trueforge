import type { ChatCompletionMessageParam } from 'openai/resources/chat';
import type { ILLM } from '../../../src/core/llm/ILLM';
import type { ExtendedChatCompletionChunk, RawAssistantMessageWithUsage } from '../../../src/core/llm/LLMTypes';
import { getEmptyUsage } from '../../../src/core/llm/LLMTypes';
import { AgentThread } from '../../../src/core/runtime/AgentThread';
import { InternalEventType, type InternalThreadDoneEvent } from '../../../src/core/runtime/AgentThread.types';
import { estimateTokensForContextMessages } from '../../../src/core/runtime/contextUtils';
import {
  ContextWindowExceededError,
  estimateTokensForChatMessage,
  fitLlmRequestToContextWindow,
  resolveInputTokenBudget,
} from '../../../src/core/runtime/contextWindow';
import { NOOP_AGENT_TRACING } from '../../../src/core/tracing/NoopAgentTracing';
import '../harnessMocks';
import { makeSilentLogger, TEST_MODEL_NAME } from '../harnessMocks';

const silentLogger = makeSilentLogger();

function textMessage(role: 'user' | 'assistant' | 'system', content: string): ChatCompletionMessageParam {
  return { role, content };
}

function pngDataUrl(input: { width: number; height: number; padBytes: number }): string {
  const signature = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdrData = Buffer.alloc(13);
  ihdrData.writeUInt32BE(input.width, 0);
  ihdrData.writeUInt32BE(input.height, 4);
  ihdrData[8] = 8;
  ihdrData[9] = 2;
  const ihdr = Buffer.concat([Buffer.from([0, 0, 0, 13]), Buffer.from('IHDR'), ihdrData, Buffer.alloc(4)]);
  const bytes = Buffer.concat([signature, ihdr, Buffer.alloc(input.padBytes)]);
  return `data:image/png;base64,${bytes.toString('base64')}`;
}

// eslint-disable-next-line @typescript-eslint/require-await -- async generator fixture, not awaiting I/O
async function* textReplyStream(
  content: string,
): AsyncGenerator<ExtendedChatCompletionChunk, RawAssistantMessageWithUsage, unknown> {
  yield {
    id: 'chunk-1',
    object: 'chat.completion.chunk',
    created: 0,
    model: 'test-model',
    choices: [{ index: 0, delta: { content, role: 'assistant' }, finish_reason: 'stop', logprobs: null }],
  };
  return {
    output: { role: 'assistant', content },
    usage: getEmptyUsage(),
    finish_reason: 'stop',
  };
}

async function runThread(input: {
  context: ConstructorParameters<typeof AgentThread>[0]['context'];
  contextLength: number;
  create: ILLM['create'];
}): Promise<{ done: InternalThreadDoneEvent; create: ILLM['create'] }> {
  const modelClient: ILLM = {
    create: input.create,
    createNonStream: jest.fn(),
  };
  const thread = new AgentThread({
    threadId: 'main',
    title: 'Main',
    tracing: NOOP_AGENT_TRACING,
    logger: silentLogger,
    definition: {
      modelClient,
      modelName: TEST_MODEL_NAME,
      instruction: 'test',
      toolSets: [],
      modelProperties: { contextLength: input.contextLength },
    },
    context: input.context,
  });

  for await (const event of thread.execute({ signal: new AbortController().signal })) {
    if (event.type === InternalEventType.AGENT_DONE) {
      return { done: event, create: input.create };
    }
  }
  throw new Error('thread finished without a done event');
}

describe('context window fitting', () => {
  it('reserves configured output tokens inside the model context window', () => {
    expect(
      resolveInputTokenBudget({
        contextLength: 1000,
        reservedOutputTokens: 200,
      }),
    ).toBe(760);
  });

  it('counts image attachments without treating base64 as text tokens', () => {
    const image = `data:image/png;base64,${'A'.repeat(4000)}`;
    const tokens = estimateTokensForChatMessage({
      role: 'user',
      content: [
        { type: 'text', text: 'see this' },
        { type: 'image_url', image_url: { url: image } },
      ],
    });
    const textOnly = estimateTokensForChatMessage({
      role: 'user',
      content: [{ type: 'text', text: 'see this' }],
    });
    expect(tokens).toBeGreaterThan(textOnly);
    expect(tokens).toBeLessThan(image.length);
  });

  it('keeps a large encoded image inside a 128k window when dimensions are known', () => {
    const image = pngDataUrl({ width: 1024, height: 1024, padBytes: 4_196_671 });
    const fitted = fitLlmRequestToContextWindow({
      contextLength: 128_000,
      request: {
        stream: true,
        messages: [
          {
            role: 'user',
            content: [
              { type: 'text', text: 'describe this image' },
              { type: 'image_url', image_url: { url: image } },
            ],
          },
        ],
      },
    });
    expect(JSON.stringify(fitted.messages)).toContain('describe this image');
    expect(estimateTokensForChatMessage(fitted.messages[0] ?? { role: 'user', content: '' })).toBeLessThan(10_000);
  });

  it('counts replayed thinking blocks on assistant tool turns', () => {
    const thinking = 'reason '.repeat(400);
    const withoutThinking = estimateTokensForChatMessage({
      role: 'assistant',
      content: null,
      tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'lookup', arguments: '{}' } }],
    });
    const withThinking = estimateTokensForChatMessage({
      role: 'assistant',
      content: null,
      tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'lookup', arguments: '{}' } }],
      ...{ thinking_blocks: [{ type: 'thinking', thinking }] },
    });
    expect(withThinking).toBeGreaterThan(withoutThinking + 500);
  });

  it('rejects an output reservation that leaves no input budget', () => {
    expect(
      resolveInputTokenBudget({
        contextLength: 1000,
        reservedOutputTokens: 1000,
      }),
    ).toBe(0);
    expect(() =>
      fitLlmRequestToContextWindow({
        contextLength: 1000,
        request: {
          stream: true,
          max_completion_tokens: 1000,
          messages: [textMessage('user', 'hello')],
        },
      }),
    ).toThrow(/output token limit leaves no room/);
  });

  it('includes attachment tokens in persisted context estimates', () => {
    const usage = estimateTokensForContextMessages([
      {
        role: 'user',
        content: [{ type: 'image_url', image_url: { url: `data:image/png;base64,${'A'.repeat(800)}` } }],
      },
    ]);
    expect(usage.prompt_tokens).toBeGreaterThan(0);
  });

  it('drops older turns and keeps the latest user message', () => {
    const fitted = fitLlmRequestToContextWindow({
      contextLength: 400,
      request: {
        stream: true,
        messages: [
          textMessage('system', 'sys'),
          textMessage('user', 'old question '.repeat(80)),
          textMessage('assistant', 'old answer '.repeat(80)),
          textMessage('user', 'latest question'),
        ],
      },
    });

    const userTexts = fitted.messages.flatMap(message =>
      message.role === 'user' && typeof message.content === 'string' ? [message.content] : [],
    );
    expect(userTexts).toContain('latest question');
    expect(userTexts.some(text => text.includes('old question'))).toBe(false);
  });

  it('rejects a single user message that exceeds the context window', () => {
    expect(() =>
      fitLlmRequestToContextWindow({
        contextLength: 80,
        request: {
          stream: true,
          messages: [textMessage('user', 'x'.repeat(2000))],
        },
      }),
    ).toThrow(ContextWindowExceededError);
  });

  it('sends the latest user message after trimming older history', async () => {
    const create = jest.fn().mockImplementation(() => textReplyStream('ok'));
    const { done } = await runThread({
      contextLength: 3000,
      create,
      context: [
        { role: 'user', content: `old-${'a'.repeat(20000)}` },
        { role: 'assistant', content: `reply-${'b'.repeat(20000)}` },
        { role: 'user', content: 'latest user message' },
      ],
    });

    expect(done.status).toBe('done');
    expect(create).toHaveBeenCalledTimes(1);
    const request = create.mock.calls[0]?.[0];
    const serialized = JSON.stringify(request?.messages ?? []);
    expect(serialized).toContain('latest user message');
    expect(serialized).not.toContain('old-');
  });

  it('returns a clear error and does not call the model when the latest message is too large', async () => {
    const create = jest.fn().mockImplementation(() => textReplyStream('ok'));
    const { done } = await runThread({
      contextLength: 800,
      create,
      context: [{ role: 'user', content: 'z'.repeat(8000) }],
    });

    expect(done.status).toBe('error');
    if (done.status !== 'error') {
      throw new Error('expected an error completion');
    }
    expect(done.error).toMatch(/too large for the selected model's context window/);
    expect(create).not.toHaveBeenCalled();
  });
});
