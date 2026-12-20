import type { ChatCompletionMessageParam, ChatCompletionTool } from 'openai/resources/chat';
import type { LLMCreateParamsStreaming } from '../llm/ILLM';
import { estimateTokensForString, resolveMaxOutputTokens } from '../llm/usage';

/** Must match `SYSTEM_TAG_START` in contextUtils. Kept local to avoid an import cycle. */
const INTERNAL_SYSTEM_TAG_START = '<tfy-internal>';

/** Leave headroom because token counts are estimated, not tokenizer-exact. */
const INPUT_BUDGET_RATIO = 0.95;
const MESSAGE_OVERHEAD_TOKENS = 4;
const TOOL_OVERHEAD_TOKENS = 8;
/** Image tokens scale with decoded bytes, not the base64 character count. */
const IMAGE_BYTES_PER_TOKEN = 32;
const MIN_IMAGE_TOKENS = 256;

export const CONTEXT_OMISSION_NOTE =
  'Earlier conversation was omitted to fit the selected model context window. The latest user message is unchanged.';

export class ContextWindowExceededError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ContextWindowExceededError';
  }
}

export function resolveInputTokenBudget(input: {
  contextLength: number | undefined;
  reservedOutputTokens: number | undefined;
}): number | undefined {
  const contextLength = input.contextLength;
  if (contextLength === undefined || !Number.isFinite(contextLength) || contextLength <= 0) {
    return undefined;
  }
  const reservedOutput = input.reservedOutputTokens ?? 0;
  const rawBudget =
    reservedOutput > 0 && reservedOutput < contextLength ? contextLength - reservedOutput : contextLength;
  return Math.max(1, Math.floor(rawBudget * INPUT_BUDGET_RATIO));
}

export function estimateTokensForChatRequest(request: LLMCreateParamsStreaming): number {
  let total = 0;
  for (const message of request.messages) {
    total += estimateTokensForChatMessage(message);
  }
  total += estimateTokensForTools(request.tools);
  return total;
}

export function estimateTokensForTools(tools: readonly ChatCompletionTool[] | undefined): number {
  if (tools === undefined || tools.length === 0) {
    return 0;
  }
  let total = 0;
  for (const tool of tools) {
    total += estimateTokensForString(JSON.stringify(tool)) + TOOL_OVERHEAD_TOKENS;
  }
  return total;
}

export function estimateTokensForChatMessage(message: ChatCompletionMessageParam): number {
  let total = MESSAGE_OVERHEAD_TOKENS;
  if (message.role === 'user' || message.role === 'system' || message.role === 'developer') {
    total += estimateTokensForMessageContent(message.content);
    return total;
  }
  if (message.role === 'assistant') {
    total += estimateTokensForMessageContent(message.content);
    if (typeof message.refusal === 'string') {
      total += estimateTokensForString(message.refusal);
    }
    for (const toolCall of message.tool_calls ?? []) {
      if ('function' in toolCall) {
        total += estimateTokensForString(toolCall.function.name);
        total += estimateTokensForString(toolCall.function.arguments);
      }
    }
    return total;
  }
  total += estimateTokensForMessageContent(message.content);
  return total;
}

export function estimateTokensForMessageContent(content: unknown): number {
  if (content === undefined || content === null) {
    return 0;
  }
  if (typeof content === 'string') {
    return estimateTokensForString(content);
  }
  if (!Array.isArray(content)) {
    return estimateTokensForString(JSON.stringify(content));
  }
  let total = 0;
  for (const part of content) {
    total += estimateTokensForContentPart(part);
  }
  return total;
}

function estimateTokensForContentPart(part: unknown): number {
  if (typeof part !== 'object' || part === null || !('type' in part) || typeof part.type !== 'string') {
    return estimateTokensForString(JSON.stringify(part));
  }
  if (part.type === 'text' && 'text' in part && typeof part.text === 'string') {
    return estimateTokensForString(part.text);
  }
  if (part.type === 'refusal' && 'refusal' in part && typeof part.refusal === 'string') {
    return estimateTokensForString(part.refusal);
  }
  if (part.type === 'image_url' && 'image_url' in part && isUrlPart(part.image_url)) {
    return estimateTokensForImageUrl(part.image_url.url);
  }
  if (part.type === 'file' && 'file' in part && isFilePart(part.file)) {
    return estimateTokensForFilePart(part.file);
  }
  if (part.type === 'input_audio' && 'input_audio' in part && isAudioPart(part.input_audio)) {
    return Math.max(MIN_IMAGE_TOKENS, Math.ceil(decodedByteLength(part.input_audio.data) / 4));
  }
  return estimateTokensForString(JSON.stringify(part));
}

function isUrlPart(value: unknown): value is { url: string } {
  return typeof value === 'object' && value !== null && 'url' in value && typeof value.url === 'string';
}

function isFilePart(value: unknown): value is { file_data?: string; filename?: string; file_id?: string } {
  return typeof value === 'object' && value !== null;
}

function isAudioPart(value: unknown): value is { data: string } {
  return typeof value === 'object' && value !== null && 'data' in value && typeof value.data === 'string';
}

function estimateTokensForImageUrl(url: string): number {
  return Math.max(MIN_IMAGE_TOKENS, Math.ceil(decodedByteLength(url) / IMAGE_BYTES_PER_TOKEN));
}

function estimateTokensForFilePart(file: { file_data?: string; filename?: string; file_id?: string }): number {
  let total = 0;
  if (file.filename !== undefined) {
    total += estimateTokensForString(file.filename);
  }
  if (file.file_id !== undefined) {
    total += estimateTokensForString(file.file_id);
  }
  if (file.file_data === undefined) {
    return total;
  }
  const mime = mimeFromDataUrl(file.file_data);
  if (mime?.startsWith('image/')) {
    return total + estimateTokensForImageUrl(file.file_data);
  }
  if (mime?.startsWith('text/') || mime === 'application/json') {
    return total + estimateTokensForString(decodeDataUrlText(file.file_data));
  }
  return total + Math.max(MIN_IMAGE_TOKENS, Math.ceil(decodedByteLength(file.file_data) / 4));
}

function mimeFromDataUrl(value: string): string | undefined {
  const match = /^data:([^;,]+)/i.exec(value);
  return match?.[1]?.toLowerCase();
}

function decodedByteLength(value: string): number {
  const comma = value.indexOf(',');
  const payload = value.startsWith('data:') && comma >= 0 ? value.slice(comma + 1) : value;
  if (value.startsWith('data:') && value.includes(';base64,')) {
    return Math.floor((payload.length * 3) / 4);
  }
  return payload.length;
}

function decodeDataUrlText(value: string): string {
  const comma = value.indexOf(',');
  if (!value.startsWith('data:') || comma < 0) {
    return value;
  }
  const payload = value.slice(comma + 1);
  if (!value.includes(';base64,')) {
    return payload;
  }
  try {
    return Buffer.from(payload, 'base64').toString('utf8');
  } catch (error) {
    throw new Error('Failed to decode attachment text for context estimation', { cause: error });
  }
}

export function isRealUserChatMessage(message: ChatCompletionMessageParam): boolean {
  if (message.role !== 'user') {
    return false;
  }
  return !(typeof message.content === 'string' && message.content.startsWith(INTERNAL_SYSTEM_TAG_START));
}

/**
 * Drop oldest turns until the assembled request fits `inputBudget`.
 * The latest real user message, and every message after it, are kept.
 */
export function fitChatMessagesToBudget(input: {
  messages: ChatCompletionMessageParam[];
  tools: readonly ChatCompletionTool[] | undefined;
  inputBudget: number;
}): ChatCompletionMessageParam[] {
  const toolTokens = estimateTokensForTools(input.tools);
  const systemMessages = input.messages.filter(message => message.role === 'system' || message.role === 'developer');
  const conversation = input.messages.filter(message => message.role !== 'system' && message.role !== 'developer');
  const systemTokens = systemMessages.reduce((sum, message) => sum + estimateTokensForChatMessage(message), 0);

  if (systemTokens + toolTokens >= input.inputBudget) {
    throw new ContextWindowExceededError(
      `The system prompt and tools exceed the selected model's context window (about ${String(Math.ceil(systemTokens + toolTokens))} tokens; the model allows about ${String(input.inputBudget)} input tokens). Remove tools or shorten instructions and try again.`,
    );
  }

  const latestUserIndex = findLatestRealUserIndex(conversation);
  const latestUser = latestUserIndex >= 0 ? conversation[latestUserIndex] : undefined;
  if (latestUser !== undefined) {
    const latestUserTokens = estimateTokensForChatMessage(latestUser);
    if (latestUserTokens > input.inputBudget) {
      throw new ContextWindowExceededError(
        `This message is too large for the selected model's context window. It is about ${String(Math.ceil(latestUserTokens))} tokens and the model allows about ${String(input.inputBudget)} input tokens. Shorten the message or remove attachments and try again.`,
      );
    }
  }

  const segments = splitConversationSegments(conversation);
  const currentTurn = segments.at(-1) ?? [];
  const olderSegments = segments.slice(0, -1);
  const omission: ChatCompletionMessageParam = {
    role: 'user',
    content: `${INTERNAL_SYSTEM_TAG_START}${CONTEXT_OMISSION_NOTE}</tfy-internal>`,
  };
  const omissionTokens = estimateTokensForChatMessage(omission);

  const currentTokens = currentTurn.reduce((sum, message) => sum + estimateTokensForChatMessage(message), 0);
  if (systemTokens + toolTokens + currentTokens > input.inputBudget) {
    throw new ContextWindowExceededError(
      `This turn does not fit in the selected model's context window, even after removing earlier messages. Shorten the latest message or attachments and try again.`,
    );
  }

  const keptOlder: ChatCompletionMessageParam[][] = [];
  let keptOlderTokens = 0;
  for (let index = olderSegments.length - 1; index >= 0; index -= 1) {
    const segment = olderSegments[index];
    if (segment === undefined) {
      continue;
    }
    const segmentTokens = segment.reduce((sum, message) => sum + estimateTokensForChatMessage(message), 0);
    const nextTotal = systemTokens + toolTokens + currentTokens + keptOlderTokens + segmentTokens;
    if (nextTotal > input.inputBudget) {
      break;
    }
    keptOlder.unshift(segment);
    keptOlderTokens += segmentTokens;
  }

  // If any older turn was dropped, keep the omission note and shed the oldest kept turns until it fits.
  while (
    keptOlder.length < olderSegments.length &&
    keptOlder.length > 0 &&
    systemTokens + toolTokens + currentTokens + keptOlderTokens + omissionTokens > input.inputBudget
  ) {
    const removed = keptOlder.shift();
    if (removed === undefined) {
      break;
    }
    keptOlderTokens -= removed.reduce((sum, message) => sum + estimateTokensForChatMessage(message), 0);
  }

  const droppedOlder = keptOlder.length < olderSegments.length;
  const includeOmission =
    droppedOlder && systemTokens + toolTokens + currentTokens + keptOlderTokens + omissionTokens <= input.inputBudget;
  const fitted: ChatCompletionMessageParam[] = [...systemMessages];
  if (includeOmission) {
    fitted.push(omission);
  }
  for (const segment of keptOlder) {
    fitted.push(...segment);
  }
  fitted.push(...currentTurn);
  return fitted;
}

function findLatestRealUserIndex(messages: readonly ChatCompletionMessageParam[]): number {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message !== undefined && isRealUserChatMessage(message)) {
      return index;
    }
  }
  return -1;
}

function splitConversationSegments(messages: readonly ChatCompletionMessageParam[]): ChatCompletionMessageParam[][] {
  const segments: ChatCompletionMessageParam[][] = [];
  let current: ChatCompletionMessageParam[] = [];
  for (const message of messages) {
    if (isRealUserChatMessage(message) && current.length > 0) {
      segments.push(current);
      current = [];
    }
    current.push(message);
  }
  if (current.length > 0) {
    segments.push(current);
  }
  return segments;
}

export function fitLlmRequestToContextWindow(input: {
  request: LLMCreateParamsStreaming;
  contextLength: number | undefined;
}): LLMCreateParamsStreaming {
  const inputBudget = resolveInputTokenBudget({
    contextLength: input.contextLength,
    reservedOutputTokens: resolveMaxOutputTokens(input.request),
  });
  if (inputBudget === undefined) {
    return input.request;
  }
  if (estimateTokensForChatRequest(input.request) <= inputBudget) {
    return input.request;
  }
  return {
    ...input.request,
    messages: fitChatMessagesToBudget({
      messages: input.request.messages,
      tools: input.request.tools,
      inputBudget,
    }),
  };
}
