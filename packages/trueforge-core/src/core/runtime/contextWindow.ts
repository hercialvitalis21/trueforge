import type { ChatCompletionMessageParam, ChatCompletionTool } from 'openai/resources/chat';
import type { LLMCreateParamsStreaming } from '../llm/ILLM';
import { estimateTokensForString, resolveMaxOutputTokens } from '../llm/usage';
import { SYSTEM_TAG_END, SYSTEM_TAG_START } from './internalSystemTag';

/** Leave headroom because token counts are estimated, not tokenizer-exact. */
const INPUT_BUDGET_RATIO = 0.95;
const MESSAGE_OVERHEAD_TOKENS = 4;
const TOOL_OVERHEAD_TOKENS = 8;
const MIN_IMAGE_TOKENS = 85;
/** Used when an image payload does not expose dimensions. Conservative high-detail ceiling. */
const UNKNOWN_IMAGE_TOKENS = 3278;
const OPENAI_MAX_IMAGE_SIDE = 2048;
const OPENAI_SHORT_IMAGE_SIDE = 768;
const OPENAI_TILE_SIZE = 512;
const OPENAI_TILE_TOKENS = 170;
const ANTHROPIC_MAX_IMAGE_SIDE = 1568;
const ANTHROPIC_PIXELS_PER_TOKEN = 750;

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
  if (reservedOutput > 0 && reservedOutput >= contextLength) {
    return 0;
  }
  const rawBudget = reservedOutput > 0 ? contextLength - reservedOutput : contextLength;
  return Math.max(1, Math.floor(rawBudget * INPUT_BUDGET_RATIO));
}

export function estimateTokensForChatRequest(request: LLMCreateParamsStreaming): number {
  let total = 0;
  for (const message of request.messages) {
    total += estimateTokensForChatMessage(message);
  }
  total += estimateTokensForTools(request.tools);
  total += estimateTokensForResponseFormat(request.response_format);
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

export function estimateTokensForResponseFormat(responseFormat: unknown): number {
  if (responseFormat === undefined || responseFormat === null) {
    return 0;
  }
  return estimateTokensForString(JSON.stringify(responseFormat));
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
    total += estimateTokensForThinkingBlocks(Reflect.get(message, 'thinking_blocks'));
    return total;
  }
  total += estimateTokensForMessageContent(message.content);
  return total;
}

export function estimateTokensForThinkingBlocks(blocks: unknown): number {
  if (!Array.isArray(blocks)) {
    return 0;
  }
  let total = 0;
  for (const block of blocks) {
    if (typeof block !== 'object' || block === null) {
      continue;
    }
    if (Reflect.get(block, 'type') !== 'thinking') {
      continue;
    }
    const thinking: unknown = Reflect.get(block, 'thinking');
    if (typeof thinking === 'string') {
      total += estimateTokensForString(thinking);
    }
    const signature: unknown = Reflect.get(block, 'signature');
    if (typeof signature === 'string') {
      total += estimateTokensForString(signature);
    }
  }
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
    return estimateTokensForImageUrl({
      url: part.image_url.url,
      detail: imageDetail(part.image_url),
    });
  }
  if (part.type === 'file' && 'file' in part) {
    const file = readFilePart(part.file);
    if (file !== undefined) {
      return estimateTokensForFilePart(file);
    }
  }
  if (part.type === 'input_audio' && 'input_audio' in part && isAudioPart(part.input_audio)) {
    return Math.max(MIN_IMAGE_TOKENS, Math.ceil(decodedByteLength(part.input_audio.data) / 4));
  }
  return estimateTokensForString(JSON.stringify(part));
}

function isUrlPart(value: unknown): value is { url: string } {
  return typeof value === 'object' && value !== null && 'url' in value && typeof value.url === 'string';
}

function isAudioPart(value: unknown): value is { data: string } {
  return typeof value === 'object' && value !== null && 'data' in value && typeof value.data === 'string';
}

interface FilePartFields {
  file_data: string | undefined;
  filename: string | undefined;
  file_id: string | undefined;
}

function readOptionalString(value: object, key: string): string | undefined {
  const field: unknown = Reflect.get(value, key);
  return typeof field === 'string' ? field : undefined;
}

function readFilePart(value: unknown): FilePartFields | undefined {
  if (typeof value !== 'object' || value === null) {
    return undefined;
  }
  return {
    file_data: readOptionalString(value, 'file_data'),
    filename: readOptionalString(value, 'filename'),
    file_id: readOptionalString(value, 'file_id'),
  };
}

function imageDetail(value: unknown): 'low' | 'high' | undefined {
  if (typeof value !== 'object' || value === null) {
    return undefined;
  }
  const detail: unknown = Reflect.get(value, 'detail');
  if (detail === 'low' || detail === 'high') {
    return detail;
  }
  return undefined;
}

function estimateTokensForImageUrl(input: { url: string; detail: 'low' | 'high' | undefined }): number {
  if (input.detail === 'low') {
    return MIN_IMAGE_TOKENS;
  }
  const dimensions = readImageDimensions(input.url);
  if (dimensions === undefined) {
    return UNKNOWN_IMAGE_TOKENS;
  }
  return Math.max(MIN_IMAGE_TOKENS, estimateTokensForImageDimensions(dimensions));
}

function estimateTokensForImageDimensions(dimensions: { width: number; height: number }): number {
  return Math.max(estimateOpenAIImageTokens(dimensions), estimateAnthropicImageTokens(dimensions));
}

function estimateOpenAIImageTokens(dimensions: { width: number; height: number }): number {
  const fitted = fitImageSides({
    width: dimensions.width,
    height: dimensions.height,
    maxSide: OPENAI_MAX_IMAGE_SIDE,
  });
  const shortSide = Math.min(fitted.width, fitted.height);
  const scaled =
    shortSide > OPENAI_SHORT_IMAGE_SIDE
      ? fitImageSides({
          width: fitted.width,
          height: fitted.height,
          maxSide: Math.round((Math.max(fitted.width, fitted.height) * OPENAI_SHORT_IMAGE_SIDE) / shortSide),
        })
      : fitted;
  const tiles = Math.ceil(scaled.width / OPENAI_TILE_SIZE) * Math.ceil(scaled.height / OPENAI_TILE_SIZE);
  return MIN_IMAGE_TOKENS + OPENAI_TILE_TOKENS * tiles;
}

function estimateAnthropicImageTokens(dimensions: { width: number; height: number }): number {
  const fitted = fitImageSides({
    width: dimensions.width,
    height: dimensions.height,
    maxSide: ANTHROPIC_MAX_IMAGE_SIDE,
  });
  return Math.ceil((fitted.width * fitted.height) / ANTHROPIC_PIXELS_PER_TOKEN);
}

function fitImageSides(input: { width: number; height: number; maxSide: number }): { width: number; height: number } {
  const longest = Math.max(input.width, input.height);
  if (longest <= input.maxSide) {
    return { width: input.width, height: input.height };
  }
  const scale = input.maxSide / longest;
  return {
    width: Math.max(1, Math.round(input.width * scale)),
    height: Math.max(1, Math.round(input.height * scale)),
  };
}

function estimateTokensForFilePart(file: FilePartFields): number {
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
    return total + estimateTokensForImageUrl({ url: file.file_data, detail: undefined });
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

function decodeDataUrlBytes(value: string): Buffer | undefined {
  if (!value.startsWith('data:')) {
    return undefined;
  }
  const comma = value.indexOf(',');
  if (comma < 0) {
    return undefined;
  }
  const payload = value.slice(comma + 1);
  try {
    if (value.includes(';base64,')) {
      return Buffer.from(payload, 'base64');
    }
    return Buffer.from(payload, 'utf8');
  } catch (error) {
    throw new Error('Failed to decode attachment bytes for context estimation', { cause: error });
  }
}

function readImageDimensions(url: string): { width: number; height: number } | undefined {
  const bytes = decodeDataUrlBytes(url);
  if (bytes === undefined) {
    return undefined;
  }
  const dimensions =
    readPngDimensions(bytes) ?? readGifDimensions(bytes) ?? readJpegDimensions(bytes) ?? readWebpDimensions(bytes);
  if (dimensions === undefined || dimensions.width <= 0 || dimensions.height <= 0) {
    return undefined;
  }
  return dimensions;
}

function readPngDimensions(bytes: Buffer): { width: number; height: number } | undefined {
  if (bytes.length < 24) {
    return undefined;
  }
  if (bytes[0] !== 0x89 || bytes[1] !== 0x50 || bytes[2] !== 0x4e || bytes[3] !== 0x47) {
    return undefined;
  }
  return { width: bytes.readUInt32BE(16), height: bytes.readUInt32BE(20) };
}

function readGifDimensions(bytes: Buffer): { width: number; height: number } | undefined {
  if (bytes.length < 10 || bytes.toString('ascii', 0, 3) !== 'GIF') {
    return undefined;
  }
  return { width: bytes.readUInt16LE(6), height: bytes.readUInt16LE(8) };
}

function readJpegDimensions(bytes: Buffer): { width: number; height: number } | undefined {
  if (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) {
    return undefined;
  }
  let offset = 2;
  while (offset + 8 < bytes.length) {
    if (bytes[offset] !== 0xff) {
      offset += 1;
      continue;
    }
    const marker = bytes[offset + 1];
    if (marker === undefined) {
      return undefined;
    }
    if (marker === 0xd8 || marker === 0xd9 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
      offset += 2;
      continue;
    }
    if (offset + 3 >= bytes.length) {
      return undefined;
    }
    const length = bytes.readUInt16BE(offset + 2);
    if (length < 2) {
      return undefined;
    }
    const isStartOfFrame = marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc;
    if (isStartOfFrame) {
      if (offset + 8 >= bytes.length) {
        return undefined;
      }
      return { height: bytes.readUInt16BE(offset + 5), width: bytes.readUInt16BE(offset + 7) };
    }
    offset += 2 + length;
  }
  return undefined;
}

function readWebpDimensions(bytes: Buffer): { width: number; height: number } | undefined {
  if (bytes.length < 30 || bytes.toString('ascii', 0, 4) !== 'RIFF' || bytes.toString('ascii', 8, 12) !== 'WEBP') {
    return undefined;
  }
  const chunk = bytes.toString('ascii', 12, 16);
  if (chunk === 'VP8X' && bytes.length >= 30) {
    const width = 1 + (bytes[24] ?? 0) + ((bytes[25] ?? 0) << 8) + ((bytes[26] ?? 0) << 16);
    const height = 1 + (bytes[27] ?? 0) + ((bytes[28] ?? 0) << 8) + ((bytes[29] ?? 0) << 16);
    return { width, height };
  }
  if (chunk === 'VP8 ' && bytes.length >= 30) {
    const width = ((bytes[27] ?? 0) << 8) | (bytes[26] ?? 0);
    const height = ((bytes[29] ?? 0) << 8) | (bytes[28] ?? 0);
    return { width: width & 0x3fff, height: height & 0x3fff };
  }
  if (chunk === 'VP8L' && bytes.length >= 25) {
    const bits = (bytes[21] ?? 0) | ((bytes[22] ?? 0) << 8) | ((bytes[23] ?? 0) << 16) | ((bytes[24] ?? 0) << 24);
    return { width: (bits & 0x3fff) + 1, height: ((bits >> 14) & 0x3fff) + 1 };
  }
  return undefined;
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
  return !(typeof message.content === 'string' && message.content.startsWith(SYSTEM_TAG_START));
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
    content: `${SYSTEM_TAG_START}${CONTEXT_OMISSION_NOTE}${SYSTEM_TAG_END}`,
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
  if (inputBudget <= 0) {
    throw new ContextWindowExceededError(
      `The configured output token limit leaves no room in the selected model's context window. Lower the output limit and try again.`,
    );
  }
  if (estimateTokensForChatRequest(input.request) <= inputBudget) {
    return input.request;
  }
  const responseFormatTokens = estimateTokensForResponseFormat(input.request.response_format);
  const messageBudget = inputBudget - responseFormatTokens;
  if (messageBudget <= 0) {
    throw new ContextWindowExceededError(
      `The response format exceeds the selected model's context window. Shorten the response format and try again.`,
    );
  }
  return {
    ...input.request,
    messages: fitChatMessagesToBudget({
      messages: input.request.messages,
      tools: input.request.tools,
      inputBudget: messageBudget,
    }),
  };
}
