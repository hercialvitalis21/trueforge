import { FailoverLLM, VercelAILLM } from '@truefoundry/trueforge-core/core';
import { createLogger } from 'winston';
import { migrateSqliteToLatest } from '../../../src/db/migrateSqlite';
import { createSqliteDb } from '../../../src/db/sqlite/client';
import { SqliteModelProviderStore } from '../../../src/db/sqlite/model-provider-store/SqliteModelProviderStore';
import { resolveTurnModel } from '../../../src/runtime/sessionResources';

const hybridPair = { primary: 'openai/primary', fallback: 'together/secondary' };

async function setup() {
  const db = createSqliteDb(':memory:');
  await migrateSqliteToLatest(db);
  const store = new SqliteModelProviderStore(db);
  await store.upsertProvider({
    tenant_id: 'default',
    name: 'openai',
    manifest: {
      type: 'openai',
      base_url: 'https://api.openai.com/v1',
      auth: { api_key: 'test' },
      models: [
        { name: 'primary', model_id: 'primary', properties: { context_length: 10000, max_output_tokens: 1000 } },
      ],
    },
  });
  await store.upsertProvider({
    tenant_id: 'default',
    name: 'together',
    manifest: {
      type: 'together',
      base_url: 'https://api.together.xyz/v1',
      auth: { api_key: 'test' },
      models: [
        { name: 'secondary', model_id: 'secondary', properties: { context_length: 20000, max_output_tokens: 1000 } },
      ],
    },
  });
  return {
    tenant_id: 'default',
    name: hybridPair.primary,
    store,
    logger: createLogger({ silent: true }),
    signal: new AbortController().signal,
    hybridPair,
  };
}

afterEach(() => jest.restoreAllMocks());

test('configured pair resolves to a failover client', async () => {
  const resolved = await resolveTurnModel(await setup());
  expect(resolved.modelClient).toBeInstanceOf(FailoverLLM);
  expect(resolved.providerType).toBe('openai');
});

test('disabled hybrid and unrelated models retain the original client', async () => {
  const input = await setup();
  expect((await resolveTurnModel({ ...input, hybridPair: undefined })).modelClient).toBeInstanceOf(VercelAILLM);
  expect((await resolveTurnModel({ ...input, name: hybridPair.fallback })).modelClient).toBeInstanceOf(VercelAILLM);
});

test('rejects an invalid same-provider pair', async () => {
  const input = await setup();
  await expect(
    resolveTurnModel({ ...input, hybridPair: { ...hybridPair, fallback: hybridPair.primary } }),
  ).rejects.toThrow('Hybrid pair requires');
});

test('resolved client switches to the secondary after a simulated DNS failure', async () => {
  const input = await setup();
  const error = Object.assign(new Error('DNS failure'), { code: 'ENOTFOUND' });
  const spy = jest.spyOn(VercelAILLM.prototype, 'create');
  spy.mockImplementationOnce(async function* () {
    await Promise.resolve();
    throw error;
  });
  spy.mockImplementationOnce(async function* () {
    await Promise.resolve();
    return {
      output: { role: 'assistant', content: 'fallback response', source: 'together/together/secondary' },
      usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 },
      finish_reason: 'stop',
    };
  });
  const resolved = await resolveTurnModel(input);
  await expect(
    resolved.modelClient.createNonStream({ messages: [{ role: 'user', content: 'hello' }] }),
  ).resolves.toMatchObject({ output: { content: 'fallback response' } });
  expect(spy).toHaveBeenCalledTimes(2);
});

test('structured output is not forwarded to an unverified fallback', async () => {
  const error = Object.assign(new Error('DNS failure'), { code: 'ENOTFOUND' });
  const spy = jest.spyOn(VercelAILLM.prototype, 'create').mockImplementationOnce(async function* () {
    await Promise.resolve();
    throw error;
  });
  const resolved = await resolveTurnModel(await setup());
  await expect(
    resolved.modelClient.createNonStream({
      messages: [{ role: 'user', content: 'hello' }],
      response_format: { type: 'json_object' },
    }),
  ).rejects.toBe(error);
  expect(spy).toHaveBeenCalledTimes(1);
});
