/**
 * Writes vectors.json: what the Node SDK (`moda-ai/state`) does with each input,
 * so test_vectors.py can check that this SDK drops and keeps the same data.
 *
 *   MODA_NODE_DIR=../../../moda-node bun tests/state_writes/generate_vectors.ts
 *
 * `{"$repeat": [text, n]}` stands for `text` n times, and `{"$nest": [n, value]}` for `value` inside n objects.
 */
import { writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const sdk = resolve(process.env.MODA_NODE_DIR ?? '../../../moda-node');
const { createStateWriter, redactSecrets } = await import(join(sdk, 'src/state-writes.ts'));

type Json = any;
function expand(v: Json): Json {
  if (Array.isArray(v)) return v.map(expand);
  if (v === null || typeof v !== 'object') return v;
  if ('$repeat' in v) return v.$repeat[0].repeat(v.$repeat[1]);
  if ('$nest' in v) { let out = expand(v.$nest[1]); for (let i = 0; i < v.$nest[0]; i++) out = { child: out }; return out; }
  // Defined, not assigned, so `__proto__` stays a plain key.
  const out = {};
  for (const [k, c] of Object.entries(v)) Object.defineProperty(out, k, { value: expand(c), enumerable: true, configurable: true, writable: true });
  return out;
}

async function run(writes: Json[], options: Json = {}) {
  const requests: Array<{ url: string; writes: Json[] }> = [];
  const errors: string[] = [];
  const { dropKeys, ...rest } = options;
  const writer = createStateWriter({
    apiKey: 'test-key', endpoint: 'https://ingest.example/v1/traces', flushDelayMs: 60_000, ...rest,
    ...(dropKeys === undefined ? {} : { dropKeys: dropKeys === false ? false : new RegExp(dropKeys) }),
    onError: (e: Error) => { errors.push(e.message); },
    fetch: async (url: URL, init: RequestInit) => {
      requests.push({ url: String(url), writes: JSON.parse(String(init.body)).writes });
      return Response.json({ accepted: 1, rejected: [] }, { status: 202 });
    },
  });
  for (const write of writes) writer.recordStateWrite(write);
  await writer.flush();
  return { requests, errors };
}

const fieldNames = [
  'token', 'accessToken', 'access_token', 'TOKEN', 'max_tokens', 'tokenizer', 'secret', 'clientSecret', 'client-secret', 'secretary',
  'password', 'passwd', 'passw', 'passphrase', 'user_password_hash', 'apiKey', 'api_key', 'api-key', 'API_KEY', 'api key', 'apikeys',
  'authorization', 'Authorization', 'author', 'auth', 'authorized', 'cookie', 'Set-Cookie', 'cookies', 'refresh', 'refreshed_at', 'refreshRate',
  'accessKey', 'access_key_id', 'access key', 'privateKey', 'private-key', 'private', 'code_verifier', 'codeVerifier', 'codeverifier',
  'sessionKey', 'session_key', 'session-key', 'session', 'sessionId', 'credential', 'credentials', 'awsCredentialsFile', 'key', 'keys', 'id',
  'text', 'name', 'monkey', 'bearer', 'jwt', 'pin', 'ssn', '', ' ', '__proto__', 'constructor', 'töken', 'ſecret', 'coo\u212Aie', 'to\nken', 'x\ntoken\ny', '密码', '0', '-1',
];

const base = { writeId: 'w-1', store: 'memories', op: 'upsert', key: 'm1', at: '2026-11-13T10:00:00.000Z' };
const secrets = JSON.parse('{"plan":"pro","apiKey":"k","nested":[{"access_token":"t","name":"x"},[{"cookie":"c"}]],"stripe":{"client_secret":"s"},"__proto__":{"saved":1,"password":"p"}}');
const overhead = JSON.stringify([{ text: '' }, null, null]).length;
const writeCases: Array<{ name: string; write: Json; options?: Json }> = [
  { name: 'upsert', write: { ...base, value: { text: 'likes tea' }, userId: 'u1', conversationId: 'c1', traceId: 't1' } },
  { name: 'create', write: { ...base, op: 'create', value: { text: 'likes tea' } } },
  { name: 'update with fields and before', write: { ...base, op: 'update', fields: { a: 1 }, before: { a: 0, b: 2 } } },
  { name: 'update with a value', write: { ...base, op: 'update', value: { a: 1 } } },
  { name: 'delete keeps only before', write: { ...base, op: 'delete', value: { a: 1 }, fields: { a: 1 }, before: { a: 0, token: 't' } } },
  { name: 'text value', write: { ...base, value: '# Me' } },
  { name: 'null value is stored', write: { ...base, value: null } },
  { name: 'omitted value stays omitted', write: { ...base } },
  { name: 'array value', write: { ...base, value: [1, 'a', null, { secret: 1, ok: [true] }] } },
  { name: 'numbers', write: { ...base, value: [0, -1, 1.5, 9007199254740991, 1e-7, 1e21] } },
  { name: 'text beyond ASCII', write: { ...base, key: 'é/😀', value: { text: 'é 😀 \u2028 "\\ \n\t\u0001\u007f', '名': '値' } } },
  { name: 'lone surrogate', write: { ...base, value: { text: 'a\ud800b' } } },
  { name: 'secrets in value', write: { ...base, value: secrets } },
  { name: 'secrets in fields and before', write: { ...base, op: 'update', fields: secrets, before: secrets } },
  { name: 'secrets kept on request', write: { ...base, value: secrets }, options: { dropKeys: false } },
  { name: 'own pattern replaces the default', write: { ...base, value: { ssn: 1, token: 2, SSN: 3 } }, options: { dropKeys: 'ssn' } },
  { name: 'secret as text is not a field name', write: { ...base, value: { note: 'password: hunter2', list: ['token'] } } },
  { name: 'secret-named store and key are kept', write: { ...base, store: 'tokens', key: 'api_key', value: { a: 1 } } },
  { name: 'store allowed', write: { ...base, value: 1 }, options: { stores: ['memories'] } },
  { name: 'store not allowed', write: { ...base, value: 1 }, options: { stores: ['memorie', 'files'] } },
  { name: 'no store allowed', write: { ...base, value: 1 }, options: { stores: [] } },
  { name: 'deepest value', write: { ...base, value: { $nest: [32, { a: 1 }] } } },
  { name: 'too deep', write: { ...base, value: { $nest: [33, { a: 1 }] } } },
  { name: 'too deep, inside a dropped field', write: { ...base, value: { secret: { $nest: [40, 1] }, ok: 1 } } },
  { name: 'value at the size limit', write: { ...base, value: { text: { $repeat: ['x', 65536 - overhead] } } } },
  { name: 'value one byte over the limit', write: { ...base, value: { text: { $repeat: ['x', 65536 - overhead + 1] } } } },
  { name: 'size counts UTF-8 bytes, over', write: { ...base, value: { text: { $repeat: ['é', 32768] } } } },
  { name: 'size counts UTF-8 bytes, under', write: { ...base, value: { text: { $repeat: ['é', 32700] } } } },
  { name: 'size counts escapes', write: { ...base, value: { text: { $repeat: ['\n', 40000] } } } },
  { name: 'size counts value, fields and before together', write: { ...base, op: 'update', fields: { a: { $repeat: ['x', 33000] } }, before: { a: { $repeat: ['x', 33000] } } } },
  { name: 'size ignores dropped fields', write: { ...base, value: { secret: { $repeat: ['x', 70000] }, ok: 1 } } },
  { name: 'own size limit', write: { ...base, value: { text: 'more than twenty bytes' } }, options: { maxValueBytes: 20 } },
  { name: 'own size limit cannot be raised', write: { ...base, value: { text: { $repeat: ['x', 70000] } } }, options: { maxValueBytes: 1e6 } },
  { name: 'key too large for a request', write: { ...base, key: { $repeat: ['x', 480 * 1024] }, value: 1 } },
  { name: 'missing store', write: { ...base, store: undefined, value: 1 } },
  { name: 'empty store', write: { ...base, store: '', value: 1 } },
  { name: 'store that is not text', write: { ...base, store: 5, value: 1 } },
  { name: 'missing key', write: { ...base, key: undefined, value: 1 } },
  { name: 'empty key', write: { ...base, key: '', value: 1 } },
  { name: 'key that is not text', write: { ...base, key: 5, value: 1 } },
  { name: 'missing op', write: { ...base, op: undefined, value: 1 } },
  { name: 'unknown op', write: { ...base, op: 'merge', value: 1 } },
  { name: 'refused by the server, not by the SDK: store name', write: { ...base, store: 'a b', value: 1 } },
  { name: 'refused by the server, not by the SDK: reserved key', write: { ...base, key: '*', value: 1 } },
  { name: 'refused by the server, not by the SDK: write ID', write: { ...base, writeId: 'has space', value: 1 } },
  { name: 'refused by the server, not by the SDK: empty write ID', write: { ...base, writeId: '', value: 1 } },
];

const times: Json[] = [
  '2026-11-13T10:00:00Z', '2026-11-13T10:00:00.1Z', '2026-11-13T10:00:00.123456789Z', '2026-11-13T10:00:00.9999Z', '2026-11-13T10:00Z',
  '2026-11-13T10:00:00+05:30', '2026-11-13T10:00:00-08:00', '2026-11-13', 1794564000000, 1794564000123.9, 'yesterday', '', '2026-13-01T00:00:00Z', '2026-11-13T25:00:00Z',
];

const endpoints = [
  'https://ingest.example', 'https://ingest.example/', 'https://ingest.example/v1/traces', 'https://ingest.example/v1/traces/', 'https://ingest.example/v1/state-writes',
  'https://ingest.example:8443/v1/traces', 'https://ingest.example/v1/traces?a=1', ' https://ingest.example/v1/traces ', 'HTTPS://ingest.example/v1/traces',
  'http://localhost:4318/v1/traces', 'http://127.0.0.1:4318', 'http://[::1]:4318', 'http://ingest.example', 'http://localhost.example', 'grpc://ingest.example:4317',
  'ingest.example:4317', 'ftp://ingest.example', 'not a url',
];

const batches: Json[] = [];
for (const [count, maxBatch] of [[5, 2], [101, 100], [101, undefined], [3, 0], [3, -5], [5, 2.9], [1001, 10000], [101, 'NaN'], [101, 'Infinity']] as Array<[number, any]>) {
  const options = maxBatch === undefined ? {} : { maxBatch: Number(maxBatch) };
  const { requests } = await run(Array.from({ length: count }, (_, i) => ({ ...base, writeId: `w-${i}`, value: i })), options);
  batches.push({ count, ...(maxBatch === undefined ? {} : { maxBatch }), sizes: requests.map((r) => r.writes.length), sequences: requests.flatMap((r) => r.writes.map((w) => w.sequence)).every((n, i) => n === i) });
}

const out = {
  fieldNames: fieldNames.map((name) => [name, Object.keys(redactSecrets(Object.defineProperty({}, name, { value: 1, enumerable: true })) as object).length === 1]),
  writes: await Promise.all(writeCases.map(async (c) => {
    const { requests, errors } = await run([expand(c.write)], c.options);
    const sent = requests[0]?.writes[0] ?? null;
    // A long result is its input: say so, instead of repeating it here.
    const kept = sent && JSON.stringify(sent).length > 2000 ? 'input' : sent;
    if (kept === 'input') {
      const { sequence, ...rest } = sent;
      if (!Bun.deepEquals(rest, expand(c.write))) throw new Error(`${c.name}: the long result differs from the input`);
    }
    return { ...c, sent: kept, reported: errors.length > 0 };
  })),
  times: await Promise.all(times.map(async (at) => [at, (await run([{ ...base, value: 1, at }])).requests[0]?.writes[0].at ?? null])),
  endpoints: await Promise.all(endpoints.map(async (endpoint) => [endpoint, (await run([{ ...base, value: 1 }], { endpoint })).requests[0]?.url ?? null])),
  batches,
};
writeFileSync(join(import.meta.dir, 'vectors.json'), `${JSON.stringify(out, null, 1)}\n`);
console.log(`${out.writes.length} writes, ${out.fieldNames.length} field names, ${out.times.length} times, ${out.endpoints.length} endpoints`);
