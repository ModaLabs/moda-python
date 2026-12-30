/**
 * Writes the vectors in this directory from the Node SDK's own code:
 *
 *   bun generate.ts <moda-node checkout>
 *
 * Inputs live here; every expected value comes from Node. Large inputs are
 * written as {"$repeat": [text, count]} or {"$many": [count, template]}, where
 * "#" in the template is the index, and expanded by both sides.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

const checkout = resolve(process.argv[2] ?? '');
const { canonicalJson, createTurnSnapshots, toolSchemaHash } = await import(`${checkout}/src/turn-snapshot.ts`);
const sha256 = (data: string | Uint8Array) => createHash('sha256').update(data).digest('hex');
const save = (name: string, value: unknown) => writeFileSync(new URL(name, import.meta.url), `${JSON.stringify(value, null, 1)}\n`);

function expand(value: any): any {
  if (Array.isArray(value)) return value.map(expand);
  if (!value || typeof value !== 'object') return value;
  if (value.$repeat) return value.$repeat[0].repeat(value.$repeat[1]);
  if (value.$many) {
    const [count, template] = value.$many;
    const items = Array.from({ length: count }, (_, i) => JSON.parse(JSON.stringify(expand(template)).replaceAll('#', String(i))));
    return items.every((item) => item && item.$key) ? Object.fromEntries(items.map((item) => [item.$key, item.$value])) : items;
  }
  return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, expand(v)]));
}

// JSON text in, so that both languages start from the same bytes.
const texts: Record<string, string> = {
  empty_object: '{}', empty_array: '[]', null: 'null', true: 'true', false: 'false', empty_string: '""',
  key_order: '{"b":1,"a":2,"B":3,"10":4,"9":5,"":6,"_":7,"aa":8}',
  nested: '{"z":[{"y":{"x":[1,[2,[3]]],"a":null}},[],{}],"a":{"b":{"c":{"d":"e"}}}}',
  duplicate_key: '{"a":1,"a":2}',
  key_order_utf16: '{"\\ufb01":1,"\\ud83d\\ude00":2,"\\ue000":3,"\\u00e9":4,"z":5,"e\\u0301":6}',
  unicode: '"caf\\u00e9 \\u65e5\\u672c\\u8a9e \\ud83d\\ude00 \\u2028\\u2029 \\u007f\\u0080 \\ufeff"',
  escapes: '"\\u0000\\u0001\\b\\t\\n\\u000b\\f\\r\\u001f \\" \\\\ \\/ <>&"',
  lone_surrogates: '["\\ud800","\\udc00","a\\ud83dz","\\udc00\\ud800",{"\\ud83d":1}]',
  integers: '[0,-0,1,-1,42,9007199254740991,9007199254740992,9007199254740993,-9007199254740993,9223372036854775807,18446744073709551615,100000000000000000000,1000000000000000000000,123456789012345678901234567890]',
  floats: '[0.0,-0.0,1.0,1.5,-2.50,0.1,0.30000000000000004,3.141592653589793,1e0,1e2,1E+2,100.0,123456.789,0.000001,0.0000001,0.00001234,1.5e-7,1e-5,1e16,1e20,123456789012345680000.0,1e21,1.2e21,1e22,1.7976931348623157e308,5e-324,2.2250738585072014e-308,4.35,0.1e-6,1e400,-1e400]',
  exponents: `[${Array.from({ length: 60 }, (_, i) => `1.25e${i - 30}`).join(',')}]`,
  schema: '{"type":"object","required":["repo","pr"],"properties":{"repo":{"type":"string","description":"owner/name — e.g. “a/b”"},"pr":{"type":"integer","minimum":1,"maximum":9223372036854775807},"t":{"type":"number","multipleOf":0.010,"default":1.0}},"additionalProperties":false}',
  depth_200: `${'['.repeat(200)}${']'.repeat(200)}`,
};
save('canonical.json', Object.entries(texts).map(([name, json]) => {
  const canonical = canonicalJson(JSON.parse(json));
  return { name, json, canonical, sha256: sha256(canonical) };
}));

const tools = [
  { description: 'Get weather', schema: { type: 'object', properties: { city: { type: 'string' }, days: { type: 'number', default: 1.5 } }, required: ['city'] } },
  { description: undefined, schema: { type: 'object' } },
  { description: '', schema: {} },
  { description: 'No schema', schema: undefined },
  { description: 'Null schema', schema: null },
  { description: 42, schema: { type: 'object' } },
  { description: 'Búsqueda 日本語 😀 "quoted"\n', schema: { '\u{1f600}': 1, '\ufb01': 1e-7, é: { enum: ['ü', null, 1, 1.25, true] } } },
  { description: 'Boolean schema', schema: true },
];
save('tool-hashes.json', await Promise.all(tools.map(async (t) => ({
  ...(t.description === undefined ? {} : { description: t.description }), ...(t.schema === undefined ? {} : { schema: t.schema }),
  hash: await toolSchemaHash(t.description, t.schema),
}))));

const schema = { type: 'object', properties: { q: { type: 'string' } } };
const manyTools = (count: number, pad: number) => ({ $many: [count, { $key: `tool_${'n'.repeat(pad)}_#`, $value: { description: 'd#', inputSchema: { type: 'object' } } }] });
const scenarios: Record<string, any> = {
  minimal: {},
  code_review: {
    harness: 'code-review', commit: '3e972a5f0c1d2b3a4958677685940a1b2c3d4e5f', turnId: 'run-1', conversationId: 'pr-42',
    tools: { read_file: { description: 'Read a file', inputSchema: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } } },
    state: { review: { repo: 'acme/web', pr: 42, baseSha: 'a'.repeat(40), headSha: 'b'.repeat(40) } },
  },
  ids_and_continuation: { continuation: true, traceId: '0af7651916cd43dd8448eb211c80319c', spanId: 'b7ad6b7169203331', state: {} },
  recall_scores: { recall: { query: 'goals', ids: ['mem_1', 'mem_2'], scores: [0.82, 1] } },
  tool_lists: {
    tools: { weather: { description: 'Get weather', inputSchema: schema } },
    toolLists: [
      ['mcp', 'linkedin', [{ name: 'Search_Posts', description: 'Search posts', inputSchema: schema }, { name: 'weather', description: 'dup of a direct tool' }]],
      ['composio', 'gmail', [{ slug: 'GMAIL_SEND', name: 'Send Email', input_parameters: { type: 'object' } }, { slug: '', name: 'Fallback', parameters: schema }, { description: 'no name' }, null, 'x']],
      ['mcp', 'snake', [{ name: 'Snake', input_schema: schema }, { name: 'Search_Posts' }, { name: 'Null', inputSchema: null, parameters: schema }]],
    ],
  },
  state_inline_and_files: {
    stateArtifactKeys: ['page'],
    state: {
      plan: 'trial', ratio: 0.1, tiny: 1e-7, big: 1e21, list: [1, 2.5, null, true], page: { text: 'hi' },
      at_limit: { $repeat: ['y', 8190] }, over_limit: { $repeat: ['y', 8191] }, wide: { $repeat: ['é', 4096] }, wide_inline: { $repeat: ['é', 4095] },
    },
  },
  memory_dropped: { recall: { query: 'q', ids: { $many: [8000, 'mem_#'] }, scores: { $many: [8000, 0.5] } }, state: { plan: 'trial' } },
  state_moved: { state: { $many: [12, { $key: 'field_#', $value: { $repeat: ['s#', 3500] } }], }, },
  tools_shortened: { tools: manyTools(1500, 40), recall: { query: 'q', ids: ['m'], scores: [1] }, state: { a: { $repeat: ['a', 7000] }, b: { $repeat: ['b', 6000] }, small: 1 } },
  tools_over_count: { tools: manyTools(2100, 0) },
  tool_lists_shortened: { toolLists: { $many: [900, ['mcp', `server_${'s'.repeat(60)}_#`, [{ name: 'shared' }]]] } },
};

const out = [];
for (const [name, compact] of Object.entries(scenarios)) {
  const input = expand(compact);
  const files: Record<string, number> = {};
  const bodies: string[] = [];
  const errors: string[] = [];
  const snapshots = createTurnSnapshots({
    apiKey: 'k', endpoint: 'https://ingest.example', harness: input.harness ?? 'agent', commit: input.commit, stateArtifactKeys: input.stateArtifactKeys,
    onError: (error: Error) => errors.push(error.message),
    fetch: (async (url: string, init: any) => {
      const path = new URL(url).pathname;
      if (path === '/v1/turn-snapshots') bodies.push(init.body);
      else {
        if (sha256(init.body) !== path.split('/').pop()) throw new Error('hash mismatch');
        files[path.split('/').pop()!] = init.body.byteLength;
      }
      return Response.json({});
    }) as any,
  });
  for (const [provider, list, items] of input.toolLists ?? []) snapshots.recordToolList(provider, list, items);
  if (input.recall) snapshots.recordRecall(input.recall);
  await snapshots.capture({
    ctx: { requestId: input.turnId ?? 'turn', continuation: input.continuation, tools: input.tools }, conversationId: input.conversationId ?? 'conversation',
    state: input.state, traceId: input.traceId, spanId: input.spanId,
  });
  if (errors.length || bodies.length !== 1) throw new Error(`${name}: ${errors.join('; ')}`);
  const body = JSON.parse(bodies[0]);
  body.occurredAt = '2026-01-01T00:00:00.000Z';
  const text = canonicalJson(body);
  // Long bodies are compared by hash, with the parts that explain a mismatch.
  const summary = { tools: body.tools.length, toolLists: body.toolLists.length, state: body.state ? Object.keys(body.state).sort() : null, truncated: body.state?.$truncated ?? null };
  out.push({ name, input: compact, bytes: Buffer.byteLength(bodies[0]), sha256: sha256(text), summary, ...(text.length < 4000 ? { body } : {}), fileCount: Object.keys(files).length, filesSha256: sha256(canonicalJson(files)) });
}
save('snapshots.json', out);
const commit = execFileSync('git', ['-C', checkout, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
writeFileSync(new URL('SOURCE', import.meta.url), `repository: ModaLabs/moda-node\npath: src/turn-snapshot.ts\ncommit: ${commit}\n`);
