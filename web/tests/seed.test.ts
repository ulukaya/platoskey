// supabase/seed_from_registry.py against a stand-in for Supabase's REST API. The script is
// run as a real process, the way an operator runs it, on a one-card registry built from
// the test fixture key.
//
// Skipped when the repository's Python environment (../.venv) is not present.
import { execFile } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import type { IncomingMessage, Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { sha256, tinyCard, tinyWeights } from './helpers';

const python = fileURLToPath(new URL('../../.venv/bin/python', import.meta.url));
const script = fileURLToPath(new URL('../../supabase/seed_from_registry.py', import.meta.url));
const fixtureWeights = fileURLToPath(new URL('./fixtures/tiny-key.safetensors', import.meta.url));
const run = promisify(execFile);
const TINY_SHA = sha256(tinyWeights);

const readBody = async (request: IncomingMessage) => {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(chunk as Buffer);
  return Buffer.concat(chunks).toString();
};

describe.skipIf(!existsSync(python))('seed_from_registry.py', () => {
  const scratch = mkdtempSync(join(tmpdir(), 'platoskey-seed-'));
  // A directory name an operator could plausibly have, and one that must never reach a shell unquoted.
  const weightsDir = join(scratch, 'my weights; $(touch pwned) `touch pwned`');
  const index = join(scratch, 'index.json');
  let server: Server;
  let url = '';
  let calls: Array<{ method: string; path: string; body: any }>;
  let seedError: string | null;
  let served: Buffer | null;

  beforeAll(async () => {
    mkdirSync(weightsDir);
    copyFileSync(fixtureWeights, join(weightsDir, 'tiny-key.safetensors'));
    writeFileSync(index, JSON.stringify({ cards: [{ ...tinyCard(), card_path: 'cards/tiny-key.card.json', verification: {} }] }));
    server = createServer(async (request, response) => {
      const path = request.url!;
      if (path.startsWith('/sha256/')) {
        // The "download origin": claims the right size whatever it actually serves.
        if (!served) return void response.writeHead(404).end();
        return void response.writeHead(200, { 'Content-Length': served.byteLength }).end(served);
      }
      const text = await readBody(request);
      const body = text ? JSON.parse(text) : undefined;
      calls.push({ method: request.method!, path, body });
      const json = (status: number, payload: unknown) => response.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(payload));
      if (path.startsWith('/rest/v1/profiles')) return json(200, [{ id: 'owner-uuid', handle: 'platoskey', banned_at: null }]);
      if (path === '/rest/v1/rpc/seed_hosted_key') {
        if (seedError) return json(400, { code: 'P0001', message: seedError });
        return json(200, [{ key_id: 'key-uuid', key_state: body.p_publish ? 'published' : 'pending', outcome: 'created' }]);
      }
      return json(404, { message: `unexpected ${request.method} ${path}` });
    });
    url = await new Promise<string>((resolve) => {
      server.listen(0, '127.0.0.1', () => resolve(`http://127.0.0.1:${(server.address() as AddressInfo).port}`));
    });
  });
  afterAll(() => { server?.close(); });
  beforeEach(() => {
    calls = [];
    seedError = null;
    served = null;
  });

  // Nothing listens on port 1, so the object is "not downloadable" without touching the network.
  const seed = (extra: string[] = []) => run(python, [script, '--index', index, '--weights-dir', weightsDir, '--download-origin', 'https://127.0.0.1:1', ...extra], {
    env: { ...process.env, SUPABASE_URL: url, SUPABASE_SERVICE_ROLE_KEY: 'service-role-key', NO_PROXY: '127.0.0.1', HTTP_PROXY: '', HTTPS_PROXY: '', http_proxy: '', https_proxy: '' },
  }).then((result) => ({ code: 0, ...result }), (error: { code: number; stdout: string; stderr: string }) => error);

  // Astra finding 3.
  it('writes keys only through the breaker-checked function and never publishes an unverified object', async () => {
    const result = await seed();
    expect(result.code, result.stderr).toBe(0);
    const writes = calls.filter((call) => call.method !== 'GET');
    expect(writes.map((call) => call.path)).toEqual(['/rest/v1/rpc/seed_hosted_key']);
    expect(writes[0].body).toMatchObject({
      p_owner_id: 'owner-uuid', p_name: 'tiny-fixture-key', p_artifact_sha256: TINY_SHA, p_artifact_bytes: tinyWeights.byteLength,
      p_artifact_url: `https://127.0.0.1:1/sha256/${TINY_SHA}.safetensors`, p_publish: false,
    });
    expect(result.stdout).toContain('pending   platoskey/tiny-fixture-key (new)');
  });

  it('reports a key the global breaker refuses and exits non-zero', async () => {
    seedError = 'global_storage_full';
    const result = await seed();
    expect(result.code).toBe(1);
    expect(result.stderr).toContain('platoskey/tiny-fixture-key: refused, it would cross the 8 GiB global storage ceiling');
    expect(calls.filter((call) => call.method !== 'GET').map((call) => call.path)).toEqual(['/rest/v1/rpc/seed_hosted_key']);
  });

  it('treats an object as served only when its bytes have the SHA-256, not when its Content-Length fits', async () => {
    const check = async () => (await run(python, ['-c', `
import importlib.util, sys
spec = importlib.util.spec_from_file_location("seed", sys.argv[1])
seed = importlib.util.module_from_spec(spec); spec.loader.exec_module(seed)
print(seed.object_is_served(sys.argv[2], int(sys.argv[3]), sys.argv[4]))
`, script, `${url}/sha256/${TINY_SHA}.safetensors`, String(tinyWeights.byteLength), TINY_SHA], { env: { ...process.env, NO_PROXY: '127.0.0.1' } })).stdout.trim();

    served = Buffer.from(tinyWeights);
    expect(await check()).toBe('True');
    // Same length, same URL, same Content-Length, one flipped byte.
    served = Buffer.from(tinyWeights);
    served[served.byteLength - 1] ^= 0xff;
    expect(await check()).toBe('False');
    served = Buffer.concat([Buffer.from(tinyWeights), Buffer.from('PK')]);
    expect(await check()).toBe('False');
    served = null;
    expect(await check()).toBe('False');
  });

  // Astra finding 9.
  it('prints upload commands a shell reads back as exactly the intended arguments', async () => {
    const bucket = 'bucket name;$(touch pwned)';
    const result = await seed(['--public-bucket', bucket]);
    const command = result.stdout.split('\n').find((line) => line.trim().startsWith('npx '))!.trim();

    // Let a real shell parse the printed line, with a harmless program in place of npx.
    const echoed = await run('/bin/sh', ['-c', command.replace(/^npx /, `printf '%s\\n' `)], { cwd: scratch });
    expect(echoed.stdout.split('\n').slice(0, -1)).toEqual([
      'wrangler', 'r2', 'object', 'put', `${bucket}/sha256/${TINY_SHA}.safetensors`,
      '--file', join(weightsDir, 'tiny-key.safetensors'), '--content-type', 'application/octet-stream',
      '--content-disposition', 'attachment', '--cache-control', 'public, max-age=31536000, immutable', '--remote',
    ]);
    expect(existsSync(join(scratch, 'pwned'))).toBe(false);
    expect(readFileSync(join(weightsDir, 'tiny-key.safetensors')).byteLength).toBe(tinyWeights.byteLength);
  });
});
