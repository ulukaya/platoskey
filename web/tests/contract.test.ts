// Cross-language contract: the Python client (packages/platoskey/src/platoskey/hub.py)
// pushes and pulls a real key through the real API router over HTTP. Supabase and R2 are
// the in-memory fakes; the storage host is a second loopback server, so it is a
// different origin from the hub, as in production.
//
// Skipped when the repository's Python environment (../.venv) is not present.
import { execFile } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import type { IncomingMessage, Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { incomingObjectKey } from '../functions/api/v1/_lib/r2';
import { handleApi } from '../functions/api/v1/_lib/router';
import { FakeDb, fakeEnv, sha256, tinyWeights } from './helpers';

const python = fileURLToPath(new URL('../../.venv/bin/python', import.meta.url));
const cardPath = fileURLToPath(new URL('./fixtures/tiny-key.card.json', import.meta.url));
const run = promisify(execFile);

// The copyable quickstart on /new, read from the page source so the two cannot drift apart.
const newPage = readFileSync(new URL('../src/pages/New.tsx', import.meta.url), 'utf8');
const quickstart = (command: string) => new RegExp(`'platoskey (${command} [^']+)'`).exec(newPage)![1].split(' ');

/** Hugging Face's model API: 200 for a public model, 401 for one that does not exist. */
const huggingFace: typeof fetch = async (input) => {
  const model = /^https:\/\/huggingface\.co\/api\/models\/(.+)$/.exec(String(input))?.[1] ?? '';
  return /^[\w.-]+\/[\w.-]+$/.test(model) ? Response.json({ id: model }) : new Response('{"error":"Repository not found"}', { status: 401 });
};

const readBody = async (request: IncomingMessage) => {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(chunk as Buffer);
  return Buffer.concat(chunks);
};
const listen = (server: Server) => new Promise<string>((resolve) => {
  server.listen(0, '127.0.0.1', () => resolve(`http://127.0.0.1:${(server.address() as AddressInfo).port}`));
});

const CLIENT = `
import json, sys
from platoskey import hub
hub_url, card, cache, token = sys.argv[1:5]
hub.save_token(token, hub_url)
pushed = hub.push_key(card, hub_url=hub_url, name="contract-key") if sys.argv[5] == "push" else None
key = hub.pull_key("alice/contract-key", hub_url, cache)
print(json.dumps({"pushed": pushed, "verified": key.verified, "sha256_ok": key.sha256_ok,
                  "fixture_ok": key.fixture_check.ok, "card_id": key.card["id"], "path": key.path}))
`;

describe.skipIf(!existsSync(python))('Python client against the API', () => {
  const db = new FakeDb();
  const env = fakeEnv();
  const alice = db.addUser('alice', 1);
  const token = db.addToken(alice, ['push']);
  const storageRequests: Array<{ method: string; url: string; authorization: string | undefined }> = [];
  const scratch = mkdtempSync(join(tmpdir(), 'platoskey-contract-'));
  let hub: Server;
  let storage: Server;
  let hubUrl = '';
  let storageUrl = '';

  const client = (mode: 'push' | 'pull', cache: string) => run(python, ['-c', CLIENT, hubUrl, cardPath, join(scratch, cache), token, mode], {
    env: { ...process.env, PLATOSKEY_CONFIG_DIR: join(scratch, 'config'), NO_PROXY: '127.0.0.1', HTTP_PROXY: '', HTTPS_PROXY: '', http_proxy: '', https_proxy: '' },
  });

  beforeAll(async () => {
    // Storage: accepts the presigned PUT into the incoming bucket, serves the public bucket.
    storage = createServer(async (request, response) => {
      storageRequests.push({ method: request.method!, url: request.url!, authorization: request.headers.authorization });
      const path = new URL(request.url!, storageUrl).pathname;
      if (request.method === 'PUT' && path.startsWith('/r2/')) {
        const body = await readBody(request);
        const ok = request.headers['content-type'] === 'application/octet-stream' && Number(request.headers['content-length']) === body.byteLength;
        if (ok) env.INCOMING.objects.set(path.slice('/r2/'.length), { bytes: new Uint8Array(body) });
        response.writeHead(ok ? 200 : 403).end();
        return;
      }
      const object = env.PUBLIC.objects.get(path.slice(1));
      if (request.method === 'GET' && object) {
        response.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': object.bytes.byteLength }).end(Buffer.from(object.bytes));
        return;
      }
      response.writeHead(404).end();
    });
    storageUrl = await listen(storage);
    env.DOWNLOAD_ORIGIN = storageUrl;

    // Hub: the real router. Only the presigned URL's host is rewritten to the local storage server.
    hub = createServer(async (request, response) => {
      const body = await readBody(request);
      const apiResponse = await handleApi(
        new Request(hubUrl + request.url, {
          method: request.method,
          headers: request.headers as Record<string, string>,
          body: request.method === 'GET' || request.method === 'HEAD' ? undefined : body,
        }),
        env,
        { db, fetch: huggingFace },
      );
      let text = await apiResponse.text();
      if (request.method === 'POST' && request.url === '/api/v1/keys' && apiResponse.status === 201) {
        const payload = JSON.parse(text);
        expect(new URL(payload.upload.url).host).toBe('acct123.r2.cloudflarestorage.com');
        payload.upload.url = `${storageUrl}/r2/${incomingObjectKey(payload.id)}`;
        text = JSON.stringify(payload);
      }
      response.writeHead(apiResponse.status, { 'Content-Type': apiResponse.headers.get('content-type') ?? 'application/json' }).end(text);
    });
    hubUrl = await listen(hub);
  });

  afterAll(() => {
    hub?.close();
    storage?.close();
  });

  it('pushes a key in three steps and pulls it back verified', async () => {
    const { stdout } = await client('push', 'cache-a');
    const result = JSON.parse(stdout);

    expect(result.pushed).toMatchObject({ slug: 'alice/contract-key', state: 'published', artifact_sha256: sha256(tinyWeights) });
    expect(result).toMatchObject({ verified: true, sha256_ok: true, fixture_ok: true, card_id: 'tiny-fixture-key' });
    expect(readFileSync(result.path.replace('.card.json', '.safetensors'))).toEqual(Buffer.from(tinyWeights));

    // Server side: published, upload cleaned up, one pull counted, author shell text gone.
    expect(db.keys).toHaveLength(1);
    expect(db.keys[0]).toMatchObject({ state: 'published', name: 'contract-key', pulls: 1 });
    expect(env.INCOMING.objects.size).toBe(0);
    expect([...env.PUBLIC.objects.keys()]).toEqual([`sha256/${sha256(tinyWeights)}.safetensors`]);

    // The hub token went to the hub only.
    expect(storageRequests.map((request) => request.method)).toEqual(['PUT', 'GET']);
    expect(storageRequests.every((request) => request.authorization === undefined)).toBe(true);
  }, 60_000);

  it('refuses to cache a download that was tampered with after publication', async () => {
    const object = env.PUBLIC.objects.get(`sha256/${sha256(tinyWeights)}.safetensors`)!;
    object.bytes = object.bytes.slice();
    object.bytes[object.bytes.byteLength - 1] ^= 0xff;

    const failure = await client('pull', 'cache-b').then(() => null, (error: { stderr: string }) => error);
    expect(failure?.stderr).toMatch(/KeyVerificationError: SHA256 mismatch/);
    // The cache is <dir>/<hub origin hash>/<owner>/<name>/: nothing with content may be left anywhere under it.
    const cached = readdirSync(join(scratch, 'cache-b'), { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile());
    expect(cached).toEqual([]);
    expect(readdirSync(join(scratch, 'cache-a'), { recursive: true }).map(String).some((path) => path.endsWith('contract-key.safetensors'))).toBe(true);
  }, 60_000);

  // Astra finding 9: the quickstart used to fit with placeholder model ids, which the hub refuses.
  it('publishes with the exact fit and push commands the /new page tells people to copy', async () => {
    const work = join(scratch, 'quickstart');
    mkdirSync(work);
    const cli = (args: string[]) => run(python, ['-m', 'platoskey.cli', ...args], {
      cwd: work,
      env: { ...process.env, PLATOSKEY_CONFIG_DIR: join(scratch, 'config'), NO_PROXY: '127.0.0.1', HTTP_PROXY: '', HTTPS_PROXY: '', http_proxy: '', https_proxy: '' },
    });
    await run(python, ['-c', `
import numpy as np
rng = np.random.default_rng(0)
X = rng.standard_normal((200, 8))
np.save("donor.npy", X)
np.save("recipient.npy", X @ rng.standard_normal((8, 6)) + 0.01 * rng.standard_normal((200, 6)))
`], { cwd: work });

    await cli(quickstart('fit'));
    const pushed = JSON.parse((await cli([...quickstart('push'), '--hub', hubUrl])).stdout);
    expect(pushed).toMatchObject({ state: 'published', slug: 'alice/all-minilm-l6-v2-to-bge-base-en-v1.5-scaled_procrustes' });
    const row = db.keys.find((key) => key.name === 'all-minilm-l6-v2-to-bge-base-en-v1.5-scaled_procrustes');
    expect(row).toMatchObject({ state: 'published', hosted: true });
    expect(row?.card.donor.model_id).toBe('sentence-transformers/all-MiniLM-L6-v2');

    // The placeholder ids `fit` falls back to are exactly what the hub turns away.
    await cli(['fit', '--src', 'donor.npy', '--tgt', 'recipient.npy', '--out', 'bare-key']);
    const refused = await cli(['push', 'bare-key.card.json', '--hub', hubUrl]).then(() => null, (error: { stderr: string }) => error);
    expect(refused?.stderr).toMatch(/not a public Hugging Face model/);
  }, 120_000);
});
