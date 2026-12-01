import { HANDLE_RE, isClosedApi, SHA256_RE, TRACKS } from '../../../../shared/card';
import type { KeyCard, Track } from '../../../../shared/card';
import { authenticate, requireScope } from '../_lib/auth';
import type { Ctx } from '../_lib/context';
import { modelExistsOnHf, parseHfUrl, resolveHfFile } from '../_lib/hf';
import { HttpError, json, readJsonObject } from '../_lib/http';
import {
  ATTEST_ABS_TOLERANCE, ATTEST_REL_TOLERANCE, MAX_FILE_BYTES, MAX_HEADER_BYTES, MIN_GITHUB_ACCOUNT_AGE_DAYS,
  RESERVATION_TTL_SECONDS,
} from '../_lib/limits';
import { incomingObjectKey, presignIncomingPut, publicObjectKey, publicObjectUrl } from '../_lib/r2';
import { SafetensorsError, validateSafetensors } from '../_lib/safetensors';
import type { PublishedKey } from '../_lib/supabase';
import { isFiniteNumber, isInt, isObj, shortText, validateCard, validateName } from '../_lib/validate';

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const DAY_MS = 24 * 60 * 60 * 1000;

function bestBaseline(card: KeyCard): { name: string; value: number } | null {
  let best: { name: string; value: number } | null = null;
  for (const [name, value] of Object.entries(card.evaluation.baselines ?? {})) {
    if (typeof value === 'number' && (!best || value > best.value)) best = { name, value };
  }
  return best;
}

const summary = (key: PublishedKey) => ({
  owner: key.owner,
  name: key.name,
  slug: `${key.owner}/${key.name}`,
  track: key.track,
  donor_model: key.donor_model,
  recipient_model: key.recipient_model,
  primary_metric: key.card.evaluation.primary_metric,
  score: key.card.evaluation.score,
  ci_95: key.card.evaluation.ci_95 ?? null,
  best_baseline: bestBaseline(key.card),
  reproductions_count: key.reproductions_count,
  pulls: key.pulls,
  artifact_bytes: key.artifact_bytes,
  hosted: key.hosted,
  created_at: key.created_at,
});

/** GET /api/v1/keys?track=&from=&to=&owner=&limit=&offset= */
export async function listKeys(ctx: Ctx): Promise<Response> {
  const query = ctx.url.searchParams;
  const track = query.get('track') ?? undefined;
  if (track && !TRACKS.includes(track as Track)) throw new HttpError(422, 'invalid_track', `track must be one of ${TRACKS.join(', ')}.`);
  const owner = query.get('owner') ?? undefined;
  if (owner && !HANDLE_RE.test(owner)) throw new HttpError(422, 'invalid_owner', 'Invalid owner handle.');
  const number = (name: string, fallback: number, max: number) => {
    const raw = query.get(name);
    if (raw === null) return fallback;
    const value = Number(raw);
    if (!Number.isInteger(value) || value < 0 || value > max) throw new HttpError(422, 'invalid_query', `${name} must be an integer in [0, ${max}].`);
    return value;
  };
  const keys = await ctx.db.listKeys({
    track,
    owner,
    from: query.get('from')?.trim() || undefined,
    to: query.get('to')?.trim() || undefined,
    limit: Math.max(1, number('limit', 50, 100)),
    offset: number('offset', 0, 10_000),
  });
  return json({ keys: keys.map(summary) }, 200, { 'Cache-Control': 'public, max-age=60' });
}

/**
 * GET /api/v1/keys/:owner/:name            resolve for `platoskey pull` (counts a pull)
 * GET /api/v1/keys/:owner/:name.card.json  raw Key Card (also ?raw=1); not counted
 */
export async function resolveKey(ctx: Ctx, owner: string, rawName: string): Promise<Response> {
  const wantsCard = rawName.endsWith('.card.json') || ctx.url.searchParams.get('raw') === '1';
  const name = rawName.endsWith('.card.json') ? rawName.slice(0, -'.card.json'.length) : rawName;
  if (!HANDLE_RE.test(owner) || !validateName(name)) throw new HttpError(404, 'not_found', 'No such key.');
  const key = await ctx.db.publishedKey(owner, name);
  if (!key) throw new HttpError(404, 'not_found', 'No such key.');

  if (wantsCard) {
    return new Response(`${JSON.stringify(key.card, null, 2)}\n`, {
      headers: {
        'Content-Type': 'application/json; charset=utf-8',
        'Content-Disposition': `attachment; filename="${key.name}.card.json"`,
        'X-Content-Type-Options': 'nosniff',
        'Cache-Control': 'public, max-age=300',
      },
    });
  }

  if (ctx.url.searchParams.get('peek') !== '1') {
    ctx.waitUntil(ctx.db.incrementPulls(key.id).catch(() => undefined));
  }
  return json({
    ...summary(key),
    download_url: key.artifact_url,
    artifact_sha256: key.artifact_sha256,
    fixture: key.card.transform.fixture ?? null,
    reproducer_handles: key.reproducer_handles,
    card: key.card,
  });
}

async function assertModelsKnown(ctx: Ctx, card: KeyCard): Promise<void> {
  for (const side of ['donor', 'recipient'] as const) {
    const endpoint = card[side];
    if (isClosedApi(endpoint)) continue;
    if (!(await modelExistsOnHf(endpoint.model_id, ctx.fetch))) {
      throw new HttpError(422, 'unknown_model',
        `${side}.model_id "${endpoint.model_id}" is not a public Hugging Face model. For a closed API model, set ${side}.license to "proprietary-api".`);
    }
  }
}

function artifactError(error: unknown): HttpError | null {
  return error instanceof SafetensorsError
    ? new HttpError(error.code === 'file_too_large' ? 413 : 422, 'invalid_artifact', `Rejected weights (${error.code}): ${error.message}`)
    : null;
}

function assertUploadsOn(ctx: Ctx): void {
  if (ctx.env.HOSTED_UPLOADS !== 'on') {
    throw new HttpError(503, 'uploads_disabled', 'Hosted uploads are switched off right now. You can still link a Hugging Face file.');
  }
}

/** POST /api/v1/keys  {mode: "hosted" | "hf_link", name?, card, ...} */
export async function createKey(ctx: Ctx): Promise<Response> {
  const auth = await authenticate(ctx.request, ctx);
  requireScope(auth, 'push');
  const body = await readJsonObject(ctx.request);

  const mode = body.mode;
  if (mode !== 'hosted' && mode !== 'hf_link') throw new HttpError(400, 'invalid_mode', 'mode must be "hosted" or "hf_link".');
  const checked = validateCard(body.card);
  if (!checked.ok) throw new HttpError(422, 'invalid_card', 'Key Card failed validation.', checked.errors);
  const card = checked.card;
  const name = validateName(body.name ?? card.id);
  if (!name) throw new HttpError(422, 'invalid_name', 'name must match ^[a-z0-9][a-z0-9._-]{2,63}$ and not end in .json.');
  const slug = `${auth.profile.handle}/${name}`;
  // Name and daily quota are settled before anything is fetched from Hugging Face on the
  // caller's behalf, so an account that cannot push cannot make this Worker crawl either.
  // createPendingKey repeats the check under the lock it inserts with.
  const admit = async (hostedBytes: number) => {
    await ctx.db.checkPushAllowed({ userId: auth.userId, name, hostedBytes });
    await assertModelsKnown(ctx, card);
  };

  if (mode === 'hosted') {
    assertUploadsOn(ctx);
    const bytes = body.artifact_bytes;
    const sha = body.artifact_sha256;
    if (!isInt(bytes) || bytes < 10) throw new HttpError(422, 'invalid_artifact', 'artifact_bytes must be the file size in bytes.');
    if (bytes > MAX_FILE_BYTES) throw new HttpError(413, 'file_too_large', `Hosted keys are limited to ${MAX_FILE_BYTES} bytes.`);
    if (typeof sha !== 'string' || !SHA256_RE.test(sha)) throw new HttpError(422, 'invalid_artifact', 'artifact_sha256 must be 64 lowercase hex characters.');
    if (card.transform.artifact_sha256 && card.transform.artifact_sha256 !== sha) {
      throw new HttpError(422, 'sha256_mismatch', 'artifact_sha256 differs from card.transform.artifact_sha256.');
    }
    await admit(bytes);
    card.transform.artifact_sha256 = sha;
    card.transform.artifact_url = publicObjectUrl(ctx.env.DOWNLOAD_ORIGIN, sha);

    const id = await ctx.db.createPendingKey({ userId: auth.userId, name, card, sha256: sha, bytes, url: card.transform.artifact_url, hosted: true });
    const upload = await presignIncomingPut(ctx.env, incomingObjectKey(id), bytes, ctx.now());
    return json({ id, slug, state: 'pending', upload, finalize: `/api/v1/keys/${id}/finalize` }, 201);
  }

  const ref = parseHfUrl(body.hf_url);
  await admit(0);
  const file = await resolveHfFile(ref, ctx.fetch);
  if (card.transform.artifact_sha256 && card.transform.artifact_sha256 !== file.sha256) {
    throw new HttpError(422, 'sha256_mismatch', 'The Hugging Face file does not have the SHA-256 the card declares.');
  }
  try {
    validateSafetensors(file.headerPrefix, file.size, card);
  } catch (error) {
    throw artifactError(error) ?? error;
  }
  card.transform.artifact_sha256 = file.sha256;
  card.transform.artifact_url = file.url;

  const id = await ctx.db.createPendingKey({ userId: auth.userId, name, card, sha256: file.sha256, bytes: file.size, url: file.url, hosted: false });
  const published = await ctx.db.publishKey(id, auth.userId, file.sha256, file.size);
  if (!published) throw new HttpError(409, 'not_publishable', 'The key could not be published. Push it again.');
  return json({ id, slug, state: 'published', download_url: file.url, artifact_sha256: file.sha256, artifact_bytes: file.size, hosted: false }, 201);
}

// R2 only accepts streams of known length; inside Workers, FixedLengthStream provides one.
function withKnownLength(body: ReadableStream, size: number): ReadableStream {
  const Fixed = (globalThis as { FixedLengthStream?: new (size: number) => TransformStream }).FixedLengthStream;
  return Fixed ? body.pipeThrough(new Fixed(size)) : body;
}

/**
 * Passes bytes through untouched but fails unless the stream starts with exactly
 * `expected`: the header that was validated is the header that gets published, whatever
 * happened to the object in between.
 */
function startsWith(expected: Uint8Array): { stream: TransformStream<Uint8Array, Uint8Array>; failed: () => boolean } {
  let offset = 0;
  let failed = false;
  const fail = (controller: TransformStreamDefaultController<Uint8Array>) => {
    failed = true;
    controller.error(new Error('upload changed after its header was inspected'));
  };
  const stream = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      const overlap = Math.min(chunk.byteLength, expected.byteLength - offset);
      for (let i = 0; i < overlap; i += 1) {
        if (chunk[i] !== expected[offset + i]) return fail(controller);
      }
      offset += overlap;
      controller.enqueue(chunk);
    },
    flush(controller) {
      if (offset < expected.byteLength) fail(controller);
    },
  });
  return { stream, failed: () => failed };
}

/**
 * POST /api/v1/keys/:id/finalize: inspect the uploaded object, then publish it.
 *
 * An id denotes one reservation for one artifact and is never reused, so a repeat or a
 * concurrent call for an id that is already published simply answers 200. Objects in the
 * public bucket are content-addressed and may be shared by several keys: this handler
 * writes them and never deletes them.
 */
export async function finalizeKey(ctx: Ctx, id: string): Promise<Response> {
  const auth = await authenticate(ctx.request, ctx);
  requireScope(auth, 'push');
  if (!UUID_RE.test(id)) throw new HttpError(404, 'not_found', 'No such upload.');
  const key = await ctx.db.keyById(id);
  if (!key || key.owner_id !== auth.userId) throw new HttpError(404, 'not_found', 'No such upload.');

  const slug = `${auth.profile.handle}/${key.name}`;
  const done = { id, slug, state: 'published', download_url: key.artifact_url, artifact_sha256: key.artifact_sha256, artifact_bytes: key.artifact_bytes, hosted: key.hosted };
  if (key.state === 'published') return json(done);
  if (key.state !== 'pending' || !key.hosted) throw new HttpError(409, 'not_finalizable', 'This key is not waiting for an upload.');
  assertUploadsOn(ctx);
  if (ctx.now().getTime() - Date.parse(key.created_at) > RESERVATION_TTL_SECONDS * 1000) {
    throw new HttpError(410, 'reservation_expired', 'The upload reservation expired. Push the key again.');
  }

  const incoming = incomingObjectKey(id);
  const reject = async (error: HttpError): Promise<never> => {
    await ctx.env.INCOMING.delete(incoming).catch(() => undefined);
    throw error;
  };
  // When this call cannot go on because another call got there first, the row says so:
  // a concurrent /finalize that published this id makes this one a repeat.
  const repeatOr = async (error: HttpError, discardUpload = false): Promise<Response> => {
    if ((await ctx.db.keyById(id))?.state === 'published') return json(done);
    if (discardUpload) await ctx.env.INCOMING.delete(incoming).catch(() => undefined);
    throw error;
  };
  const missing = new HttpError(409, 'upload_missing', 'No uploaded file found. PUT the weights to the presigned URL first.');
  const changed = new HttpError(409, 'upload_changed', 'The uploaded file changed while it was being inspected. Push the key again.');

  const head = await ctx.env.INCOMING.head(incoming);
  if (!head) return repeatOr(missing);
  if (head.size !== key.artifact_bytes) {
    await reject(new HttpError(422, 'size_mismatch', `Uploaded ${head.size} bytes but ${key.artifact_bytes} were declared.`));
  }

  // 1. Byte-inspect the header: this is where renamed pickles and polyglots die.
  const prefix = await ctx.env.INCOMING.get(incoming, { range: { offset: 0, length: Math.min(head.size, 8 + MAX_HEADER_BYTES) } });
  if (!prefix || !('body' in prefix)) return repeatOr(missing);
  if (prefix.size !== head.size) return reject(changed);
  const header = new Uint8Array(await prefix.arrayBuffer());
  try {
    validateSafetensors(header, head.size, key.card);
  } catch (error) {
    const mapped = artifactError(error);
    if (!mapped) throw error;
    await reject(mapped);
  }

  // 2. Tell the database a copy is starting, so the storage breaker counts this
  //    reservation until it is published even if this request dies halfway. The update
  //    matches only while the row is still this pending reservation.
  if (!(await ctx.db.beginCopy(id, auth.userId, key.artifact_sha256, key.artifact_bytes, ctx.now().toISOString()))) {
    return repeatOr(new HttpError(409, 'not_finalizable', 'This upload was replaced by a newer push of the same name.'), true);
  }

  // 3. Copy to the public, content-addressed bucket. The presigned URL can be replayed, so
  //    the object may have been overwritten since step 1: the read is conditional on the
  //    ETag of the object whose header was inspected, and the stream must begin with those
  //    exact header bytes. R2 verifies the SHA-256 of the bytes it receives and refuses
  //    the write on mismatch, so the object name is always true.
  const object = await ctx.env.INCOMING.get(incoming, { onlyIf: { etagMatches: prefix.etag } });
  if (!object) return repeatOr(missing);
  if (!('body' in object) || object.etag !== prefix.etag || object.size !== head.size) return reject(changed);
  const guard = startsWith(header);
  try {
    await ctx.env.PUBLIC.put(publicObjectKey(key.artifact_sha256), withKnownLength(object.body.pipeThrough(guard.stream), head.size), {
      sha256: key.artifact_sha256,
      httpMetadata: {
        contentType: 'application/octet-stream',
        contentDisposition: 'attachment',
        cacheControl: 'public, max-age=31536000, immutable',
      },
    });
  } catch (error) {
    if (guard.failed()) await reject(changed);
    if (/sha-?256|checksum|digest|hash/i.test(String((error as Error)?.message ?? error))) {
      await reject(new HttpError(422, 'sha256_mismatch', 'The uploaded bytes do not have the declared SHA-256.'));
    }
    throw error;
  }

  // 4. Flip the row. If that loses (a concurrent finalize won, or a newer push abandoned
  //    this reservation), the public object stays: another key may already point at the
  //    same content. Unreferenced objects are reclaimed out of band, never by a lost race.
  if (!(await ctx.db.publishKey(id, auth.userId, key.artifact_sha256, key.artifact_bytes))) {
    return repeatOr(new HttpError(409, 'not_finalizable', 'This upload was replaced by a newer push of the same name.'), true);
  }
  await ctx.env.INCOMING.delete(incoming).catch(() => undefined);
  return json(done);
}

/**
 * passed = the attested score is inside the card's 95% CI (with no CI, within a fixed
 * tolerance), from an evaluation at least as large as the one the card reports.
 */
export function attestationPassed(card: KeyCard, score: number, nEval: number): boolean {
  const { score: claimed, ci_95: ci, n_eval: required } = card.evaluation;
  if (typeof claimed !== 'number') return false;
  if (typeof required === 'number' && nEval < required) return false;
  if (ci) return score >= Math.min(...ci) && score <= Math.max(...ci);
  return Math.abs(score - claimed) <= Math.max(ATTEST_ABS_TOLERANCE, ATTEST_REL_TOLERANCE * Math.abs(claimed));
}

async function githubCreatedAt(ctx: Ctx, githubId: number): Promise<string | null> {
  try {
    const response = await ctx.fetch(`https://api.github.com/user/${githubId}`, {
      headers: {
        Accept: 'application/vnd.github+json',
        'User-Agent': 'platoskey-hub',
        ...(ctx.env.GITHUB_TOKEN ? { Authorization: `Bearer ${ctx.env.GITHUB_TOKEN}` } : {}),
      },
    });
    if (!response.ok) return null;
    const user = (await response.json()) as { id?: unknown; created_at?: unknown };
    if (user.id !== githubId || typeof user.created_at !== 'string' || Number.isNaN(Date.parse(user.created_at))) return null;
    return new Date(user.created_at).toISOString();
  } catch {
    return null;
  }
}

/** POST /api/v1/keys/:owner/:name/attest */
export async function attestKey(ctx: Ctx, owner: string, name: string): Promise<Response> {
  const auth = await authenticate(ctx.request, ctx);
  requireScope(auth, 'attest');
  if (!HANDLE_RE.test(owner) || !validateName(name)) throw new HttpError(404, 'not_found', 'No such key.');
  const body = await readJsonObject(ctx.request);
  const key = await ctx.db.publishedKey(owner, name);
  if (!key) throw new HttpError(404, 'not_found', 'No such key.');

  if (key.owner.toLowerCase() === auth.profile.handle.toLowerCase()) {
    throw new HttpError(403, 'self_attest', 'You cannot attest your own key.');
  }

  let createdAt = auth.profile.github_created_at;
  if (!createdAt) {
    createdAt = await githubCreatedAt(ctx, auth.profile.github_id);
    if (!createdAt) throw new HttpError(503, 'github_unavailable', 'Could not confirm your GitHub account age. Try again later.');
    await ctx.db.setGithubCreatedAt(auth.userId, createdAt);
  }
  if (ctx.now().getTime() - Date.parse(createdAt) < MIN_GITHUB_ACCOUNT_AGE_DAYS * DAY_MS) {
    throw new HttpError(403, 'account_too_new', `Attestations need a GitHub account at least ${MIN_GITHUB_ACCOUNT_AGE_DAYS} days old.`);
  }

  const { artifact_sha256: sha, score, n_eval: nEval, env } = body;
  const evaluator = shortText(body.evaluator, 100);
  if (typeof sha !== 'string' || !SHA256_RE.test(sha)) throw new HttpError(422, 'invalid_attestation', 'artifact_sha256 must be 64 lowercase hex characters.');
  if (sha !== key.artifact_sha256) throw new HttpError(409, 'sha256_mismatch', 'You evaluated a different artifact than the one published under this name.');
  if (!isFiniteNumber(score)) throw new HttpError(422, 'invalid_attestation', 'score must be a finite number.');
  if (!isInt(nEval) || nEval < 1 || nEval > 100_000_000) throw new HttpError(422, 'invalid_attestation', 'n_eval must be a positive integer.');
  if (!evaluator) throw new HttpError(422, 'invalid_attestation', 'evaluator must be a short string such as "platoskey==0.1.0".');
  if (!isObj(env) || JSON.stringify(env).length > 4096) throw new HttpError(422, 'invalid_attestation', 'env must be a small JSON object.');

  // The database refuses if a moderator revoked this account's earlier attestation of the
  // key, and has the last word on `passed`.
  const passed = await ctx.db.upsertAttestation({
    key_id: key.id, user_id: auth.userId, artifact_sha256: sha, score, passed: attestationPassed(key.card, score, nEval), n_eval: nEval, evaluator, env,
  });
  return json({ slug: `${key.owner}/${key.name}`, passed, attested_by: auth.profile.handle }, 201);
}
