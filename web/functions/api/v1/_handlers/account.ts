import { httpsUrl, TRACKS } from '../../../../shared/card';
import type { Track } from '../../../../shared/card';
import { authenticate, mintToken, requireScope, requireSession } from '../_lib/auth';
import type { Ctx } from '../_lib/context';
import { HttpError, json, readJsonObject, sha256Hex } from '../_lib/http';
import { TOKEN_TTL_DAYS } from '../_lib/limits';
import type { Scope } from '../_lib/supabase';
import { requestModel, shortText } from '../_lib/validate';

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const SCOPES: readonly Scope[] = ['push', 'attest'];

/** GET /api/v1/me: lets `platoskey login` confirm a token before saving it. */
export async function whoAmI(ctx: Ctx): Promise<Response> {
  const auth = await authenticate(ctx.request, ctx);
  return json({ handle: auth.profile.handle, auth: auth.kind, scopes: auth.scopes });
}

/** POST /api/v1/tokens {name, scopes}: browser session only. The token is returned once. */
export async function createToken(ctx: Ctx): Promise<Response> {
  const auth = await authenticate(ctx.request, ctx);
  requireSession(auth);
  const body = await readJsonObject(ctx.request, 4096);

  const name = shortText(body.name, 60);
  if (!name) throw new HttpError(422, 'invalid_token_request', 'name must be 1-60 characters.');
  const scopes = Array.isArray(body.scopes) ? [...new Set(body.scopes)] : [];
  if (!scopes.length || !scopes.every((scope): scope is Scope => SCOPES.includes(scope as Scope))) {
    throw new HttpError(422, 'invalid_token_request', 'scopes must be a non-empty subset of ["push", "attest"].');
  }

  const token = mintToken();
  const expiresAt = new Date(ctx.now().getTime() + TOKEN_TTL_DAYS * 24 * 60 * 60 * 1000).toISOString();
  const prefix = token.slice(0, 12);
  // The cap is counted and the row inserted in one locked database call.
  const id = await ctx.db.createToken({
    user_id: auth.userId,
    name,
    prefix,
    token_sha256: await sha256Hex(token),
    scopes,
    expires_at: expiresAt,
  });
  return json({ id, token, prefix, name, scopes, expires_at: expiresAt }, 201);
}

/** DELETE /api/v1/tokens/:id: browser session only. */
export async function deleteToken(ctx: Ctx, id: string): Promise<Response> {
  const auth = await authenticate(ctx.request, ctx);
  requireSession(auth);
  if (!UUID_RE.test(id) || !(await ctx.db.deleteToken(id, auth.userId))) {
    throw new HttpError(404, 'not_found', 'No such token.');
  }
  return json({ deleted: true });
}

/**
 * POST /api/v1/requests: a duplicate (track, donor, recipient) becomes an upvote.
 * Browser session or a token with the `push` scope; an `attest`-only token cannot write to the board.
 */
export async function createRequest(ctx: Ctx): Promise<Response> {
  const auth = await authenticate(ctx.request, ctx);
  requireScope(auth, 'push');
  const body = await readJsonObject(ctx.request, 8192);

  const track = body.track;
  if (typeof track !== 'string' || !TRACKS.includes(track as Track)) {
    throw new HttpError(422, 'invalid_request', `track must be one of ${TRACKS.join(', ')}.`);
  }
  const donor = requestModel(body.donor_model);
  const recipient = requestModel(body.recipient_model);
  if (!donor || !recipient) throw new HttpError(422, 'invalid_request', 'donor_model and recipient_model must be 2-200 characters.');
  const note = shortText(body.note, 280);
  if (note === undefined) throw new HttpError(422, 'invalid_request', 'note must be at most 280 characters on one line.');
  let sourceUrl: string | null = null;
  if (body.source_url !== undefined && body.source_url !== null && body.source_url !== '') {
    sourceUrl = httpsUrl(body.source_url) ?? null;
    if (!sourceUrl || sourceUrl.length > 500) throw new HttpError(422, 'invalid_request', 'source_url must be an https:// URL.');
  }

  const result = await ctx.db.createOrUpvoteRequest({ userId: auth.userId, track, donor, recipient, note, sourceUrl });
  return json({ id: result.id, created: result.created, upvoted: !result.created }, result.created ? 201 : 200);
}
