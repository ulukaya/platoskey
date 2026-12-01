// Two ways to prove who you are:
//   * a Supabase session JWT (the browser, after GitHub sign-in), verified by Supabase Auth;
//   * a personal access token `plk_…` (the CLI), looked up by its SHA-256. The plaintext
//     token is never stored, so a database leak does not leak usable tokens.
// Only a browser session can mint or delete tokens; a leaked token cannot renew itself.

import { HttpError, sha256Hex } from './http';
import type { Db, Profile, Scope } from './supabase';

export const TOKEN_RE = /^plk_[A-Za-z0-9_-]{43}$/;

export interface Auth {
  kind: 'session' | 'token';
  userId: string;
  scopes: Scope[];
  profile: Profile;
  tokenId?: string;
}

export interface AuthDeps {
  db: Db;
  now: () => Date;
  waitUntil: (promise: Promise<unknown>) => void;
}

export async function authenticate(request: Request, deps: AuthDeps): Promise<Auth> {
  const header = request.headers.get('authorization') ?? '';
  const match = /^Bearer ([A-Za-z0-9._~+/=-]{20,4096})$/.exec(header);
  if (!match) throw new HttpError(401, 'unauthenticated', 'Send "Authorization: Bearer <token>".');
  const credential = match[1];

  let userId: string;
  let scopes: Scope[];
  let kind: Auth['kind'];
  let tokenId: string | undefined;

  if (credential.startsWith('plk_')) {
    if (!TOKEN_RE.test(credential)) throw new HttpError(401, 'invalid_token', 'Malformed access token.');
    const record = await deps.db.tokenByHash(await sha256Hex(credential));
    if (!record) throw new HttpError(401, 'invalid_token', 'Unknown or revoked access token.');
    if (!(Date.parse(record.expires_at) > deps.now().getTime())) {
      throw new HttpError(401, 'token_expired', 'Access token has expired. Create a new one at /new.');
    }
    kind = 'token';
    userId = record.user_id;
    scopes = record.scopes;
    tokenId = record.id;
    deps.waitUntil(deps.db.touchToken(record.id, deps.now().toISOString()).catch(() => undefined));
  } else {
    const id = await deps.db.userIdFromJwt(credential);
    if (!id) throw new HttpError(401, 'invalid_session', 'Session is invalid or expired. Sign in again.');
    kind = 'session';
    userId = id;
    scopes = ['push', 'attest'];
  }

  const profile = await deps.db.profile(userId);
  if (!profile) throw new HttpError(403, 'no_profile', 'This account has no GitHub-backed profile.');
  if (profile.banned_at) throw new HttpError(403, 'banned', 'This account is suspended.');
  return { kind, userId, scopes, profile, tokenId };
}

export function requireScope(auth: Auth, scope: Scope): void {
  if (!auth.scopes.includes(scope)) {
    throw new HttpError(403, 'insufficient_scope', `This token lacks the "${scope}" scope.`);
  }
}

export function requireSession(auth: Auth): void {
  if (auth.kind !== 'session') {
    throw new HttpError(403, 'session_required', 'Sign in on the website to manage access tokens.');
  }
}

const BASE64URL = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';

/** `plk_` + 32 random bytes as unpadded base64url (43 characters). */
export function mintToken(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  let out = '';
  for (let i = 0; i < bytes.length; i += 3) {
    const chunk = (bytes[i] << 16) | ((bytes[i + 1] ?? 0) << 8) | (bytes[i + 2] ?? 0);
    out += BASE64URL[(chunk >> 18) & 63] + BASE64URL[(chunk >> 12) & 63];
    if (i + 1 < bytes.length) out += BASE64URL[(chunk >> 6) & 63];
    if (i + 2 < bytes.length) out += BASE64URL[chunk & 63];
  }
  return `plk_${out}`;
}
