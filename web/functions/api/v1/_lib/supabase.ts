// Thin typed client over Supabase's REST (PostgREST) and auth endpoints. Handlers talk to
// the `Db` interface, so they can be exercised against an in-memory fake in tests; this
// file is the only place that knows about URLs, headers and the service-role key.

import type { KeyCard, KeyRow } from '../../../../shared/card';
import { HttpError } from './http';

export type Scope = 'push' | 'attest';

export interface Profile {
  id: string;
  handle: string;
  github_id: number;
  github_created_at: string | null;
  banned_at: string | null;
}

export interface TokenRecord {
  id: string;
  user_id: string;
  scopes: Scope[];
  expires_at: string;
}

/** A row of public.keys (any state). */
export interface KeyRecord {
  id: string;
  owner_id: string;
  name: string;
  card: KeyCard;
  artifact_sha256: string;
  artifact_bytes: number;
  artifact_url: string;
  hosted: boolean;
  state: 'pending' | 'published' | 'removed';
  created_at: string;
}

/** A row of the published_keys_with_stats view. */
export type PublishedKey = KeyRow & { id: string; artifact_bytes: number; artifact_url: string; pulls: number };

export interface KeyFilter {
  track?: string;
  from?: string;
  to?: string;
  owner?: string;
  limit: number;
  offset: number;
}

export interface NewPendingKey {
  userId: string;
  name: string;
  card: KeyCard;
  sha256: string;
  bytes: number;
  url: string;
  hosted: boolean;
}

export interface AttestationInput {
  key_id: string;
  user_id: string;
  artifact_sha256: string;
  score: number;
  passed: boolean;
  n_eval: number;
  evaluator: string;
  env: Record<string, unknown>;
}

export interface Db {
  userIdFromJwt(jwt: string): Promise<string | null>;
  tokenByHash(hash: string): Promise<TokenRecord | null>;
  touchToken(id: string, at: string): Promise<void>;
  profile(id: string): Promise<Profile | null>;
  setGithubCreatedAt(id: string, at: string): Promise<void>;

  listKeys(filter: KeyFilter): Promise<PublishedKey[]>;
  publishedKey(owner: string, name: string): Promise<PublishedKey | null>;
  keyById(id: string): Promise<KeyRecord | null>;
  /** Reserves quota and inserts the pending row atomically. Throws HttpError on quota or name errors. */
  createPendingKey(input: NewPendingKey): Promise<string>;
  /** pending -> published, only for the owner and only while the reservation is fresh. */
  publishKey(id: string, ownerId: string, reservedAfter: string): Promise<boolean>;
  incrementPulls(id: string): Promise<void>;

  upsertAttestation(input: AttestationInput): Promise<void>;

  countTokens(userId: string): Promise<number>;
  insertToken(row: { user_id: string; name: string; prefix: string; token_sha256: string; scopes: Scope[]; expires_at: string }): Promise<string>;
  deleteToken(id: string, userId: string): Promise<boolean>;

  createOrUpvoteRequest(input: {
    userId: string;
    track: string;
    donor: string;
    recipient: string;
    note: string | null;
    sourceUrl: string | null;
  }): Promise<{ id: string; created: boolean }>;
}

export interface SupabaseEnv {
  SUPABASE_URL: string;
  SUPABASE_ANON_KEY: string;
  SUPABASE_SERVICE_ROLE_KEY: string;
}

// Errors raised by the SQL functions (message -> what the caller should see).
const SQL_ERRORS: Record<string, [number, string]> = {
  quota_pushes_per_day: [429, 'Daily push limit reached (5 pushes per 24 hours).'],
  quota_bytes_per_day: [429, 'Daily upload limit reached (500 MiB per 24 hours).'],
  global_storage_full: [507, 'Hosted storage is full. Link a Hugging Face file instead, or try again later.'],
  quota_requests_per_day: [429, 'Daily request limit reached (20 new requests per 24 hours).'],
  name_taken: [409, 'You already published a key with this name. Published keys are immutable; choose a new name.'],
  invalid_reservation: [422, 'Invalid artifact size.'],
  banned: [403, 'This account is suspended.'],
};

/** Escape a user string for use inside a PostgREST `ilike.*…*` filter. */
export function likePattern(term: string): string {
  const cleaned = term.slice(0, 100).replace(/[\\%_]/g, (ch) => `\\${ch}`).replace(/\*/g, '');
  return `*${cleaned}*`;
}

export function createDb(env: SupabaseEnv, fetchImpl: typeof fetch = fetch): Db {
  const base = env.SUPABASE_URL.replace(/\/+$/, '');
  const serviceHeaders = {
    apikey: env.SUPABASE_SERVICE_ROLE_KEY,
    Authorization: `Bearer ${env.SUPABASE_SERVICE_ROLE_KEY}`,
  };

  async function rest<T>(method: string, path: string, options: { body?: unknown; prefer?: string } = {}): Promise<T> {
    const response = await fetchImpl(`${base}/rest/v1/${path}`, {
      method,
      headers: {
        ...serviceHeaders,
        Accept: 'application/json',
        ...(options.body === undefined ? {} : { 'Content-Type': 'application/json' }),
        ...(options.prefer ? { Prefer: options.prefer } : {}),
      },
      body: options.body === undefined ? undefined : JSON.stringify(options.body),
    });
    const text = await response.text();
    if (!response.ok) {
      let message = '';
      try {
        message = String((JSON.parse(text) as { message?: unknown }).message ?? '');
      } catch {
        // Non-JSON error body: fall through to the generic error.
      }
      const known = SQL_ERRORS[message];
      if (known) throw new HttpError(known[0], message, known[1]);
      throw new Error(`supabase ${method} ${path.split('?')[0]} failed with ${response.status}: ${message || text.slice(0, 200)}`);
    }
    return (text ? JSON.parse(text) : null) as T;
  }

  const eq = (value: string | number | boolean) => `eq.${encodeURIComponent(String(value))}`;
  const first = <T>(rows: T[]): T | null => rows[0] ?? null;
  const VIEW_COLUMNS = 'id,owner,name,card,track,donor_model,recipient_model,artifact_sha256,artifact_bytes,artifact_url,hosted,pulls,created_at,reproductions_count,reproducer_handles';
  const KEY_COLUMNS = 'id,owner_id,name,card,artifact_sha256,artifact_bytes,artifact_url,hosted,state,created_at';

  return {
    async userIdFromJwt(jwt) {
      // Let Supabase Auth verify the session: this covers signature, expiry and revocation
      // without this Worker ever holding the JWT secret.
      const response = await fetchImpl(`${base}/auth/v1/user`, {
        headers: { apikey: env.SUPABASE_ANON_KEY, Authorization: `Bearer ${jwt}` },
      });
      if (!response.ok) return null;
      const user = (await response.json()) as { id?: unknown };
      return typeof user.id === 'string' ? user.id : null;
    },

    async tokenByHash(hash) {
      return first(await rest<TokenRecord[]>('GET', `api_tokens?token_sha256=${eq(hash)}&select=id,user_id,scopes,expires_at&limit=1`));
    },

    async touchToken(id, at) {
      await rest('PATCH', `api_tokens?id=${eq(id)}`, { body: { last_used_at: at }, prefer: 'return=minimal' });
    },

    async profile(id) {
      return first(await rest<Profile[]>('GET', `profiles?id=${eq(id)}&select=id,handle,github_id,github_created_at,banned_at&limit=1`));
    },

    async setGithubCreatedAt(id, at) {
      await rest('PATCH', `profiles?id=${eq(id)}`, { body: { github_created_at: at }, prefer: 'return=minimal' });
    },

    async listKeys(filter) {
      const params = [`select=${VIEW_COLUMNS}`, 'order=pulls.desc,created_at.desc', `limit=${filter.limit}`, `offset=${filter.offset}`];
      if (filter.track) params.push(`track=${eq(filter.track)}`);
      if (filter.owner) params.push(`owner=${eq(filter.owner)}`);
      if (filter.from) params.push(`donor_model=ilike.${encodeURIComponent(likePattern(filter.from))}`);
      if (filter.to) params.push(`recipient_model=ilike.${encodeURIComponent(likePattern(filter.to))}`);
      return rest<PublishedKey[]>('GET', `published_keys_with_stats?${params.join('&')}`);
    },

    async publishedKey(owner, name) {
      // `owner` is citext in profiles but text in the view, so match case-insensitively here.
      const rows = await rest<PublishedKey[]>(
        'GET',
        `published_keys_with_stats?owner=ilike.${encodeURIComponent(owner.replace(/[\\%_]/g, (ch) => `\\${ch}`))}&name=${eq(name)}&select=${VIEW_COLUMNS}&limit=1`,
      );
      return first(rows);
    },

    async keyById(id) {
      return first(await rest<KeyRecord[]>('GET', `keys?id=${eq(id)}&select=${KEY_COLUMNS}&limit=1`));
    },

    async createPendingKey(input) {
      return rest<string>('POST', 'rpc/create_pending_key', {
        body: {
          p_user_id: input.userId,
          p_name: input.name,
          p_card: input.card,
          p_artifact_sha256: input.sha256,
          p_artifact_bytes: input.bytes,
          p_artifact_url: input.url,
          p_hosted: input.hosted,
        },
      });
    },

    async publishKey(id, ownerId, reservedAfter) {
      const rows = await rest<Array<{ id: string }>>(
        'PATCH',
        `keys?id=${eq(id)}&owner_id=${eq(ownerId)}&state=eq.pending&created_at=gt.${encodeURIComponent(reservedAfter)}&select=id`,
        { body: { state: 'published' }, prefer: 'return=representation' },
      );
      return rows.length === 1;
    },

    async incrementPulls(id) {
      await rest('POST', 'rpc/increment_pulls', { body: { p_key_id: id } });
    },

    async upsertAttestation(input) {
      await rest('POST', 'attestations?on_conflict=key_id,user_id', {
        // A repeat attestation replaces the earlier one (and clears any revocation of it).
        body: { ...input, created_at: new Date().toISOString(), revoked_at: null },
        prefer: 'resolution=merge-duplicates,return=minimal',
      });
    },

    async countTokens(userId) {
      const rows = await rest<Array<{ id: string }>>('GET', `api_tokens?user_id=${eq(userId)}&select=id`);
      return rows.length;
    },

    async insertToken(row) {
      const rows = await rest<Array<{ id: string }>>('POST', 'api_tokens?select=id', { body: row, prefer: 'return=representation' });
      return rows[0].id;
    },

    async deleteToken(id, userId) {
      const rows = await rest<Array<{ id: string }>>('DELETE', `api_tokens?id=${eq(id)}&user_id=${eq(userId)}&select=id`, {
        prefer: 'return=representation',
      });
      return rows.length === 1;
    },

    async createOrUpvoteRequest(input) {
      const rows = await rest<Array<{ request_id: string; created: boolean }>>('POST', 'rpc/create_or_upvote_request', {
        body: {
          p_user_id: input.userId,
          p_track: input.track,
          p_donor_model: input.donor,
          p_recipient_model: input.recipient,
          p_note: input.note,
          p_source_url: input.sourceUrl,
        },
      });
      return { id: rows[0].request_id, created: rows[0].created };
    },
  };
}
