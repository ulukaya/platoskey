// Test doubles: a safetensors file builder, an in-memory R2 bucket that verifies SHA-256
// the way R2 does, and an in-memory implementation of the API's Db interface.
import { createHash, randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';
import type { KeyCard } from '../shared/card';
import type { Env } from '../functions/api/v1/_lib/context';
import { HttpError } from '../functions/api/v1/_lib/http';
import type { BucketLike } from '../functions/api/v1/_lib/r2';
import type { AttestationInput, Db, KeyRecord, Profile, PublishedKey, Scope, TokenRecord } from '../functions/api/v1/_lib/supabase';

export const sha256 = (data: Uint8Array | string) => createHash('sha256').update(data).digest('hex');

const fixture = (name: string) => new URL(`fixtures/${name}`, import.meta.url);
/** A real key written by the Python package (`platoskey.io.save_key`), 6 -> 4 dims. */
export const tinyWeights = new Uint8Array(readFileSync(fixture('tiny-key.safetensors')));
export const tinyCard = (): KeyCard => JSON.parse(readFileSync(fixture('tiny-key.card.json'), 'utf8'));

const DTYPE_BYTES: Record<string, number> = { F16: 2, BF16: 2, F32: 4, F64: 8, I64: 8, U8: 1 };

export interface TensorSpec {
  name: string;
  dtype: string;
  shape: number[];
  /** Override the computed [start, end). */
  offsets?: [number, number];
}

/** Assemble safetensors bytes. Every knob exists so a test can break exactly one rule. */
export function buildSafetensors(
  tensors: TensorSpec[],
  options: { metadata?: Record<string, string>; trailing?: Uint8Array; rawHeader?: string; declaredHeaderLength?: bigint } = {},
): Uint8Array {
  const header: Record<string, unknown> = {};
  if (options.metadata) header.__metadata__ = options.metadata;
  let cursor = 0;
  for (const tensor of tensors) {
    const bytes = tensor.shape.reduce((product, dim) => product * dim, DTYPE_BYTES[tensor.dtype] ?? 4);
    const offsets = tensor.offsets ?? [cursor, cursor + bytes];
    header[tensor.name] = { dtype: tensor.dtype, shape: tensor.shape, data_offsets: offsets };
    cursor = Math.max(cursor, offsets[1]);
  }
  const headerBytes = new TextEncoder().encode(options.rawHeader ?? JSON.stringify(header));
  const trailing = options.trailing ?? new Uint8Array(0);
  const out = new Uint8Array(8 + headerBytes.byteLength + cursor + trailing.byteLength);
  new DataView(out.buffer).setBigUint64(0, options.declaredHeaderLength ?? BigInt(headerBytes.byteLength), true);
  out.set(headerBytes, 8);
  for (let i = 0; i < cursor; i += 1) out[8 + headerBytes.byteLength + i] = (i * 31 + 7) & 0xff;
  out.set(trailing, 8 + headerBytes.byteLength + cursor);
  return out;
}

async function toBytes(value: ReadableStream | ArrayBuffer | Uint8Array): Promise<Uint8Array> {
  if (value instanceof Uint8Array) return value;
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  return new Uint8Array(await new Response(value).arrayBuffer());
}

export class FakeBucket implements BucketLike {
  readonly objects = new Map<string, { bytes: Uint8Array; httpMetadata?: Record<string, string | undefined> }>();

  async head(key: string) {
    const object = this.objects.get(key);
    return object ? { size: object.bytes.byteLength } : null;
  }

  async get(key: string, options?: { range?: { offset: number; length: number } }) {
    const object = this.objects.get(key);
    if (!object) return null;
    const { offset, length } = options?.range ?? { offset: 0, length: object.bytes.byteLength };
    const slice = object.bytes.slice(offset, offset + length);
    return {
      size: object.bytes.byteLength,
      body: new Response(slice).body as ReadableStream,
      arrayBuffer: async () => slice.buffer as ArrayBuffer,
    };
  }

  async put(key: string, value: ReadableStream | ArrayBuffer | Uint8Array, options?: Parameters<BucketLike['put']>[2]) {
    const bytes = await toBytes(value);
    if (options?.sha256 && sha256(bytes) !== options.sha256) {
      throw new Error('put: The SHA-256 checksum you specified did not match what we received.');
    }
    this.objects.set(key, { bytes, httpMetadata: options?.httpMetadata });
  }

  async delete(key: string) {
    this.objects.delete(key);
  }
}

export interface FakeUser {
  profile: Profile;
  /** Stand-in for a Supabase session JWT. */
  session: string;
}

export class FakeDb implements Db {
  readonly profiles = new Map<string, Profile>();
  readonly sessions = new Map<string, string>();
  readonly tokens: Array<TokenRecord & { name: string; prefix: string; token_sha256: string }> = [];
  readonly keys: Array<KeyRecord & { pulls: number }> = [];
  readonly attestations: AttestationInput[] = [];
  readonly requests: Array<{ id: string; track: string; donor: string; recipient: string; votes: Set<string> }> = [];
  now: () => Date = () => new Date();

  addUser(handle: string, githubId: number, accountAgeDays: number | null = 400): FakeUser {
    const profile: Profile = {
      id: randomUUID(),
      handle,
      github_id: githubId,
      github_created_at: accountAgeDays === null ? null : new Date(Date.now() - accountAgeDays * 86_400_000).toISOString(),
      banned_at: null,
    };
    const session = `session.${handle}.${'x'.repeat(24)}`;
    this.profiles.set(profile.id, profile);
    this.sessions.set(session, profile.id);
    return { profile, session };
  }

  /** Insert a token row directly, the way a past POST /tokens would have. */
  addToken(user: FakeUser, scopes: Scope[], expiresInDays = 90): string {
    const token = `plk_${randomUUID().replace(/-/g, '')}${'A'.repeat(11)}`;
    this.tokens.push({
      id: randomUUID(),
      user_id: user.profile.id,
      scopes,
      expires_at: new Date(Date.now() + expiresInDays * 86_400_000).toISOString(),
      name: 'test',
      prefix: token.slice(0, 12),
      token_sha256: sha256(token),
    });
    return token;
  }

  private published(key: KeyRecord & { pulls: number }): PublishedKey {
    const owner = this.profiles.get(key.owner_id)!;
    const reproducers = this.attestations
      .filter((a) => a.key_id === key.id && a.passed && a.user_id !== key.owner_id)
      .map((a) => this.profiles.get(a.user_id)!.handle);
    return {
      id: key.id, owner: owner.handle, name: key.name, card: key.card, track: key.card.track,
      donor_model: key.card.donor.model_id, recipient_model: key.card.recipient.model_id,
      artifact_sha256: key.artifact_sha256, artifact_bytes: key.artifact_bytes, artifact_url: key.artifact_url,
      hosted: key.hosted, pulls: key.pulls, created_at: key.created_at,
      reproductions_count: reproducers.length, reproducer_handles: reproducers,
    };
  }

  async userIdFromJwt(jwt: string) { return this.sessions.get(jwt) ?? null; }
  async tokenByHash(hash: string) { return this.tokens.find((token) => token.token_sha256 === hash) ?? null; }
  async touchToken() { /* not observable in these tests */ }
  async profile(id: string) { return this.profiles.get(id) ?? null; }
  async setGithubCreatedAt(id: string, at: string) { this.profiles.get(id)!.github_created_at = at; }

  async listKeys() { return this.keys.filter((key) => key.state === 'published').map((key) => this.published(key)); }
  async publishedKey(owner: string, name: string) {
    const key = this.keys.find((k) => k.state === 'published' && k.name === name
      && this.profiles.get(k.owner_id)!.handle.toLowerCase() === owner.toLowerCase());
    return key ? this.published(key) : null;
  }
  async keyById(id: string) { return this.keys.find((key) => key.id === id) ?? null; }

  async createPendingKey(input: Parameters<Db['createPendingKey']>[0]) {
    const existing = this.keys.find((key) => key.owner_id === input.userId && key.name === input.name);
    if (existing && existing.state !== 'pending') throw new HttpError(409, 'name_taken', 'name taken');
    const others = this.keys.filter((key) => key.owner_id === input.userId && key !== existing);
    if (others.length >= 5) throw new HttpError(429, 'quota_pushes_per_day', 'Daily push limit reached (5 pushes per 24 hours).');
    if (existing) this.keys.splice(this.keys.indexOf(existing), 1);
    const id = existing?.id ?? randomUUID();
    this.keys.push({
      id, owner_id: input.userId, name: input.name, card: input.card, artifact_sha256: input.sha256,
      artifact_bytes: input.bytes, artifact_url: input.url, hosted: input.hosted, state: 'pending',
      created_at: this.now().toISOString(), pulls: 0,
    });
    return id;
  }

  async publishKey(id: string, ownerId: string, reservedAfter: string) {
    const key = this.keys.find((k) => k.id === id && k.owner_id === ownerId && k.state === 'pending' && k.created_at > reservedAfter);
    if (!key) return false;
    key.state = 'published';
    return true;
  }

  async incrementPulls(id: string) { this.keys.find((key) => key.id === id)!.pulls += 1; }

  async upsertAttestation(input: AttestationInput) {
    const index = this.attestations.findIndex((a) => a.key_id === input.key_id && a.user_id === input.user_id);
    if (index >= 0) this.attestations[index] = input;
    else this.attestations.push(input);
  }

  async countTokens(userId: string) { return this.tokens.filter((token) => token.user_id === userId).length; }
  async insertToken(row: Parameters<Db['insertToken']>[0]) {
    const id = randomUUID();
    this.tokens.push({ id, ...row });
    return id;
  }
  async deleteToken(id: string, userId: string) {
    const index = this.tokens.findIndex((token) => token.id === id && token.user_id === userId);
    if (index < 0) return false;
    this.tokens.splice(index, 1);
    return true;
  }

  async createOrUpvoteRequest(input: Parameters<Db['createOrUpvoteRequest']>[0]) {
    const same = (a: string, b: string) => a.toLowerCase() === b.toLowerCase();
    let request = this.requests.find((r) => r.track === input.track && same(r.donor, input.donor) && same(r.recipient, input.recipient));
    const created = !request;
    if (!request) {
      request = { id: randomUUID(), track: input.track, donor: input.donor, recipient: input.recipient, votes: new Set() };
      this.requests.push(request);
    }
    request.votes.add(input.userId);
    return { id: request.id, created };
  }
}

export function fakeEnv(): Env & { INCOMING: FakeBucket; PUBLIC: FakeBucket } {
  return {
    SUPABASE_URL: 'https://project.supabase.co',
    SUPABASE_ANON_KEY: 'anon-key',
    SUPABASE_SERVICE_ROLE_KEY: 'service-role-key',
    R2_ACCOUNT_ID: 'acct123',
    R2_ACCESS_KEY_ID: 'AKIDEXAMPLE',
    R2_SECRET_ACCESS_KEY: 'secret-example',
    R2_INCOMING_BUCKET: 'platoskey-incoming',
    INCOMING: new FakeBucket(),
    PUBLIC: new FakeBucket(),
    DOWNLOAD_ORIGIN: 'https://dl.platoskey.dev',
    HOSTED_UPLOADS: 'on',
  };
}
