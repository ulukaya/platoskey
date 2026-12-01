// Runs supabase/migrations/0001_initial_hub.sql inside PGlite (real Postgres compiled to WASM)
// behind a small Supabase shim, then attacks it as the anon and authenticated roles.
import { readFileSync } from 'node:fs';
import { PGlite } from '@electric-sql/pglite';
import { citext } from '@electric-sql/pglite/contrib/citext';
import { beforeAll, describe, expect, it } from 'vitest';

// HUB_MIGRATION_SQL points the suite at another copy of the migration (used for mutation checks).
const migration = readFileSync(
  process.env.HUB_MIGRATION_SQL ?? new URL('../../supabase/migrations/0001_initial_hub.sql', import.meta.url),
  'utf8',
);

// What a fresh Supabase project already has: the three API roles, auth.users, auth.uid(),
// and default privileges that hand every new public table and function to the browser roles.
const supabaseShim = `
  create role anon nologin;
  create role authenticated nologin;
  create role service_role nologin bypassrls;
  create schema auth;
  create table auth.users (
    id uuid primary key default gen_random_uuid(),
    raw_user_meta_data jsonb,
    raw_app_meta_data jsonb
  );
  create function auth.uid() returns uuid language sql stable as
    $$ select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
  grant usage on schema public, auth to anon, authenticated, service_role;
  alter default privileges in schema public grant all on tables to anon, authenticated, service_role;
  alter default privileges in schema public grant all on functions to anon, authenticated, service_role;
`;

const MIB = 1024 * 1024;
const SHA_A = 'a'.repeat(64);
const SHA_B = 'b'.repeat(64);
const card = (donor = 'org/donor', recipient = 'org/recipient', track = 'llm') =>
  JSON.stringify({ track, donor: { model_id: donor }, recipient: { model_id: recipient } });

let db: PGlite;
const users: Record<string, string> = {};

async function signUp(handle: string, githubId: number, ageDays = 400) {
  const { rows } = await db.query<{ id: string }>(
    `insert into auth.users (raw_user_meta_data, raw_app_meta_data)
     values ($1, '{"provider":"github"}') returning id`,
    [JSON.stringify({ user_name: handle, provider_id: String(githubId) })],
  );
  users[handle] = rows[0].id;
  await db.query(`update public.profiles set github_created_at = now() - make_interval(days => $2) where id = $1`, [rows[0].id, ageDays]);
  return rows[0].id;
}

/** Run one statement as a browser role, the way PostgREST would. */
async function as(role: 'anon' | 'authenticated' | 'service_role', userId: string | null, sql: string, params: unknown[] = []) {
  await db.query(`select set_config('request.jwt.claim.sub', $1, false)`, [userId ?? '']);
  await db.exec(`set role ${role}`);
  try {
    return await db.query<Record<string, unknown>>(sql, params);
  } finally {
    await db.exec('reset role');
  }
}

const pending = (user: string, name: string, bytes: number, hosted = true, sha = SHA_A) =>
  as('service_role', null, `select public.create_pending_key($1, $2, $3, $4, $5, $6, $7) as id`, [
    users[user], name, card(), sha, bytes, `https://dl.platoskey.dev/sha256/${sha}.safetensors`, hosted,
  ]).then((result) => result.rows[0].id as string);

beforeAll(async () => {
  db = new PGlite({ extensions: { citext } });
  await db.exec(supabaseShim);
  await db.exec(migration);
  await signUp('alice', 1);
  await signUp('bob', 2);
  await signUp('carol', 3);
  await signUp('newbie', 4, 3);
}, 60_000);

describe('signup trigger', () => {
  it('creates a profile from GitHub identity only', async () => {
    const { rows } = await db.query(`select handle::text, github_id from public.profiles where id = $1`, [users.alice]);
    expect(rows).toEqual([{ handle: 'alice', github_id: 1 }]);
    await db.query(`insert into auth.users (raw_user_meta_data, raw_app_meta_data) values ('{"user_name":"mallory","provider_id":"99"}', '{"provider":"email"}')`);
    const none = await db.query(`select 1 from public.profiles where handle = 'mallory'`);
    expect(none.rows).toHaveLength(0);
  });
});

describe('zero-privilege RLS', () => {
  const tables = ['profiles', 'keys', 'attestations', 'requests', 'request_votes', 'api_tokens'];
  const inserts: Record<string, string> = {
    profiles: `insert into public.profiles (id, handle, github_id) values (gen_random_uuid(), 'evil', 666)`,
    keys: `insert into public.keys (owner_id, name, card, artifact_sha256, artifact_bytes, artifact_url, hosted, state)
           select id, 'evil-key', '${card()}', '${SHA_A}', 10, 'https://dl.platoskey.dev/x', true, 'published' from public.profiles limit 1`,
    attestations: `insert into public.attestations (key_id, user_id, artifact_sha256, score, passed, n_eval, evaluator, env)
                   select gen_random_uuid(), id, '${SHA_A}', 1, true, 10, 'x', '{}' from public.profiles limit 1`,
    requests: `insert into public.requests (author_id, track, donor_model, recipient_model)
               select id, 'llm', 'aa', 'bb' from public.profiles limit 1`,
    request_votes: `insert into public.request_votes (request_id) values (gen_random_uuid())`,
    api_tokens: `insert into public.api_tokens (user_id, name, prefix, token_sha256, scopes, expires_at)
                 select id, 'x', 'plk_abcd', '${SHA_A}', '{push}', now() + interval '1 day' from public.profiles limit 1`,
  };

  for (const table of tables) {
    it(`anon cannot insert, update or delete ${table}`, async () => {
      await expect(as('anon', null, inserts[table])).rejects.toThrow(/permission denied/);
      await expect(as('anon', null, `update public.${table} set ${table === 'request_votes' ? 'created_at = now()' : table === 'profiles' ? 'banned_at = null' : 'created_at = now()'}`))
        .rejects.toThrow(/permission denied/);
      await expect(as('anon', null, `delete from public.${table}`)).rejects.toThrow(/permission denied/);
    });
  }

  for (const table of ['profiles', 'keys', 'attestations', 'requests', 'api_tokens']) {
    it(`authenticated cannot insert or update ${table}`, async () => {
      await expect(as('authenticated', users.alice, inserts[table])).rejects.toThrow(/permission denied/);
      await expect(as('authenticated', users.alice, `update public.${table} set ${table === 'profiles' ? 'banned_at = null' : 'created_at = now()'}`))
        .rejects.toThrow(/permission denied/);
    });
  }

  it('browser roles cannot call any hub function over RPC', async () => {
    const calls = [
      `select public.reserve_upload_quota('${users.alice}', 1)`,
      `select public.create_pending_key('${users.alice}', 'abc', '${card()}', '${SHA_A}', 1, 'https://x.example/a', true)`,
      `select public.increment_pulls(gen_random_uuid())`,
      `select * from public.create_or_upvote_request('${users.alice}', 'llm', 'aa', 'bb', null, null)`,
    ];
    for (const role of ['anon', 'authenticated'] as const) {
      for (const call of calls) {
        await expect(as(role, users.alice, call)).rejects.toThrow(/permission denied for function/);
      }
    }
  });

  it('never exposes token hashes, and shows a user only their own tokens', async () => {
    await db.query(
      `insert into public.api_tokens (user_id, name, prefix, token_sha256, scopes, expires_at) values
       ($1, 'alice-laptop', 'plk_aaaaaaaa', $3, '{push}', now() + interval '90 days'),
       ($2, 'bob-ci', 'plk_bbbbbbbb', $4, '{push,attest}', now() + interval '90 days')`,
      [users.alice, users.bob, SHA_A, SHA_B],
    );
    await expect(as('anon', null, `select id from public.api_tokens`)).rejects.toThrow(/permission denied/);
    await expect(as('authenticated', users.alice, `select token_sha256 from public.api_tokens`)).rejects.toThrow(/permission denied/);
    await expect(as('authenticated', users.alice, `select * from public.api_tokens`)).rejects.toThrow(/permission denied/);
    const own = await as('authenticated', users.alice, `select name from public.api_tokens`);
    expect(own.rows).toEqual([{ name: 'alice-laptop' }]);
    await as('authenticated', users.alice, `delete from public.api_tokens where name = 'bob-ci'`);
    const bob = await db.query(`select count(*)::int as n from public.api_tokens where name = 'bob-ci'`);
    expect(bob.rows[0]).toEqual({ n: 1 });
  });

  it('hides unpublished keys from everyone but their owner', async () => {
    const id = await pending('carol', 'draft-key', 10);
    expect((await as('anon', null, `select id from public.keys where id = $1`, [id])).rows).toHaveLength(0);
    expect((await as('authenticated', users.alice, `select id from public.keys where id = $1`, [id])).rows).toHaveLength(0);
    expect((await as('authenticated', users.carol, `select id from public.keys where id = $1`, [id])).rows).toHaveLength(1);
    expect((await as('anon', null, `select id from public.published_keys_with_stats where id = $1`, [id])).rows).toHaveLength(0);
    await db.query(`delete from public.keys where id = $1`, [id]);
  });
});

describe('votes', () => {
  it('allows one vote per user, only as yourself, and only your own unvote', async () => {
    const created = await as('service_role', null, `select * from public.create_or_upvote_request($1, 'vision', 'org/a', 'org/b', 'please', null)`, [users.alice]);
    const requestId = created.rows[0].request_id as string;
    expect(created.rows[0].created).toBe(true);

    await as('authenticated', users.bob, `insert into public.request_votes (request_id) values ($1)`, [requestId]);
    await expect(as('authenticated', users.bob, `insert into public.request_votes (request_id) values ($1)`, [requestId]))
      .rejects.toThrow(/duplicate key/);
    await expect(as('authenticated', users.bob, `insert into public.request_votes (request_id, user_id) values ($1, $2)`, [requestId, users.carol]))
      .rejects.toThrow(/permission denied/);
    await expect(as('authenticated', users.bob, `insert into public.request_votes (request_id, created_at) values ($1, '2020-01-01')`, [requestId]))
      .rejects.toThrow(/permission denied/);

    await as('authenticated', users.carol, `delete from public.request_votes where request_id = $1`, [requestId]);
    const votes = await as('anon', null, `select votes from public.requests_with_votes where id = $1`, [requestId]);
    expect(votes.rows[0].votes).toBe(2); // alice (author) + bob; carol could not remove either

    await as('authenticated', users.bob, `delete from public.request_votes where request_id = $1`, [requestId]);
    const after = await as('anon', null, `select votes from public.requests_with_votes where id = $1`, [requestId]);
    expect(after.rows[0].votes).toBe(1);
  });

  it('turns a duplicate request into an upvote, case-insensitively', async () => {
    const first = await as('service_role', null, `select * from public.create_or_upvote_request($1, 'llm', 'Org/Dup-A', 'org/dup-b', null, null)`, [users.alice]);
    const again = await as('service_role', null, `select * from public.create_or_upvote_request($1, 'llm', 'org/dup-a', 'ORG/DUP-B', 'me too', null)`, [users.bob]);
    expect(again.rows[0].created).toBe(false);
    expect(again.rows[0].request_id).toBe(first.rows[0].request_id);
    const row = await db.query(`select votes, donor_model from public.requests_with_votes where id = $1`, [first.rows[0].request_id]);
    expect(row.rows[0]).toEqual({ votes: 2, donor_model: 'Org/Dup-A' });
  });
});

describe('upload quota and circuit breaker', () => {
  it('caps a user at 5 pushes per rolling 24 hours', async () => {
    for (let i = 0; i < 5; i += 1) await pending('alice', `quota-${i}`, MIB);
    await expect(pending('alice', 'quota-5', MIB)).rejects.toThrow(/quota_pushes_per_day/);
    // A push that aged out of the window frees a slot.
    await db.query(`alter table public.keys disable trigger keys_guard_published`);
    await db.query(`update public.keys set created_at = now() - interval '25 hours' where name = 'quota-0'`);
    await db.query(`alter table public.keys enable trigger keys_guard_published`);
    await expect(pending('alice', 'quota-5', MIB)).resolves.toBeTruthy();
    await db.query(`delete from public.keys where owner_id = $1`, [users.alice]);
  });

  it('caps a user at 500 MiB hosted per rolling 24 hours', async () => {
    await pending('bob', 'big-one', 300 * MIB);
    await expect(pending('bob', 'big-two', 201 * MIB)).rejects.toThrow(/quota_bytes_per_day/);
    await expect(pending('bob', 'big-two', 200 * MIB)).resolves.toBeTruthy();
    // Linked (not hosted) keys consume no storage quota but do count as pushes.
    await expect(pending('bob', 'linked', 400 * MIB, false)).resolves.toBeTruthy();
    await db.query(`delete from public.keys where owner_id = $1`, [users.bob]);
  });

  it('re-pushing a pending name reuses the row instead of burning quota', async () => {
    const first = await pending('carol', 'retry-me', 400 * MIB);
    const second = await pending('carol', 'retry-me', 450 * MIB, true, SHA_B);
    expect(second).toBe(first);
    const rows = await db.query(`select artifact_bytes::int as bytes, artifact_sha256 from public.keys where owner_id = $1`, [users.carol]);
    expect(rows.rows).toEqual([{ bytes: 450 * MIB, artifact_sha256: SHA_B }]);
    await db.query(`update public.keys set state = 'published' where id = $1`, [first]);
    await expect(pending('carol', 'retry-me', MIB)).rejects.toThrow(/name_taken/);
    await db.query(`delete from public.keys where owner_id = $1`, [users.carol]);
  });

  it('trips the global 8 GiB breaker regardless of who is uploading', async () => {
    // 16 other accounts hold 500 MiB each: 8000 MiB published, 192 MiB of headroom.
    for (let i = 0; i < 16; i += 1) {
      const id = await signUp(`filler${i}`, 1000 + i);
      await db.query(
        `insert into public.keys (owner_id, name, card, artifact_sha256, artifact_bytes, artifact_url, hosted, state)
         values ($1, 'filler', $2, $3, $4, 'https://dl.platoskey.dev/sha256/x.safetensors', true, 'published')`,
        [id, card(), SHA_A, 500 * MIB],
      );
    }
    await expect(pending('alice', 'over', 193 * MIB)).rejects.toThrow(/global_storage_full/);
    const held = await pending('alice', 'fits', 192 * MIB);
    await expect(pending('bob', 'one-more-byte', 1)).rejects.toThrow(/global_storage_full/);
    // Linked keys store nothing here, so the breaker does not block them.
    await expect(pending('bob', 'linked-ok', 400 * MIB, false)).resolves.toBeTruthy();

    // An abandoned reservation stops counting after an hour.
    await db.query(`update public.keys set created_at = now() - interval '61 minutes' where id = $1`, [held]);
    await expect(pending('bob', 'after-lapse', 100 * MIB)).resolves.toBeTruthy();

    const total = await db.query<{ bytes: number }>(`select sum(artifact_bytes)::float8 as bytes from public.keys where hosted and state = 'published'`);
    expect(total.rows[0].bytes).toBeLessThanOrEqual(8 * 1024 * MIB);
    await db.query(`delete from public.keys where name in ('filler', 'fits', 'linked-ok', 'after-lapse')`);
  });

  it('passes the operator probe (supabase/verify_breaker.sql) and leaves nothing behind', async () => {
    const probe = readFileSync(new URL('../../supabase/verify_breaker.sql', import.meta.url), 'utf8');
    const before = await db.query<{ n: number }>(`select count(*)::int as n from public.keys`);
    const notices: string[] = [];
    try {
      await db.exec(probe, { onNotice: (notice) => { notices.push(String(notice.message)); } });
    } finally {
      await db.exec('rollback'); // no-op after a clean run; clears the transaction if the probe failed
    }
    expect(notices).toContain('ok: circuit breaker refused byte 8589934593');
    const after = await db.query<{ n: number }>(`select count(*)::int as n from public.keys`);
    expect(after.rows[0].n).toBe(before.rows[0].n);
  });

  it('stores a real Key Card written by the Python package and derives its columns', async () => {
    const real = readFileSync(new URL('./fixtures/tiny-key.card.json', import.meta.url), 'utf8');
    const id = await as('service_role', null, `select public.create_pending_key($1, 'real-card', $2, $3, 476, $4, true) as id`,
      [users.carol, real, JSON.parse(real).transform.artifact_sha256, 'https://dl.platoskey.dev/sha256/x.safetensors']).then((result) => result.rows[0].id);
    const row = await db.query(`select track, donor_model, recipient_model from public.keys where id = $1`, [id]);
    expect(row.rows[0]).toEqual({ track: 'embeddings', donor_model: 'sentence-transformers/all-MiniLM-L6-v2', recipient_model: 'BAAI/bge-base-en-v1.5' });
    await db.query(`delete from public.keys where id = $1`, [id]);
  });

  it('rejects reservations for banned users and out-of-range sizes', async () => {
    await db.query(`update public.profiles set banned_at = now() where id = $1`, [users.newbie]);
    await expect(pending('newbie', 'nope', MIB)).rejects.toThrow(/banned/);
    await db.query(`update public.profiles set banned_at = null where id = $1`, [users.newbie]);
    await expect(as('service_role', null, `select public.reserve_upload_quota($1, $2)`, [users.newbie, 513 * MIB]))
      .rejects.toThrow(/invalid_reservation/);
    await expect(pending('newbie', 'too-big', 513 * MIB)).rejects.toThrow(/invalid_reservation|keys_bytes_range/);
  });
});

describe('published keys', () => {
  let keyId: string;

  it('are immutable once published', async () => {
    keyId = await pending('alice', 'stable-key', MIB);
    await db.query(`update public.keys set state = 'published' where id = $1`, [keyId]);
    await expect(db.query(`update public.keys set card = $2 where id = $1`, [keyId, card('org/other', 'org/recipient')]))
      .rejects.toThrow(/published_key_immutable/);
    await expect(db.query(`update public.keys set artifact_sha256 = $2 where id = $1`, [keyId, SHA_B]))
      .rejects.toThrow(/published_key_immutable/);
    await expect(db.query(`update public.keys set state = 'pending' where id = $1`, [keyId]))
      .rejects.toThrow(/published_key_immutable/);
    await as('service_role', null, `select public.increment_pulls($1)`, [keyId]);
    const row = await as('anon', null, `select pulls::int as pulls, owner from public.published_keys_with_stats where id = $1`, [keyId]);
    expect(row.rows[0]).toEqual({ pulls: 1, owner: 'alice' });
  });

  it('count a reproduction only when passed, unrevoked, not by the owner, from an account 30+ days old', async () => {
    const attest = (user: string, passed: boolean, sha = SHA_A) => db.query(
      `insert into public.attestations (key_id, user_id, artifact_sha256, score, passed, n_eval, evaluator, env)
       values ($1, $2, $3, 0.4, $4, 100, 'platoskey==0.1.0', '{}')`,
      [keyId, users[user], sha, passed],
    );
    await attest('alice', true);   // owner: never counts
    await attest('newbie', true);  // 3-day-old GitHub account: does not count
    await attest('bob', true);     // counts
    await attest('carol', false);  // failed: does not count
    const stats = () => as('anon', null, `select reproductions_count, reproducer_handles from public.published_keys_with_stats where id = $1`, [keyId]);
    expect((await stats()).rows[0]).toEqual({ reproductions_count: 1, reproducer_handles: ['bob'] });

    await expect(attest('bob', true)).rejects.toThrow(/duplicate key/); // one attestation per user per key
    await db.query(`update public.attestations set revoked_at = now() where key_id = $1 and user_id = $2`, [keyId, users.bob]);
    expect((await stats()).rows[0]).toEqual({ reproductions_count: 0, reproducer_handles: [] });
  });

  it('fulfil matching open requests on publish and reopen them on removal', async () => {
    const request = await as('service_role', null, `select * from public.create_or_upvote_request($1, 'llm', 'ORG/WANTED-A', 'org/wanted-b', null, null)`, [users.bob]);
    const requestId = request.rows[0].request_id;
    const id = await as('service_role', null, `select public.create_pending_key($1, 'wanted', $2, $3, 10, 'https://dl.platoskey.dev/sha256/w.safetensors', true) as id`,
      [users.carol, card('org/wanted-a', 'org/wanted-b'), SHA_B]).then((result) => result.rows[0].id);
    const open = await db.query<{ fulfilled_by: string | null }>(`select fulfilled_by from public.requests where id = $1`, [requestId]);
    expect(open.rows[0].fulfilled_by).toBeNull(); // pending keys fulfil nothing

    await as('service_role', null, `update public.keys set state = 'published' where id = $1`, [id]);
    const done = await as('anon', null, `select fulfilled_owner, fulfilled_name from public.requests_with_votes where id = $1`, [requestId]);
    expect(done.rows[0]).toEqual({ fulfilled_owner: 'carol', fulfilled_name: 'wanted' });

    // A request filed after the key exists is born fulfilled.
    const late = await as('service_role', null, `select * from public.create_or_upvote_request($1, 'llm', 'org/donor', 'org/recipient', null, null)`, [users.bob]);
    const lateRow = await db.query<{ fulfilled_by: string | null }>(`select fulfilled_by from public.requests where id = $1`, [late.rows[0].request_id]);
    expect(lateRow.rows[0].fulfilled_by).toBe(keyId);

    await as('service_role', null, `update public.keys set state = 'removed' where id = $1`, [id]);
    const reopened = await as('anon', null, `select fulfilled_owner from public.requests_with_votes where id = $1`, [requestId]);
    expect(reopened.rows[0].fulfilled_owner).toBeNull();
    await expect(db.query(`update public.keys set state = 'published' where id = $1`, [id])).rejects.toThrow(/removed_key_is_final/);
  });
});
