-- Plato's Key hub: six tables, two read views, zero-privilege RLS, upload quota with a
-- global storage circuit breaker, and request auto-fulfilment.
--
-- Trust model
--   * Browsers (anon / authenticated) read published data and write only their own votes
--     and token deletions. Everything else is written by the Cloudflare Pages Functions
--     API with the service-role key, after it has validated the request.
--   * Every function below is callable by service_role only. Supabase exposes public
--     functions over /rest/v1/rpc, so the explicit revokes at the bottom are load-bearing.
--
-- Cost-safety constants (keep in sync with web/functions/api/v1/_lib/limits.ts):
--   per user, rolling 24 h:  5 pushes, 500 MiB hosted            (524288000 bytes)
--   global hosted storage:   8 GiB circuit breaker               (8589934592 bytes)
--   single artifact:         512 MiB                             (536870912 bytes)
--   unpublished reservation: counts against the breaker for 24 hours (the lifetime of an
--                            object in the incoming bucket), and for good once /finalize
--                            has started copying it to the public bucket
--   per user:                10 access tokens, 20 new requests per rolling 24 h
--
-- Reservation ids are never reused. Pushing a name again while it is still pending marks
-- the old row 'abandoned' (it keeps counting against quota and breaker) and inserts a row
-- with a fresh id, so an id always denotes one (owner, name, card, artifact).

create schema if not exists extensions;
create extension if not exists citext with schema extensions;

-- ---------------------------------------------------------------------------
-- Tables
-- ---------------------------------------------------------------------------

create table public.profiles (
  id uuid primary key references auth.users (id) on delete cascade,
  handle extensions.citext not null unique,          -- GitHub login, set by the signup trigger
  github_id bigint not null unique,
  github_created_at timestamptz,                     -- set by the API; gates attestations
  banned_at timestamptz,
  constraint profiles_handle_format check (handle::text ~ '^[A-Za-z0-9][A-Za-z0-9-]{0,38}$')
);

create table public.keys (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references public.profiles (id),
  name text not null,
  card jsonb not null,                               -- validated Key Card v0, immutable once published
  track text generated always as (card ->> 'track') stored,
  donor_model text generated always as (card -> 'donor' ->> 'model_id') stored,
  recipient_model text generated always as (card -> 'recipient' ->> 'model_id') stored,
  artifact_sha256 text not null,
  artifact_bytes bigint not null,
  artifact_url text not null,                        -- dl.platoskey.dev or a commit-pinned Hugging Face URL
  hosted boolean not null,
  state text not null default 'pending',
  pulls bigint not null default 0,
  created_at timestamptz not null default now(),
  copy_started_at timestamptz,                       -- set by /finalize before it copies to the public bucket
  constraint keys_name_format check (name ~ '^[a-z0-9][a-z0-9._-]{2,63}$' and name !~ '\.json$'),
  constraint keys_card_shape check (
    jsonb_typeof(card) = 'object'
    and (card ->> 'track') in ('llm', 'embeddings', 'vision')
    and length(card -> 'donor' ->> 'model_id') between 1 and 200
    and length(card -> 'recipient' ->> 'model_id') between 1 and 200
    and octet_length(card::text) <= 65536
  ),
  constraint keys_sha256_format check (artifact_sha256 ~ '^[0-9a-f]{64}$'),
  constraint keys_bytes_range check (artifact_bytes between 1 and 536870912),
  constraint keys_url_https check (artifact_url ~ '^https://[^[:space:]]+$' and length(artifact_url) <= 1000),
  constraint keys_state check (state in ('pending', 'abandoned', 'published', 'removed')),
  constraint keys_pulls_nonneg check (pulls >= 0)
);
-- One live key per (owner, name). Abandoned reservations keep their name for accounting only.
create unique index keys_owner_name_live on public.keys (owner_id, name) where state <> 'abandoned';
create index keys_pair_idx on public.keys (track, lower(donor_model), lower(recipient_model)) where state = 'published';
create index keys_owner_created_idx on public.keys (owner_id, created_at);

create table public.attestations (
  key_id uuid not null references public.keys (id) on delete cascade,
  user_id uuid not null references public.profiles (id) on delete cascade,
  artifact_sha256 text not null,
  score double precision not null,
  passed boolean not null,                           -- set by the API: inside the card's CI, else a fixed tolerance
  n_eval integer not null,
  evaluator text not null,
  env jsonb not null,
  created_at timestamptz not null default now(),
  revoked_at timestamptz,
  primary key (key_id, user_id),
  constraint attestations_sha256_format check (artifact_sha256 ~ '^[0-9a-f]{64}$'),
  constraint attestations_score_finite check (score <> 'NaN'::double precision and abs(score) <= 1e12),
  constraint attestations_n_eval check (n_eval between 1 and 100000000),
  constraint attestations_evaluator check (length(evaluator) between 1 and 100),
  constraint attestations_env check (jsonb_typeof(env) = 'object' and octet_length(env::text) <= 8192)
);

create table public.requests (
  id uuid primary key default gen_random_uuid(),
  author_id uuid not null references public.profiles (id),
  track text not null,
  donor_model text not null,
  recipient_model text not null,
  note text,
  source_url text,
  fulfilled_by uuid references public.keys (id) on delete set null,
  created_at timestamptz not null default now(),
  constraint requests_track check (track in ('llm', 'embeddings', 'vision')),
  constraint requests_models check (length(donor_model) between 2 and 200 and length(recipient_model) between 2 and 200),
  constraint requests_note check (note is null or length(note) <= 280),
  constraint requests_source_https check (source_url is null or (source_url ~ '^https://[^[:space:]]+$' and length(source_url) <= 500))
);
-- Duplicates become votes: one request per (track, donor, recipient), case-insensitively.
create unique index requests_pair_key on public.requests (track, lower(donor_model), lower(recipient_model));

create table public.request_votes (
  request_id uuid not null references public.requests (id) on delete cascade,
  user_id uuid not null default auth.uid() references public.profiles (id) on delete cascade,
  created_at timestamptz not null default now(),
  primary key (request_id, user_id)
);

create table public.api_tokens (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.profiles (id) on delete cascade,
  name text not null,
  prefix text not null,                              -- first characters of the token, for display only
  token_sha256 text not null unique,                 -- never granted to browser roles
  scopes text[] not null,
  expires_at timestamptz not null,
  last_used_at timestamptz,
  created_at timestamptz not null default now(),
  constraint api_tokens_name check (length(name) between 1 and 60),
  constraint api_tokens_prefix check (length(prefix) between 4 and 16),
  constraint api_tokens_sha256_format check (token_sha256 ~ '^[0-9a-f]{64}$'),
  constraint api_tokens_scopes check (scopes <@ array['push', 'attest']::text[] and cardinality(scopes) >= 1)
);
create index api_tokens_user_idx on public.api_tokens (user_id);

-- ---------------------------------------------------------------------------
-- Signup: one profile per GitHub identity. Other identity providers get no profile and
-- therefore no write path (every foreign key above points at profiles).
-- ---------------------------------------------------------------------------

create function public.handle_new_user() returns trigger
language plpgsql security definer set search_path = '' as $$
declare
  v_handle text := new.raw_user_meta_data ->> 'user_name';
  v_github_id text := new.raw_user_meta_data ->> 'provider_id';
begin
  if coalesce(new.raw_app_meta_data ->> 'provider', '') <> 'github'
     or v_handle is null or v_handle !~ '^[A-Za-z0-9][A-Za-z0-9-]{0,38}$'
     or v_github_id is null or v_github_id !~ '^[0-9]{1,18}$' then
    return new;
  end if;
  insert into public.profiles (id, handle, github_id)
  values (new.id, v_handle, v_github_id::bigint)
  on conflict do nothing;
  return new;
end $$;

create trigger on_auth_user_created
  after insert on auth.users
  for each row execute function public.handle_new_user();

-- ---------------------------------------------------------------------------
-- Keys: a row's identity never changes, published rows are immutable, and publishing
-- fulfils matching requests.
-- ---------------------------------------------------------------------------

create function public.keys_guard_published() returns trigger
language plpgsql set search_path = '' as $$
begin
  if old.state = 'removed' and new.state <> 'removed' then
    raise exception 'removed_key_is_final';
  end if;
  if old.state = 'abandoned' and new.state <> 'abandoned' then
    raise exception 'abandoned_key_is_final';
  end if;
  if old.state = 'published' and new.state not in ('published', 'removed') then
    raise exception 'published_key_immutable';
  end if;
  -- What an id stands for is fixed at insert, in every state: /finalize inspects an upload
  -- against the row it read, so nothing may swap the card or the artifact underneath it.
  if (new.owner_id, new.name, new.card, new.artifact_sha256, new.artifact_bytes, new.artifact_url, new.hosted)
     is distinct from
     (old.owner_id, old.name, old.card, old.artifact_sha256, old.artifact_bytes, old.artifact_url, old.hosted) then
    raise exception '%', case when old.state = 'published' then 'published_key_immutable' else 'reservation_immutable' end;
  end if;
  if old.state = 'published' and new.created_at is distinct from old.created_at then
    raise exception 'published_key_immutable';
  end if;
  return new;
end $$;

create trigger keys_guard_published
  before update on public.keys
  for each row execute function public.keys_guard_published();

create function public.keys_sync_requests() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  if new.state = 'published' and (tg_op = 'INSERT' or old.state <> 'published') then
    update public.requests r
       set fulfilled_by = new.id
     where r.fulfilled_by is null
       and r.track = new.track
       and lower(r.donor_model) = lower(new.donor_model)
       and lower(r.recipient_model) = lower(new.recipient_model);
  elsif tg_op = 'UPDATE' and old.state = 'published' and new.state <> 'published' then
    update public.requests r set fulfilled_by = null where r.fulfilled_by = new.id;
  end if;
  return null;
end $$;

create trigger keys_sync_requests
  after insert or update of state on public.keys
  for each row execute function public.keys_sync_requests();

-- ---------------------------------------------------------------------------
-- Read views (security_invoker: the caller's RLS applies, so nothing unpublished leaks)
-- ---------------------------------------------------------------------------

-- A reproduction counts only when it passed, is not revoked, was not made by the key's
-- owner, comes from a GitHub account at least 30 days old, and evaluated at least as many
-- examples as the card reports. The owner and n_eval filters live here as well as in the
-- API so such an attestation cannot count even if the API has a bug.
create view public.published_keys_with_stats with (security_invoker = true) as
select
  k.id,
  p.handle::text as owner,
  k.name,
  k.card,
  k.track,
  k.donor_model,
  k.recipient_model,
  k.artifact_sha256,
  k.artifact_bytes,
  k.artifact_url,
  k.hosted,
  k.pulls,
  k.created_at,
  coalesce(s.reproductions_count, 0) as reproductions_count,
  coalesce(s.reproducer_handles, array[]::text[]) as reproducer_handles
from public.keys k
join public.profiles p on p.id = k.owner_id
left join lateral (
  select
    count(*)::integer as reproductions_count,
    array_agg(ap.handle::text order by att.created_at) as reproducer_handles
  from public.attestations att
  join public.profiles ap on ap.id = att.user_id
  where att.key_id = k.id
    and att.passed = true
    and att.revoked_at is null
    and att.user_id <> k.owner_id
    and ap.github_created_at <= now() - interval '30 days'
    and ap.banned_at is null
    and att.artifact_sha256 = k.artifact_sha256
    and att.n_eval >= coalesce(
      case when jsonb_typeof(k.card -> 'evaluation' -> 'n_eval') = 'number'
           then (k.card -> 'evaluation' ->> 'n_eval')::numeric end, 0)
) s on true
where k.state = 'published' and p.banned_at is null;

create view public.requests_with_votes with (security_invoker = true) as
select
  r.id,
  r.track,
  r.donor_model,
  r.recipient_model,
  r.note,
  r.source_url,
  r.created_at,
  ap.handle::text as author,
  (select count(*)::integer
     from public.request_votes v
     join public.profiles vp on vp.id = v.user_id
    where v.request_id = r.id and vp.banned_at is null) as votes,
  fp.handle::text as fulfilled_owner,
  fk.name as fulfilled_name
from public.requests r
join public.profiles ap on ap.id = r.author_id
left join public.keys fk on fk.id = r.fulfilled_by and fk.state = 'published'
left join public.profiles fp on fp.id = fk.owner_id
where ap.banned_at is null;

-- ---------------------------------------------------------------------------
-- Upload quota and the global storage circuit breaker
-- ---------------------------------------------------------------------------

-- Bytes the breaker holds against the 8 GiB ceiling: every published hosted key, plus
-- every unpublished reservation (pending or abandoned) that can still have an object
-- behind it. That is 24 hours for the incoming bucket (its lifecycle rule deletes objects
-- after one day), and without limit once /finalize has started the copy to the public
-- bucket, which has no lifecycle rule (see "Reclaiming storage" in the deploy guide).
create function public.hosted_bytes_counted(p_exclude uuid default null) returns bigint
language sql stable security definer set search_path = '' as $$
  select coalesce(sum(k.artifact_bytes), 0)::bigint
    from public.keys k
   where k.hosted
     and k.id is distinct from p_exclude
     and (k.state = 'published'
          or (k.state in ('pending', 'abandoned')
              and (k.created_at > now() - interval '24 hours' or k.copy_started_at is not null)));
$$;

-- Raises unless p_user_id may reserve p_bytes more hosted storage right now. Takes a
-- transaction-scoped advisory lock, so a caller that inserts its keys row in the same
-- transaction (see create_pending_key) cannot race another reservation.
create function public.reserve_upload_quota(p_user_id uuid, p_bytes bigint) returns void
language plpgsql security definer set search_path = '' as $$
declare
  v_pushes integer;
  v_user_bytes bigint;
begin
  if p_user_id is null or p_bytes is null or p_bytes < 0 or p_bytes > 536870912 then
    raise exception 'invalid_reservation';
  end if;

  perform pg_advisory_xact_lock(hashtext('platoskey.upload_quota'));

  -- Global circuit breaker first, whoever is asking.
  if public.hosted_bytes_counted() + p_bytes > 8589934592 then
    raise exception 'global_storage_full';
  end if;

  -- Every row created in the window is a push, whatever became of it: pending, abandoned
  -- (replaced by a later push of the same name), published or removed.
  select count(*), coalesce(sum(k.artifact_bytes) filter (where k.hosted), 0)
    into v_pushes, v_user_bytes
    from public.keys k
   where k.owner_id = p_user_id and k.created_at > now() - interval '24 hours';

  if v_pushes >= 5 then
    raise exception 'quota_pushes_per_day';
  end if;
  if v_user_bytes + p_bytes > 524288000 then
    raise exception 'quota_bytes_per_day';
  end if;
end $$;

-- Raises unless p_user_id could push p_name with p_hosted_bytes of hosted storage right
-- now. Changes nothing: the API calls it before any outbound request (Hugging Face), and
-- create_pending_key calls it again under the lock it inserts with.
create function public.check_push_allowed(p_user_id uuid, p_name text, p_hosted_bytes bigint) returns void
language plpgsql security definer set search_path = '' as $$
begin
  if exists (select 1 from public.profiles p where p.id = p_user_id and p.banned_at is not null) then
    raise exception 'banned';
  end if;
  if exists (select 1 from public.keys k
              where k.owner_id = p_user_id and k.name = p_name and k.state in ('published', 'removed')) then
    raise exception 'name_taken';
  end if;
  perform public.reserve_upload_quota(p_user_id, p_hosted_bytes);
end $$;

-- Reserve quota and create the caller's pending row in one transaction. Re-pushing a name
-- that is still pending abandons the old reservation and inserts a new row with a new id:
-- the old id can never be finalized again, and its bytes keep counting until they lapse.
create function public.create_pending_key(
  p_user_id uuid,
  p_name text,
  p_card jsonb,
  p_artifact_sha256 text,
  p_artifact_bytes bigint,
  p_artifact_url text,
  p_hosted boolean
) returns uuid
language plpgsql security definer set search_path = '' as $$
declare
  v_id uuid;
begin
  perform pg_advisory_xact_lock(hashtext('platoskey.upload_quota'));
  perform public.check_push_allowed(p_user_id, p_name, case when p_hosted then p_artifact_bytes else 0 end);

  update public.keys k set state = 'abandoned'
   where k.owner_id = p_user_id and k.name = p_name and k.state = 'pending';

  insert into public.keys (owner_id, name, card, artifact_sha256, artifact_bytes, artifact_url, hosted, state)
  values (p_user_id, p_name, p_card, p_artifact_sha256, p_artifact_bytes, p_artifact_url, p_hosted, 'pending')
  returning id into v_id;
  return v_id;
end $$;

-- Operator seeding (supabase/seed_from_registry.py). It skips the per-user daily quota,
-- never the global breaker, and follows the same rules as a push: ids are not reused and
-- published keys are immutable. Running it again with the same input changes nothing.
create function public.seed_hosted_key(
  p_owner_id uuid,
  p_name text,
  p_card jsonb,
  p_artifact_sha256 text,
  p_artifact_bytes bigint,
  p_artifact_url text,
  p_publish boolean
) returns table (key_id uuid, key_state text, outcome text)
language plpgsql security definer set search_path = '' as $$
declare
  v_old public.keys%rowtype;
  v_same boolean := false;
  v_id uuid;
  v_state text := case when p_publish then 'published' else 'pending' end;
begin
  perform pg_advisory_xact_lock(hashtext('platoskey.upload_quota'));

  select * into v_old
    from public.keys k where k.owner_id = p_owner_id and k.name = p_name and k.state <> 'abandoned';
  if v_old.id is not null then
    v_same := v_old.hosted and v_old.card = p_card and v_old.artifact_sha256 = p_artifact_sha256
              and v_old.artifact_bytes = p_artifact_bytes and v_old.artifact_url = p_artifact_url;
    if v_old.state = 'removed' then
      raise exception 'name_taken';
    end if;
    if v_old.state = 'published' then
      if not v_same then
        raise exception 'published_key_immutable';
      end if;
      return query select v_old.id, 'published'::text, 'unchanged'::text;
      return;
    end if;
    if v_same and not p_publish then
      return query select v_old.id, 'pending'::text, 'unchanged'::text;
      return;
    end if;
  end if;

  -- A pending row that is published in place is not counted twice; one that is replaced
  -- stays counted as abandoned.
  if public.hosted_bytes_counted(case when v_same then v_old.id end) + p_artifact_bytes > 8589934592 then
    raise exception 'global_storage_full';
  end if;

  if v_same then
    update public.keys k set state = 'published' where k.id = v_old.id;
    return query select v_old.id, 'published'::text, 'published'::text;
    return;
  end if;

  update public.keys k set state = 'abandoned' where k.id = v_old.id;
  insert into public.keys (owner_id, name, card, artifact_sha256, artifact_bytes, artifact_url, hosted, state)
  values (p_owner_id, p_name, p_card, p_artifact_sha256, p_artifact_bytes, p_artifact_url, true, v_state)
  returning id into v_id;
  return query select v_id, v_state, 'created'::text;
end $$;

create function public.increment_pulls(p_key_id uuid) returns void
language sql security definer set search_path = '' as $$
  update public.keys set pulls = pulls + 1 where id = p_key_id and state = 'published';
$$;

-- ---------------------------------------------------------------------------
-- Attestations: one per (key, user). A repeat replaces the earlier one, unless a
-- moderator revoked it: a revocation is final for that user and key.
-- ---------------------------------------------------------------------------

-- Returns the stored `passed`. An attestation that evaluated fewer examples than the card
-- reports is stored but never passes, whatever the API computed.
create function public.upsert_attestation_checked(
  p_key_id uuid,
  p_user_id uuid,
  p_artifact_sha256 text,
  p_score double precision,
  p_passed boolean,
  p_n_eval integer,
  p_evaluator text,
  p_env jsonb
) returns boolean
language plpgsql security definer set search_path = '' as $$
declare
  v_required numeric;
  v_passed boolean;
begin
  select case when jsonb_typeof(k.card -> 'evaluation' -> 'n_eval') = 'number'
              then (k.card -> 'evaluation' ->> 'n_eval')::numeric end
    into v_required
    from public.keys k where k.id = p_key_id and k.state = 'published';
  if not found then
    raise exception 'key_not_published';
  end if;

  insert into public.attestations as a (key_id, user_id, artifact_sha256, score, passed, n_eval, evaluator, env)
  values (p_key_id, p_user_id, p_artifact_sha256, p_score,
          coalesce(p_passed, false) and p_n_eval >= coalesce(v_required, 0), p_n_eval, p_evaluator, p_env)
  on conflict (key_id, user_id) do update
    set artifact_sha256 = excluded.artifact_sha256, score = excluded.score, passed = excluded.passed,
        n_eval = excluded.n_eval, evaluator = excluded.evaluator, env = excluded.env, created_at = now()
    where a.revoked_at is null
  returning a.passed into v_passed;
  if not found then
    raise exception 'attestation_revoked';
  end if;
  return v_passed;
end $$;

-- ---------------------------------------------------------------------------
-- Access tokens: at most 10 per user. The count and the insert share a per-user advisory
-- lock, so concurrent requests cannot both see nine.
-- ---------------------------------------------------------------------------

create function public.create_api_token_checked(
  p_user_id uuid,
  p_name text,
  p_prefix text,
  p_token_sha256 text,
  p_scopes text[],
  p_expires_at timestamptz
) returns uuid
language plpgsql security definer set search_path = '' as $$
declare
  v_id uuid;
begin
  perform pg_advisory_xact_lock(hashtext('platoskey.api_tokens'), hashtext(p_user_id::text));

  if exists (select 1 from public.profiles p where p.id = p_user_id and p.banned_at is not null) then
    raise exception 'banned';
  end if;
  if (select count(*) from public.api_tokens t where t.user_id = p_user_id) >= 10 then
    raise exception 'too_many_tokens';
  end if;

  insert into public.api_tokens (user_id, name, prefix, token_sha256, scopes, expires_at)
  values (p_user_id, p_name, p_prefix, p_token_sha256, p_scopes, p_expires_at)
  returning id into v_id;
  return v_id;
end $$;

-- ---------------------------------------------------------------------------
-- Requests: a duplicate (track, donor, recipient) is an upvote on the existing request.
-- The daily cap is counted under a per-user advisory lock, like the token cap.
-- ---------------------------------------------------------------------------

create function public.create_request_checked(
  p_user_id uuid,
  p_track text,
  p_donor_model text,
  p_recipient_model text,
  p_note text,
  p_source_url text
) returns table (request_id uuid, created boolean)
language plpgsql security definer set search_path = '' as $$
declare
  v_id uuid;
  v_created boolean := false;
  v_recent integer;
  v_key uuid;
begin
  perform pg_advisory_xact_lock(hashtext('platoskey.requests'), hashtext(p_user_id::text));

  if exists (select 1 from public.profiles p where p.id = p_user_id and p.banned_at is not null) then
    raise exception 'banned';
  end if;

  select r.id into v_id
    from public.requests r
   where r.track = p_track
     and lower(r.donor_model) = lower(p_donor_model)
     and lower(r.recipient_model) = lower(p_recipient_model);

  if v_id is null then
    select count(*) into v_recent
      from public.requests r
     where r.author_id = p_user_id and r.created_at > now() - interval '24 hours';
    if v_recent >= 20 then
      raise exception 'quota_requests_per_day';
    end if;

    select k.id into v_key
      from public.keys k
     where k.state = 'published'
       and k.track = p_track
       and lower(k.donor_model) = lower(p_donor_model)
       and lower(k.recipient_model) = lower(p_recipient_model)
     order by k.pulls desc, k.created_at
     limit 1;

    insert into public.requests (author_id, track, donor_model, recipient_model, note, source_url, fulfilled_by)
    values (p_user_id, p_track, p_donor_model, p_recipient_model, p_note, p_source_url, v_key)
    on conflict (track, lower(donor_model), lower(recipient_model)) do nothing
    returning id into v_id;

    if v_id is null then
      select r.id into v_id
        from public.requests r
       where r.track = p_track
         and lower(r.donor_model) = lower(p_donor_model)
         and lower(r.recipient_model) = lower(p_recipient_model);
    else
      v_created := true;
    end if;
  end if;

  insert into public.request_votes (request_id, user_id)
  values (v_id, p_user_id)
  on conflict do nothing;

  return query select v_id, v_created;
end $$;

-- ---------------------------------------------------------------------------
-- Row-level security: start from zero privileges, grant the minimum.
-- ---------------------------------------------------------------------------

alter table public.profiles      enable row level security;
alter table public.keys          enable row level security;
alter table public.attestations  enable row level security;
alter table public.requests      enable row level security;
alter table public.request_votes enable row level security;
alter table public.api_tokens    enable row level security;

-- Supabase grants ALL on new public tables to anon and authenticated by default.
revoke all on all tables in schema public from anon, authenticated;
alter default privileges in schema public revoke all on tables from anon, authenticated;

grant select on public.profiles, public.keys, public.attestations, public.requests, public.request_votes
  to anon, authenticated;
grant select on public.published_keys_with_stats, public.requests_with_votes to anon, authenticated;

-- Votes: the only insertable column is request_id; user_id comes from auth.uid().
-- Suspended accounts cannot vote, and their earlier votes are left out of the tally.
grant insert (request_id), delete on public.request_votes to authenticated;

-- Tokens: the hash column is never granted. Rows are created by the API only.
grant select (id, user_id, name, prefix, scopes, expires_at, last_used_at, created_at), delete
  on public.api_tokens to authenticated;

grant all on all tables in schema public to service_role;

create policy profiles_read      on public.profiles      for select using (true);
create policy keys_read          on public.keys          for select using (state = 'published' or owner_id = auth.uid());
create policy attestations_read  on public.attestations  for select using (true);
create policy requests_read      on public.requests      for select using (true);
create policy request_votes_read on public.request_votes for select using (true);
create policy request_votes_vote   on public.request_votes for insert to authenticated with check (
  user_id = auth.uid()
  and exists (select 1 from public.profiles p where p.id = auth.uid() and p.banned_at is null));
create policy request_votes_unvote on public.request_votes for delete to authenticated using (user_id = auth.uid());
create policy api_tokens_own    on public.api_tokens for select to authenticated using (user_id = auth.uid());
create policy api_tokens_revoke on public.api_tokens for delete to authenticated using (user_id = auth.uid());

-- Functions are executable by PUBLIC by default and reachable through /rest/v1/rpc.
revoke all on function public.handle_new_user() from public, anon, authenticated;
revoke all on function public.keys_guard_published() from public, anon, authenticated;
revoke all on function public.keys_sync_requests() from public, anon, authenticated;
revoke all on function public.hosted_bytes_counted(uuid) from public, anon, authenticated;
revoke all on function public.reserve_upload_quota(uuid, bigint) from public, anon, authenticated;
revoke all on function public.check_push_allowed(uuid, text, bigint) from public, anon, authenticated;
revoke all on function public.create_pending_key(uuid, text, jsonb, text, bigint, text, boolean) from public, anon, authenticated;
revoke all on function public.seed_hosted_key(uuid, text, jsonb, text, bigint, text, boolean) from public, anon, authenticated;
revoke all on function public.increment_pulls(uuid) from public, anon, authenticated;
revoke all on function public.upsert_attestation_checked(uuid, uuid, text, double precision, boolean, integer, text, jsonb) from public, anon, authenticated;
revoke all on function public.create_api_token_checked(uuid, text, text, text, text[], timestamptz) from public, anon, authenticated;
revoke all on function public.create_request_checked(uuid, text, text, text, text, text) from public, anon, authenticated;

grant execute on function public.hosted_bytes_counted(uuid) to service_role;
grant execute on function public.reserve_upload_quota(uuid, bigint) to service_role;
grant execute on function public.check_push_allowed(uuid, text, bigint) to service_role;
grant execute on function public.create_pending_key(uuid, text, jsonb, text, bigint, text, boolean) to service_role;
grant execute on function public.seed_hosted_key(uuid, text, jsonb, text, bigint, text, boolean) to service_role;
grant execute on function public.increment_pulls(uuid) to service_role;
grant execute on function public.upsert_attestation_checked(uuid, uuid, text, double precision, boolean, integer, text, jsonb) to service_role;
grant execute on function public.create_api_token_checked(uuid, text, text, text, text[], timestamptz) to service_role;
grant execute on function public.create_request_checked(uuid, text, text, text, text, text) to service_role;
