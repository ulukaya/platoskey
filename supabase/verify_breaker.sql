-- Proves the 8 GiB global storage circuit breaker on a real database, then rolls back.
--
--   psql "$SUPABASE_DB_URL" -v ON_ERROR_STOP=1 -f supabase/verify_breaker.sql
--
-- Inside one transaction it pretends 16 x 512 MiB (exactly 8 GiB) are already published,
-- asks for one more byte, and expects reserve_upload_quota to refuse with
-- 'global_storage_full'. Nothing is committed. Expected output ends with:
--   NOTICE:  ok: circuit breaker refused byte 8589934593
-- Needs at least one profile (sign in to the hub once first).

begin;

do $$
begin
  if not exists (select 1 from public.profiles) then
    raise exception 'no profiles yet: sign in to the hub once, then run this again';
  end if;
end $$;

insert into public.keys (owner_id, name, card, artifact_sha256, artifact_bytes, artifact_url, hosted, state)
select
  (select id from public.profiles order by handle limit 1),
  'breaker-probe-' || n,
  '{"track": "llm", "donor": {"model_id": "probe/donor"}, "recipient": {"model_id": "probe/recipient"}}'::jsonb,
  repeat('0', 64),
  536870912,
  'https://dl.platoskey.dev/sha256/breaker-probe.safetensors',
  true,
  'published'
from generate_series(1, 16) as n;

do $$
declare
  v_refused boolean := false;
begin
  begin
    perform public.reserve_upload_quota((select id from public.profiles order by handle limit 1), 1);
  exception when others then
    if sqlerrm <> 'global_storage_full' then
      raise;
    end if;
    v_refused := true;
  end;
  if not v_refused then
    raise exception 'CIRCUIT BREAKER DID NOT TRIP: a reservation past 8 GiB was accepted';
  end if;
  raise notice 'ok: circuit breaker refused byte 8589934593';
end $$;

rollback;
