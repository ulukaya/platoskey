# Deploy and cost safety

How to take the hub live on Supabase + Cloudflare, and what keeps the bill at the
Workers Paid fee ($5/month) even under abuse. Work top to bottom; each step ends with a
check.

## What runs where

| Piece | Service | Cost driver | Ceiling |
|---|---|---|---|
| Site (`web/dist`) | Cloudflare Pages static assets | none: static requests are free and unlimited | none needed |
| API (`/api/v1/*`) | Pages Functions (billed as Workers) | requests, CPU | WAF rate limit, Workers spending limit |
| Database, auth | Supabase (Postgres, GitHub OAuth, RLS) | plan quota | free plan has no overage |
| Uploads in flight | R2 bucket `platoskey-incoming` (private) | storage, Class A writes | 24 h lifecycle, 5 pushes and 500 MiB per user per day |
| Published weights | R2 bucket `platoskey-public` on `dl.platoskey.dev` | storage, Class B reads | 8 GiB breaker in Postgres, edge cache |
| Downloads | Cloudflare cache in front of R2, no Worker | none: egress is free, cache hits never reach R2 | Cache Rule |

Cloudflare has no account-wide hard cap. The ceilings below are what stand in for one.

## Hard ceilings and where they live

| Ceiling | Value | Enforced by |
|---|---|---|
| Global hosted storage | 8 GiB (8,589,934,592 bytes), inside R2's 10 GB free tier | `reserve_upload_quota` in Postgres, under an advisory lock |
| Pushes per user | 5 per rolling 24 h | same function |
| Hosted bytes per user | 500 MiB per rolling 24 h | same function |
| File size | 512 MiB (also Cloudflare's cacheable-object limit on Free) | API, `keys.artifact_bytes` check constraint |
| Upload window | presigned PUT valid 10 minutes, one size, one object | SigV4 signed `content-length` + `content-type` |
| Abandoned uploads | deleted after 24 h | R2 lifecycle rule |
| Abandoned reservations | stop counting after 1 hour | `reserve_upload_quota` |
| Hosted uploads on/off | `HOSTED_UPLOADS` must equal `on` | API (`503 uploads_disabled` otherwise) |
| API request rate | 20 requests per 10 s per IP | Cloudflare rate limiting rule |
| Worker spend | $1 of usage per month | Cloudflare Workers spending limit |

Changing a quota means changing the SQL function (and `web/functions/api/v1/_lib/limits.ts`,
which only repeats the numbers for error messages).

## 1. Supabase

1. Create a project. Note the project URL, the anon key and the service-role key.
2. Apply the schema in one transaction:

   ```bash
   psql "$SUPABASE_DB_URL" -v ON_ERROR_STOP=1 -1 -f supabase/migrations/0001_initial_hub.sql
   ```

3. GitHub sign-in. Create a GitHub OAuth App with callback
   `https://<project-ref>.supabase.co/auth/v1/callback`, then in Supabase:
   - Authentication → Providers → GitHub: enable, paste client ID and secret.
   - Authentication → Providers → Email: disable. Only GitHub identities get a profile,
     so other sign-in methods would create accounts that can do nothing.
   - Authentication → URL Configuration: Site URL `https://platoskey.dev`, redirect URL
     `https://platoskey.dev/**`.
4. Sign in to the site once with the GitHub account that will own the seeded keys
   (default handle `platoskey`). The signup trigger creates its profile.

Check, with the anon key (each must be refused):

```bash
curl -s -X POST "$SUPABASE_URL/rest/v1/keys" -H "apikey: $ANON" -H "Authorization: Bearer $ANON" \
  -H 'Content-Type: application/json' -d '{"name":"x"}'                      # permission denied
curl -s "$SUPABASE_URL/rest/v1/api_tokens?select=token_sha256" -H "apikey: $ANON"   # permission denied
curl -s -X POST "$SUPABASE_URL/rest/v1/rpc/reserve_upload_quota" -H "apikey: $ANON" \
  -H 'Content-Type: application/json' -d '{"p_user_id":"00000000-0000-0000-0000-000000000000","p_bytes":1}'  # permission denied
```

The same attacks, and about twenty more, run against the migration on every
`npm test` (`web/tests/schema.test.ts`, real Postgres via PGlite).

## 2. R2

1. Create two buckets: `platoskey-incoming` and `platoskey-public`.
2. `platoskey-incoming` → Settings → Object lifecycle rules: delete objects after
   **1 day**, and abort incomplete multipart uploads after **1 day**. Keep it private.
   No CORS policy is needed (uploads come from the CLI, not from browsers).
3. `platoskey-public` → Settings → Public access → Custom Domains: connect
   `dl.platoskey.dev`. Leave the `r2.dev` development URL **disabled** (it bypasses
   cache and WAF).
4. Create an R2 API token: permission **Object Read & Write**, scoped to
   **`platoskey-incoming` only**. Its access key ID and secret are what the API uses to
   presign uploads. It cannot touch the public bucket; only the Pages binding can.

Check: `npx wrangler r2 bucket lifecycle list platoskey-incoming` shows the 1-day rule.

## 3. Download domain: cache and headers

All in the `platoskey.dev` zone.

**Cache Rule** (Caching → Cache Rules → Create rule). Without it nothing is cached:
`.safetensors` is not one of Cloudflare's default cached extensions, so every download
would be a billable R2 Class B read.

| Field | Value |
|---|---|
| Rule name | `dl immutable` |
| When incoming requests match | `(http.host eq "dl.platoskey.dev")` |
| Cache eligibility | Eligible for cache (this is "Cache Everything") |
| Edge TTL | Ignore cache-control header and use this TTL: **1 year** |
| Browser TTL | Override origin and use this TTL: **1 year** |

Objects are content-addressed (`/sha256/<hash>.safetensors`) and never change, so a
one-year immutable TTL is safe. Also turn on Caching → Tiered Cache → **Smart Tiered
Cache** (free): edge misses then go to one upper-tier cache instead of to R2.

**Response headers** (Rules → Transform Rules → Modify Response Header), same match
expression, set static:

| Header | Value |
|---|---|
| `X-Content-Type-Options` | `nosniff` |
| `Content-Security-Policy` | `sandbox` |

`/finalize` already stores every object with `Content-Type: application/octet-stream`,
`Content-Disposition: attachment` and `Cache-Control: public, max-age=31536000, immutable`.
Never set a cookie on `.platoskey.dev`.

Check, after the first key is published (run twice; the second must be a `HIT`):

```bash
curl -sI "https://dl.platoskey.dev/sha256/<hash>.safetensors" | \
  grep -iE 'cf-cache-status|content-disposition|x-content-type-options|content-security-policy|cache-control'
```

## 4. WAF

Free plans get one rate limiting rule (path match only, counted per IP, 10-second
period). Both hosts are in one zone and their paths do not overlap, so one rule covers
the API and the download path.

**Rate limiting rule** (Security → WAF → Rate limiting rules):

| Field | Value |
|---|---|
| If incoming requests match | `(starts_with(http.request.uri.path, "/api/v1/") or starts_with(http.request.uri.path, "/sha256/"))` |
| With the same characteristics | IP |
| When rate exceeds | **20 requests per 10 seconds** |
| Then | Block, for 10 seconds |

**Custom rules** (Security → WAF → Custom rules, action Block):

1. `dl only serves keys`. Random paths and cache-busting query strings would each cost
   an R2 read; a valid path is exactly 84 characters.

   ```
   (http.host eq "dl.platoskey.dev" and (
     not http.request.method in {"GET" "HEAD"}
     or http.request.uri.query ne ""
     or not starts_with(http.request.uri.path, "/sha256/")
     or not ends_with(http.request.uri.path, ".safetensors")
     or len(http.request.uri.path) ne 84))
   ```

2. `api methods`.

   ```
   (starts_with(http.request.uri.path, "/api/v1/") and not http.request.method in {"GET" "POST" "DELETE"})
   ```

Leave **Bot Fight Mode off**, or confirm `platoskey pull` still works after enabling it:
it challenges non-browser clients, and the CLI is one.

Check: `for i in $(seq 40); do curl -s -o /dev/null -w '%{http_code}\n' https://platoskey.dev/api/v1/keys; done | sort | uniq -c`
shows `429` responses after the first 20.

## 5. Pages project

- Root directory `web`, build command `npm run build`, output directory `dist`.
  The build reads `registry/index.json` and `spec/` from the repository and fails
  without them (there is no sample data).
- Build environment: `NODE_VERSION=22`, `VITE_SUPABASE_URL`, `VITE_SUPABASE_ANON_KEY`.
  With both `VITE_` variables set the site reads live from Supabase; without them it
  ships the read-only registry snapshot.
- Functions → R2 bindings: `INCOMING` → `platoskey-incoming`, `PUBLIC` → `platoskey-public`.
- Functions → variables:

  | Name | Value | Secret |
  |---|---|---|
  | `SUPABASE_URL` | project URL | no |
  | `SUPABASE_ANON_KEY` | anon key | no |
  | `SUPABASE_SERVICE_ROLE_KEY` | service-role key | **yes** |
  | `R2_ACCOUNT_ID` | Cloudflare account ID | no |
  | `R2_INCOMING_BUCKET` | `platoskey-incoming` | no |
  | `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` | token from step 2.4 | **yes** |
  | `DOWNLOAD_ORIGIN` | `https://dl.platoskey.dev` | no |
  | `HOSTED_UPLOADS` | `on` to accept uploads; anything else refuses them | no |
  | `GITHUB_TOKEN` | optional, raises the GitHub rate limit for account-age checks | yes |

- `public/_routes.json` limits Functions to `/api/*`, so page views never invoke one.
- `public/_headers` sets the site CSP. Its `connect-src` allows `https://*.supabase.co`;
  edit it if the project uses a custom Supabase domain.

Start with `HOSTED_UPLOADS` unset. Browsing, pulls, Hugging Face links, requests and
votes all work on the Workers Free plan. Switch to **Workers Paid** and set
`HOSTED_UPLOADS=on` when you want hosted pushes: `/finalize` stream-copies up to 512 MiB.

## 6. Billing guards

1. **Workers spending limit** (Manage Account → Billing → Spend Management → Workers):
   **$1**. At the limit Cloudflare rejects Worker invocations, so the API stops; the
   static site and downloads keep working. It excludes the $5 plan fee and resets each
   billing period.
2. **Budget alert** (Manage Account → Billing → Billable Usage → Create budget alert):
   threshold **$1**. Budget alerts count usage-based spend only, so $1 of usage is a $6
   invoice. The alert is an email, not a stop, and fires the day after.
3. R2 has no spending limit. Its exposure is bounded by the storage breaker, the
   lifecycle rule, the cache rule and the WAF rules above.
4. Supabase: the Free plan cannot bill overage. On Pro, keep the Spend Cap enabled.

## 7. Seed and verify

```bash
# Plan only (no credentials needed)
python3 supabase/seed_from_registry.py

# Apply. Keys whose objects are not downloadable yet are inserted as pending and the
# script prints the upload command for each; upload, then run it again to publish.
SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python3 supabase/seed_from_registry.py --owner platoskey
```

Seeding counts as pushes: after seeding more than five keys, the owner account cannot
push through the API for 24 hours.

**Verify the 8 GiB breaker on the live database** (runs in one transaction and rolls back):

```bash
psql "$SUPABASE_DB_URL" -v ON_ERROR_STOP=1 -f supabase/verify_breaker.sql
# NOTICE:  ok: circuit breaker refused byte 8589934593
```

Current usage against the breaker:

```sql
select coalesce(sum(artifact_bytes), 0) as counted_bytes,
       8589934592 - coalesce(sum(artifact_bytes), 0) as headroom_bytes
from public.keys
where hosted and (state = 'published' or (state = 'pending' and created_at > now() - interval '1 hour'));
```

End to end, from a clean machine (after the CLI commands are wired in):
`platoskey pull platoskey/<name>` must report a matching SHA-256 and a passing fixture.

## Under attack

In order of cost and reach:

1. Unset `HOSTED_UPLOADS` and redeploy: uploads stop, everything else keeps working.
2. Suspend an account: `update profiles set banned_at = now() where handle = '...';`
   The API refuses it, and its keys and attestations disappear from the public views.
3. Remove a key: `update keys set state = 'removed' where id = '...';` then delete
   `sha256/<hash>.safetensors` from `platoskey-public` if no other published key uses it.
4. Tighten the rate limiting rule, or add a custom rule that blocks the offending ASN or country.

## Known limits

- **A presigned URL can be replayed until it expires.** For 10 minutes its holder can
  PUT the same object again. Storage does not grow (same key, same signed length), but
  each PUT is an R2 Class A operation: 1 million a month are free, then $4.50 per
  million. It requires a signed-in GitHub account, which can be suspended.
- **Whether R2 enforces a signed `content-length` on presigned PUTs is not confirmed
  here.** `/finalize` checks the stored size and SHA-256 regardless, and rejects and
  deletes anything else, so a mismatch can waste a slot but cannot publish.
- **The budget alert is not a cap**, and R2 has no cap. The ceilings above bound R2
  usage by construction; nothing bounds it by dollars.
- **Attestations are signed claims.** The hub runs no model code and cannot check a
  reported score. Handles are shown and attestations can be revoked.
- **Handles are captured at first sign-in.** A GitHub rename does not propagate; fix it
  by hand in `profiles`.
