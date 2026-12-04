# Deploy and cost safety

> **Note:** This runbook covers the optional self-hosted hub backend (`web/functions/` + `supabase/`), which is **not deployed** for the static benchmark site at `https://platoskey.ulukaya.dev`. Any references below to `platoskey.dev` or `dl.platoskey.dev` are placeholders for your own self-hosted domain, not live services.

How to take a self-hosted hub live on Supabase + Cloudflare, and what keeps the bill at the
Workers Paid fee ($5/month) even under abuse. Work top to bottom; each step ends with a
check.

## What runs where

| Piece | Service | Cost driver | Ceiling |
|---|---|---|---|
| Site (`web/dist`) | Cloudflare Pages static assets | none: static requests are free and unlimited | none needed |
| API (`/api/v1/*`) | Pages Functions (billed as Workers) | requests, CPU | WAF rate limit, Workers spending limit (Workers usage only, see section 6) |
| Database, auth | Supabase (Postgres, GitHub OAuth, RLS) | plan quota | free plan has no overage |
| Uploads in flight | R2 bucket `platoskey-incoming` (private) | storage, Class A writes | 24 h lifecycle, 5 pushes and 500 MiB per user per day |
| Published weights | R2 bucket `platoskey-public` on `dl.platoskey.dev` | storage, Class B reads | 8 GiB breaker in Postgres, edge cache |
| Downloads | Cloudflare cache in front of R2, no Worker | none: egress is free, cache hits never reach R2 | Cache Rule |

Cloudflare has no account-wide hard cap. The ceilings below are what stand in for one.

## Hard ceilings and where they live

| Ceiling | Value | Enforced by |
|---|---|---|
| Global hosted storage | 8 GiB (8,589,934,592 bytes), inside R2's 10 GB free tier | `reserve_upload_quota` in Postgres, under an advisory lock; `seed_hosted_key` for the seed script, under the same lock |
| Pushes per user | 5 per rolling 24 h. Every reservation counts, including one replaced by a later push of the same name | same function |
| Hosted bytes per user | 500 MiB per rolling 24 h, replaced reservations included | same function |
| File size | 512 MiB (also Cloudflare's cacheable-object limit on Free) | API, `keys.artifact_bytes` check constraint |
| Upload window | presigned PUT valid 10 minutes, one size, one object | SigV4 signed `content-length` + `content-type` |
| Abandoned uploads | deleted after 24 h | R2 lifecycle rule |
| Unpublished reservations (pending or abandoned) | count against the 8 GiB breaker for 24 hours, the same day the lifecycle rule gives their object; without limit once `/finalize` has started copying them to the public bucket | `hosted_bytes_counted` |
| Access tokens per user | 10 | `create_api_token_checked`, under a per-user advisory lock |
| New requests per user | 20 per rolling 24 h | `create_request_checked`, under a per-user advisory lock |
| Hosted uploads on/off | `HOSTED_UPLOADS` must equal `on` | API (`503 uploads_disabled` otherwise) |
| API request rate | 20 requests per 10 s per IP | Cloudflare rate limiting rule |
| Worker spend | $1 of Workers usage per month; does not cover R2 and can overshoot slightly | Cloudflare Workers spending limit |

Changing a quota means changing the SQL function (and `web/functions/api/v1/_lib/limits.ts`,
which only repeats the numbers for error messages).

A reservation id is never reused. Pushing a name again while its upload is still pending
marks the old row `abandoned` and creates a new row with a new id and its own object in
the incoming bucket. The abandoned row stays in `keys` because it is the accounting: it
keeps counting as a push, as hosted bytes for its owner, and against the breaker until
the lifecycle rule has had its 24 hours to delete the object.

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
curl -s -X POST "$SUPABASE_URL/rest/v1/rpc/seed_hosted_key" -H "apikey: $ANON" \
  -H 'Content-Type: application/json' -d '{}'                                 # permission denied
```

The same attacks, and about twenty more, run against the migration on every
`npm test` (`web/tests/schema.test.ts`, real Postgres via PGlite).

## 2. R2

1. Create two buckets: `platoskey-incoming` and `platoskey-public`.
2. `platoskey-incoming` → Settings → Object lifecycle rules: delete objects after
   **1 day**, and abort incomplete multipart uploads after **1 day**. Keep it private.
   No CORS policy is needed (uploads come from the CLI, not from browsers).
   The database counts an unpublished reservation against the 8 GiB breaker for exactly
   this long. If you lengthen the rule, lengthen the `24 hours` in
   `hosted_bytes_counted` with it; never make the rule longer than the SQL window.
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

**These rules protect the `platoskey.dev` zone only.** WAF rules, rate limiting rules and
cache rules are zone features. A Pages project is also reachable at
`<project>.pages.dev` and at one `<hash>.<project>.pages.dev` hostname per preview
deployment, and requests to those hostnames never pass through this zone: no rate limit,
no method rule. Section 5 closes both doors. Do not go live before it is done.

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

- `public/_routes.json` limits Functions to `/api/v1/*`, the only prefix the router
  serves, so page views and probes of other `/api/` paths never invoke (or bill) one.
- `public/_headers` sets the site CSP. Its `connect-src` allows `https://*.supabase.co`;
  edit it if the project uses a custom Supabase domain.

Start with `HOSTED_UPLOADS` unset. Browsing, pulls, Hugging Face links, requests and
votes all work on the Workers Free plan. Switch to **Workers Paid** and set
`HOSTED_UPLOADS=on` when you want hosted pushes: `/finalize` stream-copies up to 512 MiB.

### Close the hostnames the WAF does not see

The API must be reachable through `platoskey.dev` and nowhere else.

1. **Custom domain.** Pages project → Custom domains → add `platoskey.dev`.
2. **Send the production `pages.dev` hostname to the custom domain.** Cloudflare's
   documented way is a Bulk Redirect (account level, so it applies to a hostname outside
   your zone), described in
   [Redirecting *.pages.dev to a Custom Domain](https://developers.cloudflare.com/pages/how-to/redirect-to-custom-domain/):
   Bulk Redirects → create a list with one entry, then a rule that enables the list.

   | Field | Value |
   |---|---|
   | Source URL | `<project>.pages.dev` |
   | Target URL | `https://platoskey.dev` |
   | Status | 301 |
   | Preserve query string | on |
   | Subpath matching | on |
   | Preserve path suffix | on |
   | Include subdomains | off (see below) |

   Cloudflare's guide also turns on "Include subdomains". With it on, every preview
   URL (`<hash>.<project>.pages.dev`) redirects to production as well: the strictest
   setting, and the right one if you never look at previews. With it off, previews stay
   usable and step 3 is what protects them, so step 3 is then mandatory.
3. **Put preview deployments behind Cloudflare Access.** Pages project → Settings →
   General → **Enable access policy**. This creates an Access application for
   `*.<project>.pages.dev`, so every preview URL asks for a login before a request
   reaches a Function. Select **Manage** on it and restrict the policy to your own
   email. Leave the application on the wildcard: do not extend Access to the bare
   `<project>.pages.dev` (step 2 already redirects it, and Cloudflare's
   [known issues](https://developers.cloudflare.com/pages/platform/known-issues/#enable-access-on-your-pagesdev-domain)
   note that doing so makes the Access login appear, and fail, for visitors of the
   custom domain unless that domain gets its own Access application).
4. Preview deployments run with the **Preview** environment's variables and bindings.
   Leave the Preview environment without `SUPABASE_SERVICE_ROLE_KEY`, R2 credentials and
   R2 bindings, or point it at a separate throwaway project and buckets. A preview build
   of an unreviewed branch must not hold the production service-role key.

Check, from a machine that is not logged in to Cloudflare:

```bash
curl -sI "https://<project>.pages.dev/api/v1/keys" | head -3      # 301, location: https://platoskey.dev/api/v1/keys
curl -sI "https://<any-preview-hash>.<project>.pages.dev/api/v1/keys" | head -3   # 302 to <team>.cloudflareaccess.com (or the 301 above)
curl -s "https://platoskey.dev/api/v2/x" | head -c 15              # <!doctype html>: static assets answered, no Function ran
curl -s "https://platoskey.dev/api/v1/nope"                        # {"error":{"code":"not_found",...}}: the Function
```

## 6. Billing guards

1. **Workers spending limit** (Manage Account → Billing → Spend Management → Workers):
   **$1**. At the limit Cloudflare rejects Worker invocations, so the API stops; the
   static site and downloads keep working. It excludes the $5 plan fee and resets each
   billing period. Know its scope, as Cloudflare documents it in
   [Spending limits](https://developers.cloudflare.com/workers/platform/spend-management/):
   - It covers **Workers usage only**: requests and CPU time across all Workers (and
     Pages Functions) in the account, after included usage. R2, Workers KV, Durable
     Objects and other products "have separate charges" and the limit "does not apply to
     those charges". Reaching it stops the API (visitors get error `1103`), and with it
     new uploads, but objects already in R2 keep accruing storage and cache misses on
     downloads keep causing R2 reads.
   - It is **"not an exact maximum bill"**. Usage reporting and blocking take time, so
     usage can continue for a while after the threshold is reached. Treat $1 as
     "about $1".
   - It is account-wide: any other Worker in the same account spends from the same $1,
     and can take this API down by reaching it.
2. **Budget alert** (Manage Account → Billing → Billable Usage → Create budget alert):
   threshold **$1**. Budget alerts count usage-based spend only, so $1 of usage is a $6
   invoice. The alert is an email, not a stop, and fires the day after.
3. R2 has no spending limit, and the Workers limit above does not reach it. Its exposure
   is bounded only by construction: the storage breaker, the lifecycle rule, the cache
   rule and the WAF rules above.
4. Supabase: the Free plan cannot bill overage. On Pro, keep the Spend Cap enabled.

## 7. Seed and verify

```bash
# Plan only (no credentials needed)
python3 supabase/seed_from_registry.py

# Apply. Keys whose objects are not downloadable yet are inserted as pending and the
# script prints the upload command for each; upload, then run it again to publish.
SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python3 supabase/seed_from_registry.py --owner platoskey
```

The script publishes a key only after downloading its object from `dl.platoskey.dev`
and checking the bytes against the card's SHA-256. A response with the right
`Content-Length` is not enough. Every key goes through the `seed_hosted_key` database
function, which skips the per-user daily quota but enforces the 8 GiB breaker under the
same lock as a push: a key that would cross the ceiling is refused and reported. The
printed upload commands are shell-quoted and safe to paste.

Seeding counts as pushes: after seeding more than five keys, the owner account cannot
push through the API for 24 hours.

**Verify the 8 GiB breaker on the live database** (runs in one transaction and rolls back):

```bash
psql "$SUPABASE_DB_URL" -v ON_ERROR_STOP=1 -f supabase/verify_breaker.sql
# NOTICE:  ok: circuit breaker refused byte 8589934593
```

Current usage against the breaker:

```sql
select public.hosted_bytes_counted() as counted_bytes,
       8589934592 - public.hosted_bytes_counted() as headroom_bytes;
```

### Reclaiming storage

`/finalize` never deletes from `platoskey-public`. Objects there are named by content,
so two keys with the same weights share one object, and a request that lost a race must
not delete what the winner just published. The price is that an object can be left
behind with no published key pointing at it: a finalize copied it and then lost (the
name was pushed again mid-copy), or the request died between the copy and the database
update. Such an object is never invisible to the breaker: `/finalize` stamps
`copy_started_at` on the reservation before it copies, and a stamped, unpublished
reservation counts against the 8 GiB until you clear it. Nothing leaks, but headroom
shrinks until you reclaim it. Do this when headroom is low, or monthly:

```sql
-- Leftover candidates: a copy was started, the row was never published, and no
-- published key (and no upload still in flight) uses the same content.
select k.id, k.artifact_sha256, k.artifact_bytes, k.state, k.created_at
from public.keys k
where k.hosted and k.state in ('pending', 'abandoned') and k.copy_started_at is not null
  and k.created_at < now() - interval '2 hours'
  and not exists (select 1 from public.keys p where p.artifact_sha256 = k.artifact_sha256 and p.state = 'published')
  and not exists (select 1 from public.keys q where q.artifact_sha256 = k.artifact_sha256 and q.id <> k.id
                    and q.state = 'pending' and q.created_at > now() - interval '2 hours');
```

For each row: delete `sha256/<artifact_sha256>.safetensors` from `platoskey-public`
(`npx wrangler r2 object delete platoskey-public/sha256/<hash>.safetensors --remote`),
then release the bytes:

```sql
update public.keys set copy_started_at = null where id = '<id>';
```

A stamped row whose content *is* used by a published key holds no extra object; release
it with the same `update` and delete nothing. A stamped row can also have no object at
all (the copy was refused because the upload failed its SHA-256 check): the stamp is
set before the copy and deliberately never cleared by the API, so the worst case is
headroom held for nothing, never storage the breaker cannot see. The delete is then a
no-op and the `update` releases the bytes.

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
  million. It requires a signed-in GitHub account, which can be suspended. A replay
  cannot change what gets published: `/finalize` reads the object for the copy only if
  its ETag is still the one whose header it inspected, and requires the copied stream
  to begin with those exact header bytes (`409 upload_changed` otherwise).
- **Whether R2 enforces a signed `content-length` on presigned PUTs is not confirmed
  here.** `/finalize` checks the stored size and SHA-256 regardless, and rejects and
  deletes anything else, so a mismatch can waste a slot but cannot publish.
- **The budget alert is not a cap**, and R2 has no cap. The Workers spending limit
  covers Workers usage only and can overshoot slightly. The ceilings above bound R2
  usage by construction; nothing bounds it by dollars.
- **The WAF sees only the `platoskey.dev` zone.** The `pages.dev` hostnames are closed by
  the redirect and the Access policy in section 5, not by any rule in section 4.
- **Attestations are signed claims.** The hub runs no model code and cannot check a
  reported score. Handles are shown. A moderator revokes one with
  `update attestations set revoked_at = now() where key_id = '...' and user_id = '...';`
  and the attester cannot undo that by submitting again.
- **"Lookups" are not downloads.** The counter on a key page counts metadata
  resolutions by the CLI; downloads are served from cache and are not counted.
- **Handles are captured at first sign-in.** A GitHub rename does not propagate; fix it
  by hand in `profiles`.
