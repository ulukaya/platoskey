import type { BucketLike, R2Credentials } from './r2';
import type { Db, SupabaseEnv } from './supabase';

/** Bindings and variables configured on the Pages project (see docs/DEPLOY_AND_COST_SAFETY.md). */
export interface Env extends SupabaseEnv, R2Credentials {
  /** Private bucket that presigned uploads land in. 24-hour lifecycle rule. */
  INCOMING: BucketLike;
  /** Public bucket behind the download domain. Written only by /finalize. */
  PUBLIC: BucketLike;
  /** e.g. https://dl.platoskey.dev */
  DOWNLOAD_ORIGIN: string;
  /**
   * Manual kill switch for hosted uploads. Anything other than "on" refuses new uploads
   * (503) while pulls, Hugging Face links, votes and attestations keep working.
   */
  HOSTED_UPLOADS?: string;
  /** Optional: raises the GitHub API rate limit for account-age lookups. */
  GITHUB_TOKEN?: string;
}

/** Everything a handler needs; tests replace db, fetch, now and the buckets. */
export interface Ctx {
  request: Request;
  url: URL;
  env: Env;
  db: Db;
  fetch: typeof fetch;
  now: () => Date;
  waitUntil: (promise: Promise<unknown>) => void;
}
