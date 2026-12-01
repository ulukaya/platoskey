// Hard limits. The quota numbers are enforced in Postgres
// (supabase/migrations/0001_initial_hub.sql); they are repeated here for error messages
// and for checks that can fail fast before a database round trip.

export const MAX_FILE_BYTES = 512 * 1024 * 1024;
export const MAX_HEADER_BYTES = 64 * 1024;
export const MAX_TENSORS = 64;
export const ALLOWED_DTYPES: Readonly<Record<string, number>> = { F16: 2, BF16: 2, F32: 4, F64: 8 };

export const MAX_CARD_BYTES = 64 * 1024;
export const MAX_BODY_BYTES = 256 * 1024;

export const PUSHES_PER_DAY = 5;
export const BYTES_PER_DAY = 500 * 1024 * 1024;
export const GLOBAL_STORAGE_BYTES = 8 * 1024 * 1024 * 1024;

export const PRESIGN_TTL_SECONDS = 600;
/**
 * A pending row can be finalized for this long. Postgres keeps counting it against the
 * storage breaker for 24 hours, the lifetime of an object in the incoming bucket.
 */
export const RESERVATION_TTL_SECONDS = 50 * 60;

export const TOKEN_TTL_DAYS = 90;
export const MAX_TOKENS_PER_USER = 10;
export const MIN_GITHUB_ACCOUNT_AGE_DAYS = 30;

/** Attested score must fall inside the card's 95% CI; without a CI, within this tolerance. */
export const ATTEST_ABS_TOLERANCE = 0.02;
export const ATTEST_REL_TOLERANCE = 0.05;
