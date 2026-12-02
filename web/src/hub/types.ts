import type { Evaluation, KeyRow, RequestRow } from '../../shared/card';

/** What a row on the home page needs (the full card is fetched on the key page). */
export type KeyListItem = Pick<
  KeyRow,
  'owner' | 'name' | 'track' | 'donor_model' | 'recipient_model' | 'pulls' | 'reproductions_count'
> & { evaluation: Evaluation; direction: string };

export interface Session {
  userId: string;
  handle: string;
  accessToken: string;
}

export interface TokenRow {
  id: string;
  name: string;
  prefix: string;
  scopes: string[];
  expires_at: string;
  last_used_at: string | null;
  created_at: string;
}

export class ApiError extends Error {
  constructor(readonly status: number, readonly code: string, message: string, readonly details: string[] = []) {
    super(message);
  }
}

/**
 * The site's only door to data. Two implementations:
 *   live   - Supabase (reads, votes, GitHub sign-in) plus /api/v1 for everything else;
 *   static - the registry snapshot bundled at build time. Read-only.
 */
export interface Hub {
  readonly mode: 'live' | 'static';
  /** Static mode: date of the bundled registry snapshot. */
  readonly snapshotDate: string | null;

  listKeys(): Promise<KeyListItem[]>;
  getKey(owner: string, name: string): Promise<KeyRow | null>;
  listRequests(): Promise<RequestRow[]>;
  /** URL of the raw Key Card, or null when it has to be generated in the browser. */
  cardUrl(owner: string, name: string): string | null;

  // Everything below needs a live hub; the static implementation rejects.
  getSession(): Session | null;
  onSession(listener: (session: Session | null) => void): () => void;
  signIn(): Promise<void>;
  signOut(): Promise<void>;
  myVotes(): Promise<Set<string>>;
  vote(requestId: string): Promise<void>;
  unvote(requestId: string): Promise<void>;
  listTokens(): Promise<TokenRow[]>;
  /** Authenticated call to /api/v1. */
  api<T>(method: 'POST' | 'DELETE', path: string, body?: unknown): Promise<T>;
}
