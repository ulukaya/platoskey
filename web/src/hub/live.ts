// Live mode: read straight from Supabase with the anon key (row-level security decides
// what is visible), vote through RLS, and send every other write to /api/v1 with the
// GitHub session's access token.
import { createClient } from '@supabase/supabase-js';
import type { Session as SupabaseSession } from '@supabase/supabase-js';
import type { KeyRow, RequestRow } from '../../shared/card';
import { ApiError } from './types';
import type { Hub, KeyListItem, Session, TokenRow } from './types';

const LIST_COLUMNS = 'owner,name,track,donor_model,recipient_model,pulls,reproductions_count,evaluation:card->evaluation,direction:card->>direction';

function toSession(session: SupabaseSession | null): Session | null {
  const handle = session?.user.user_metadata?.user_name;
  if (!session || typeof handle !== 'string') return null;
  return { userId: session.user.id, handle, accessToken: session.access_token };
}

export function createLiveHub(supabaseUrl: string, anonKey: string): Hub {
  const supabase = createClient(supabaseUrl, anonKey, {
    auth: { flowType: 'pkce', persistSession: true, detectSessionInUrl: true },
  });
  let current: Session | null = null;
  const listeners = new Set<(session: Session | null) => void>();
  supabase.auth.onAuthStateChange((_event, session) => {
    current = toSession(session);
    listeners.forEach((listener) => listener(current));
  });

  function unwrap<T>(result: { data: T | null; error: { message: string } | null }): T {
    if (result.error) throw new Error(result.error.message);
    return result.data as T;
  }

  const requireSession = () => {
    if (!current) throw new Error('Sign in with GitHub first.');
    return current;
  };

  return {
    mode: 'live',
    snapshotDate: null,

    async listKeys() {
      return unwrap(await supabase.from('published_keys_with_stats').select(LIST_COLUMNS)
        .order('pulls', { ascending: false }).order('created_at', { ascending: false }).limit(1000)) as unknown as KeyListItem[];
    },

    async getKey(owner, name) {
      return unwrap(await supabase.from('published_keys_with_stats').select('*')
        .ilike('owner', owner.replace(/[\\%_]/g, (ch) => `\\${ch}`)).eq('name', name).maybeSingle()) as KeyRow | null;
    },

    async listRequests() {
      return unwrap(await supabase.from('requests_with_votes').select('*')
        .order('votes', { ascending: false }).order('created_at', { ascending: true }).limit(500)) as RequestRow[];
    },

    cardUrl: (owner, name) => `/api/v1/keys/${encodeURIComponent(owner)}/${encodeURIComponent(name)}.card.json`,

    getSession: () => current,
    onSession(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },

    async signIn() {
      const { error } = await supabase.auth.signInWithOAuth({
        provider: 'github',
        options: { redirectTo: window.location.origin + window.location.pathname },
      });
      if (error) throw new Error(error.message);
    },

    async signOut() {
      const { error } = await supabase.auth.signOut();
      if (error) throw new Error(error.message);
    },

    async myVotes() {
      if (!current) return new Set();
      const rows = unwrap(await supabase.from('request_votes').select('request_id').eq('user_id', current.userId)) as Array<{ request_id: string }>;
      return new Set(rows.map((row) => row.request_id));
    },

    async vote(requestId) {
      requireSession();
      // user_id is filled in by the database from the session; it cannot be chosen here.
      const { error } = await supabase.from('request_votes').insert({ request_id: requestId });
      if (error && error.code !== '23505') throw new Error(error.message);
    },

    async unvote(requestId) {
      const session = requireSession();
      unwrap(await supabase.from('request_votes').delete().eq('request_id', requestId).eq('user_id', session.userId));
    },

    async listTokens() {
      requireSession();
      return unwrap(await supabase.from('api_tokens')
        .select('id,name,prefix,scopes,expires_at,last_used_at,created_at').order('created_at', { ascending: false })) as TokenRow[];
    },

    async api<T>(method: 'POST' | 'DELETE', path: string, body?: unknown): Promise<T> {
      const session = requireSession();
      const response = await fetch(`/api/v1${path}`, {
        method,
        headers: {
          Authorization: `Bearer ${session.accessToken}`,
          ...(body === undefined ? {} : { 'Content-Type': 'application/json' }),
        },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
      const payload = await response.json().catch(() => null) as { error?: { code?: string; message?: string; details?: string[] } } | null;
      if (!response.ok) {
        throw new ApiError(response.status, payload?.error?.code ?? 'error', payload?.error?.message ?? `Request failed (${response.status}).`, payload?.error?.details);
      }
      return payload as T;
    },
  };
}
