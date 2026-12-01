// Picks the data mode once. Each mode is its own chunk, so a live deployment does not
// ship the registry snapshot and a static preview does not ship the Supabase client.
import { useEffect, useState } from 'react';
import type { Hub, Session } from './types';

const supabaseUrl = import.meta.env.VITE_SUPABASE_URL?.trim();
const anonKey = import.meta.env.VITE_SUPABASE_ANON_KEY?.trim();

export const hubReady: Promise<Hub> = supabaseUrl && anonKey
  ? import('./live').then((module) => module.createLiveHub(supabaseUrl, anonKey))
  : import('./static').then((module) => module.createStaticHub());

export function useSession(hub: Hub): Session | null {
  const [session, setSession] = useState(hub.getSession);
  useEffect(() => hub.onSession(setSession), [hub]);
  return session;
}

export type Loaded<T> = { state: 'loading' } | { state: 'ready'; data: T } | { state: 'error'; message: string };

/** Load once per `deps` change; `reload` refetches without flashing the loading state. */
export function useLoad<T>(load: () => Promise<T>, deps: unknown[]): [Loaded<T>, () => void] {
  const [result, setResult] = useState<Loaded<T>>({ state: 'loading' });
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let cancelled = false;
    load().then(
      (data) => { if (!cancelled) setResult({ state: 'ready', data }); },
      (error: unknown) => { if (!cancelled) setResult({ state: 'error', message: error instanceof Error ? error.message : String(error) }); },
    );
    return () => { cancelled = true; };
  }, [...deps, tick]);
  return [result, () => setTick((value) => value + 1)];
}
