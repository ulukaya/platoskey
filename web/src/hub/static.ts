// Static mode: the registry snapshot written by scripts/sync-registry.mjs.
// There is no fallback data; if the snapshot is missing the build fails.
import type { KeyRow, RequestRow } from '../../shared/card';
import snapshot from '../data/registry.json';
import type { Hub } from './types';

interface Snapshot {
  generated_at: string;
  keys: KeyRow[];
  requests: RequestRow[];
}

const unavailable = () => Promise.reject(new Error('This is a static snapshot. Sign-in and writes need the live hub.'));

export function createStaticHub(): Hub {
  const { generated_at: generatedAt, keys, requests } = snapshot as unknown as Snapshot;
  return {
    mode: 'static',
    snapshotDate: generatedAt.slice(0, 10),
    listKeys: async () => keys.map((key) => ({
      owner: key.owner,
      name: key.name,
      track: key.track,
      donor_model: key.donor_model,
      recipient_model: key.recipient_model,
      pulls: key.pulls,
      reproductions_count: key.reproductions_count,
      evaluation: key.card.evaluation,
      direction: key.card.direction,
    })),
    getKey: async (owner, name) =>
      keys.find((key) => key.owner.toLowerCase() === owner.toLowerCase() && key.name === name) ?? null,
    listRequests: async () => requests,
    cardUrl: () => null,
    getSession: () => null,
    onSession: () => () => undefined,
    signIn: unavailable,
    signOut: unavailable,
    myVotes: async () => new Set(),
    vote: unavailable,
    unvote: unavailable,
    listTokens: unavailable,
    api: unavailable,
  };
}
