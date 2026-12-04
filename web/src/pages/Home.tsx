import { useMemo } from 'react';
import { referenceScore, topControl, TRACKS } from '../../shared/card';
import type { RequestRow, Track } from '../../shared/card';
import { Status } from '../components';
import { formatCount, formatScore, shareOfReference, shortModel, trackLabels } from '../format';
import { useLoad } from '../hub';
import type { Hub, KeyListItem } from '../hub/types';
import { keyPath, navigate } from '../router';

interface Filters {
  track: Track | '';
  from: string;
  to: string;
  owner: string;
}

function readFilters(search: string): Filters {
  const query = new URLSearchParams(search);
  const track = query.get('track') ?? '';
  return {
    track: TRACKS.includes(track as Track) ? (track as Track) : '',
    from: query.get('from') ?? '',
    to: query.get('to') ?? '',
    owner: query.get('owner') ?? '',
  };
}

function writeFilters(filters: Filters) {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(filters)) if (value) query.set(key, value);
  const search = query.toString();
  navigate(search ? `/?${search}` : '/', { replace: true });
}

const contains = (haystack: string, needle: string) => haystack.toLowerCase().includes(needle.trim().toLowerCase());

function KeyRowLink({ item, isStatic }: { item: KeyListItem; isStatic: boolean }) {
  const { evaluation } = item;
  const share = shareOfReference(evaluation.score, referenceScore(item));
  const control = topControl(evaluation);
  const context = [share, control && `control ${formatScore(evaluation, control.value)}`].filter(Boolean).join(' · ');
  return (
    <li data-row>
      <a className="key-row" href={keyPath(item.owner, item.name)}>
        <span className="key-id">
          <span className="slug mono"><span className="muted">{item.owner}/</span>{item.name}</span>
          <span className="pair" title={`${item.donor_model} → ${item.recipient_model}`}>
            {shortModel(item.donor_model)} <span aria-label="to">→</span> {shortModel(item.recipient_model)}
          </span>
        </span>
        <span className="key-score mono">
          <strong>{formatScore(evaluation, evaluation.score)}</strong>
          {context && <span className="muted"> · {context}</span>}
        </span>
        {!isStatic && (
          <>
            <span className="key-repro">
              {item.reproductions_count > 0
                ? <span className="badge">Reproduced ×{item.reproductions_count}</span>
                : <span className="muted">—</span>}
            </span>
            <span className="key-pulls mono">{formatCount(item.pulls)}</span>
          </>
        )}
      </a>
    </li>
  );
}

/** An empty result shows what people are asking for instead of a blank page. */
function EmptyKeys({ hub, track, filtered }: { hub: Hub; track: Track | ''; filtered: boolean }) {
  const [requests] = useLoad<RequestRow[]>(() => hub.listRequests(), [hub]);
  const open = requests.state === 'ready'
    ? requests.data.filter((request) => (!request.fulfilled_name || hub.mode === 'static') && (!track || request.track === track)).slice(0, 5)
    : [];
  const listLabel = hub.mode === 'static' ? ' Reported elsewhere:' : ' Most requested:';
  return (
    <div className="empty">
      <p>{filtered ? 'No keys match.' : 'No keys yet.'}{open.length > 0 && listLabel}</p>
      {open.length > 0 && (
        <ul className="plain-list">
          {open.map((request) => (
            <li key={request.id} data-row>
              <a href="/requests"><span className="mono">{request.donor_model} → {request.recipient_model}</span></a>
              {request.note && <span className="muted"> · {request.note}</span>}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function Home({ hub, search }: { hub: Hub; search: string }) {
  const filters = readFilters(search);
  const [keys] = useLoad(() => hub.listKeys(), [hub]);
  const set = (patch: Partial<Filters>) => writeFilters({ ...filters, ...patch });

  const rows = useMemo(() => {
    if (keys.state !== 'ready') return [];
    return keys.data.filter((item) => (!filters.track || item.track === filters.track)
      && (!filters.from || contains(item.donor_model, filters.from))
      && (!filters.to || contains(item.recipient_model, filters.to))
      && (!filters.owner || item.owner.toLowerCase() === filters.owner.toLowerCase()));
  }, [keys, filters.track, filters.from, filters.to, filters.owner]);
  const filtered = Boolean(filters.from || filters.to || filters.owner);

  return (
    <>
      <h1 className="visually-hidden">Keys</h1>
      <form className="search" role="search" onSubmit={(event) => event.preventDefault()}>
        <input type="search" aria-label="From model" placeholder="From model" value={filters.from}
          onChange={(event) => set({ from: event.target.value })} />
        <span aria-hidden="true">→</span>
        <input type="search" aria-label="To model" placeholder="To model" value={filters.to}
          onChange={(event) => set({ to: event.target.value })} />
      </form>
      <div className="tabs" role="group" aria-label="Track">
        {(['', ...TRACKS] as const).map((track) => (
          <button key={track} type="button" aria-pressed={filters.track === track} onClick={() => set({ track })}>
            {track ? trackLabels[track] : 'All'}
          </button>
        ))}
        {filters.owner && (
          <button type="button" className="chip" onClick={() => set({ owner: '' })} aria-label={`Clear owner filter ${filters.owner}`}>
            <span className="mono">{filters.owner}</span> ×
          </button>
        )}
      </div>

      {keys.state === 'loading' && <Status>Loading…</Status>}
      {keys.state === 'error' && <Status tone="error">Could not load keys: {keys.message}</Status>}
      {keys.state === 'ready' && (rows.length ? (
        <>
          <div className="key-head" aria-hidden="true">
            <span>Key</span><span>Score · share of reference · top control</span>
            {hub.mode !== 'static' && <><span>Reproduced</span><span>Lookups</span></>}
          </div>
          <ul className="key-list">{rows.map((item) => <KeyRowLink key={`${item.owner}/${item.name}`} item={item} isStatic={hub.mode === 'static'} />)}</ul>
        </>
      ) : <EmptyKeys hub={hub} track={filters.track} filtered={filtered} />)}
    </>
  );
}
