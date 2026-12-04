import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { TRACKS } from '../../shared/card';
import type { RequestRow, Track } from '../../shared/card';
import { ExternalLink, Status } from '../components';
import { trackLabels } from '../format';
import { useLoad, useSession } from '../hub';
import type { Hub } from '../hub/types';
import { keyPath } from '../router';

function RequestForm({ hub, onDone }: { hub: Hub; onDone: () => void }) {
  const session = useSession(hub);
  const [track, setTrack] = useState<Track>('llm');
  const [donor, setDonor] = useState('');
  const [recipient, setRecipient] = useState('');
  const [note, setNote] = useState('');
  const [source, setSource] = useState('');
  const [message, setMessage] = useState<{ tone: 'info' | 'error'; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const disabled = hub.mode === 'static' || !session || busy;

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setMessage(null);
    try {
      const result = await hub.api<{ created: boolean }>('POST', '/requests', {
        track, donor_model: donor, recipient_model: recipient, note: note || null, source_url: source || null,
      });
      setMessage({ tone: 'info', text: result.created ? 'Request added.' : 'That pair was already requested, so your vote was added to it.' });
      setDonor('');
      setRecipient('');
      setNote('');
      setSource('');
      onDone();
    } catch (error) {
      setMessage({ tone: 'error', text: error instanceof Error ? error.message : String(error) });
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="form" onSubmit={submit} aria-labelledby="request-form-heading">
      <h2 id="request-form-heading">Request a key</h2>
      {hub.mode === 'static' && <p className="muted">This is a static snapshot. Requests and votes open when the hub is live.</p>}
      {hub.mode === 'live' && !session && (
        <p><button type="button" className="link-button" onClick={() => hub.signIn()}>Sign in with GitHub</button> to request or vote.</p>
      )}
      <fieldset disabled={disabled}>
        <label>Track
          <select value={track} onChange={(event) => setTrack(event.target.value as Track)}>
            {TRACKS.map((value) => <option key={value} value={value}>{trackLabels[value]}</option>)}
          </select>
        </label>
        <label>From model
          <input required minLength={2} maxLength={200} value={donor} onChange={(event) => setDonor(event.target.value)} placeholder="org/donor-model" />
        </label>
        <label>To model
          <input required minLength={2} maxLength={200} value={recipient} onChange={(event) => setRecipient(event.target.value)} placeholder="org/recipient-model" />
        </label>
        <label>Why <span className="muted">(optional, 280 characters)</span>
          <input maxLength={280} value={note} onChange={(event) => setNote(event.target.value)} />
        </label>
        <label>Source URL <span className="muted">(optional, https)</span>
          <input type="url" pattern="https://.*" maxLength={500} value={source} onChange={(event) => setSource(event.target.value)} />
        </label>
        <button type="submit" className="button-primary">Request</button>
      </fieldset>
      {message && <Status tone={message.tone}>{message.text}</Status>}
    </form>
  );
}

export function Requests({ hub }: { hub: Hub }) {
  const session = useSession(hub);
  const [requests, reload] = useLoad(() => hub.listRequests(), [hub]);
  const [mine, reloadMine] = useLoad(() => hub.myVotes(), [hub, session?.userId]);
  const [error, setError] = useState<string | null>(null);
  const isStatic = hub.mode === 'static';
  useEffect(() => {
    document.title = isStatic ? "Reported elsewhere · Plato's Key" : "Requests · Plato's Key";
  }, [isStatic]);

  const voted = mine.state === 'ready' ? mine.data : new Set<string>();
  const canVote = hub.mode === 'live' && session !== null;

  async function toggle(request: RequestRow) {
    setError(null);
    try {
      if (voted.has(request.id)) await hub.unvote(request.id);
      else await hub.vote(request.id);
      reload();
      reloadMine();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure));
    }
  }

  if (isStatic) {
    return (
      <>
        <h1>Reported elsewhere</h1>
        <p className="lede">Attributed papers, repos and experiments from the community indexed alongside this benchmark. Scores are author-reported; follow each source link for methodology.</p>
        {requests.state === 'loading' && <Status>Loading…</Status>}
        {requests.state === 'error' && <Status tone="error">Could not load reports: {requests.message}</Status>}
        {requests.state === 'ready' && (requests.data.length ? (
          <ul className="plain-list">
            {requests.data.map((request) => (
              <li key={request.id} data-row>
                <div className="request-body">
                  <p className="request-pair mono">{request.donor_model} → {request.recipient_model}</p>
                  <p className="muted">
                    {trackLabels[request.track]}
                    {request.author && <> · {request.author}</>}
                    {request.note && <> · {request.note}</>}
                    {request.source_url && <> · <ExternalLink url={request.source_url}>source</ExternalLink></>}
                  </p>
                </div>
              </li>
            ))}
          </ul>
        ) : <p className="muted">No reports indexed.</p>)}
      </>
    );
  }

  return (
    <>
      <h1>Requested keys</h1>
      <p className="lede">Model pairs people want a key for. One request per pair: asking again adds a vote. A request closes when a matching key is published.</p>
      {requests.state === 'loading' && <Status>Loading…</Status>}
      {requests.state === 'error' && <Status tone="error">Could not load requests: {requests.message}</Status>}
      {error && <Status tone="error">{error}</Status>}
      {requests.state === 'ready' && (requests.data.length ? (
        <ul className="request-list">
          {requests.data.map((request) => (
            <li key={request.id} data-row>
              <button type="button" className="vote" disabled={!canVote} aria-pressed={voted.has(request.id)}
                aria-label={`${voted.has(request.id) ? 'Remove vote from' : 'Vote for'} ${request.donor_model} to ${request.recipient_model}`}
                onClick={() => toggle(request)}>
                <span aria-hidden="true">▲</span>
                <span className="mono">{request.votes ?? '—'}</span>
              </button>
              <div className="request-body">
                <p className="request-pair mono">{request.donor_model} → {request.recipient_model}</p>
                <p className="muted">
                  {trackLabels[request.track]}
                  {request.note && <> · {request.note}</>}
                  {request.source_url && <> · <ExternalLink url={request.source_url}>source</ExternalLink></>}
                </p>
              </div>
              <div className="request-state">
                {request.fulfilled_owner && request.fulfilled_name
                  ? <a className="badge" href={keyPath(request.fulfilled_owner, request.fulfilled_name)}>Fulfilled</a>
                  : <span className="muted">Open</span>}
              </div>
            </li>
          ))}
        </ul>
      ) : <p className="muted">No requests yet.</p>)}
      <RequestForm hub={hub} onDone={() => { reload(); reloadMine(); }} />
    </>
  );
}
