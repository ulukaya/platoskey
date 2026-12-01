import { useEffect } from 'react';
import { closedApiSides, httpsUrl, pullCommand } from '../../shared/card';
import type { KeyRow } from '../../shared/card';
import { CopyBlock, ExternalLink, Provenance, ScoreChart, Status } from '../components';
import { formatBytes, formatCount, readable, trackLabels } from '../format';
import { useLoad } from '../hub';
import type { Hub } from '../hub/types';

function downloadCard(key: KeyRow) {
  const file = new Blob([`${JSON.stringify(key.card, null, 2)}\n`], { type: 'application/json' });
  const url = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = url;
  link.download = `${key.name}.card.json`;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function ClosedApiNotice({ card }: { card: KeyRow['card'] }) {
  const sides = closedApiSides(card);
  if (!sides.length) return null;
  return (
    <aside className="callout warning" aria-labelledby="closed-api-heading">
      <h2 id="closed-api-heading">Closed-API model</h2>
      <p>
        {sides.map((side) => <span key={side}>The {side}, <span className="mono">{card[side].model_id}</span>, is served only through a provider API. </span>)}
        Check that provider's terms before you compute, store or share vectors with this key.
        A linear map into an open embedding space can make stored embeddings easier to invert back to text,
        so treat mapped vectors as you would the text they came from.
      </p>
    </aside>
  );
}

function Source({ item }: { item: KeyRow }) {
  const url = httpsUrl(item.artifact_url);
  if (!url) return <>Not hosted yet</>;
  if (item.hosted) return <>Hosted · <span className="mono">{new URL(url).host}</span></>;
  const commit = /\/resolve\/([0-9a-f]{40})\//.exec(url)?.[1];
  return <><ExternalLink url={url}>Hugging Face</ExternalLink>{commit && <> · pinned to <span className="mono">{commit.slice(0, 12)}</span></>}</>;
}

export function KeyPage({ hub, owner, name }: { hub: Hub; owner: string; name: string }) {
  const [result] = useLoad(() => hub.getKey(owner, name), [hub, owner, name]);
  useEffect(() => {
    document.title = `${owner}/${name} · Plato's Key`;
  }, [owner, name]);

  if (result.state === 'loading') return <Status>Loading…</Status>;
  if (result.state === 'error') return <Status tone="error">Could not load this key: {result.message}</Status>;
  const item = result.data;
  if (!item) {
    return (
      <>
        <h1 className="mono">{owner}/{name}</h1>
        <p>No published key has this name. <a href="/">Browse keys</a> or <a href="/requests">request it</a>.</p>
      </>
    );
  }

  const { card } = item;
  const cardUrl = hub.cardUrl(item.owner, item.name);
  const query = (key: string, value: string) => `/?${new URLSearchParams({ [key]: value })}`;

  return (
    <article className="key-page">
      <header>
        <h1 className="mono"><a href={query('owner', item.owner)}>{item.owner}</a>/{item.name}</h1>
        <p className="pair-line">
          <a className="mono" href={query('from', item.donor_model)}>{item.donor_model}</a>
          {' → '}
          <a className="mono" href={query('to', item.recipient_model)}>{item.recipient_model}</a>
          <span className="muted"> · {trackLabels[item.track]} · {readable(card.direction)}{card.regime ? ` · ${readable(card.regime)}` : ''}</span>
        </p>
        {/* Generated from the slug only. Author-supplied text never reaches a copy box. */}
        <CopyBlock text={pullCommand(item.owner, item.name)} />
        {card.summary && <p className="summary">{card.summary}</p>}
      </header>

      <section aria-labelledby="score-heading">
        <h2 id="score-heading">Score vs. baselines</h2>
        <ScoreChart evaluation={card.evaluation} />
      </section>

      <section aria-labelledby="repro-heading">
        <h2 id="repro-heading">Reproductions</h2>
        {item.reproductions_count > 0 ? (
          <p>
            Reproduced by{' '}
            {item.reproducer_handles.map((handle, index) => (
              <span key={handle}>{index > 0 && ', '}<a className="mono" href={query('owner', handle)}>@{handle}</a></span>
            ))}
            . <a href="/docs#reproduced">What this means</a>
          </p>
        ) : <p className="muted">No independent reproductions yet. <a href="/docs#reproduced">What counts</a></p>}
      </section>

      <aside className="callout" aria-labelledby="failure-heading">
        <h2 id="failure-heading">Failure modes</h2>
        {card.failure_modes?.length
          ? <ul>{card.failure_modes.map((mode, index) => <li key={index}>{mode}</li>)}</ul>
          : <p className="muted">The author lists none.</p>}
      </aside>

      <ClosedApiNotice card={card} />

      <section aria-labelledby="file-heading">
        <h2 id="file-heading">File</h2>
        <dl className="facts">
          <div><dt>Size</dt><dd className="mono">{formatBytes(item.artifact_bytes)}</dd></div>
          <div><dt>SHA-256</dt><dd className="mono sha">{item.artifact_sha256}</dd></div>
          <div><dt>Source</dt><dd><Source item={item} /></dd></div>
          <div><dt>Author</dt><dd>
            <ExternalLink url={card.attribution.author_url}>{card.attribution.author}</ExternalLink>
            {!item.hosted && item.artifact_url && <span className="muted"> · indexed by @{item.owner}</span>}
          </dd></div>
          <div><dt>Lookups</dt><dd className="mono" title="Times the CLI resolved this key. A lookup is not a completed download.">{formatCount(item.pulls)}</dd></div>
        </dl>
      </section>

      <details>
        <summary>Key Card</summary>
        <Provenance card={card} />
      </details>

      <p>
        {cardUrl
          ? <a href={cardUrl} download={`${item.name}.card.json`}>Download raw Key Card JSON</a>
          : <button type="button" className="link-button" onClick={() => downloadCard(item)}>Download raw Key Card JSON</button>}
      </p>
    </article>
  );
}
