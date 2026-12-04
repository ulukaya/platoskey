import { useEffect } from 'react';
import {
  COMMITTED_KEY_NAME,
  closedApiSides,
  harnessOf,
  httpsUrl,
  isGemmaKey,
  localReproduceCommand,
  localUsageSnippet,
  localVerifyCommand,
  pullCommand,
  referenceScore,
  reproduceCommand,
  usageSnippet,
} from '../../shared/card';
import type { KeyRow } from '../../shared/card';
import { CopyBlock, ExternalLink, Provenance, ScoreChart, Status } from '../components';
import evidence from '../data/evidence.json';
import { formatBytes, formatCount, readable, regimeLabel, trackLabels } from '../format';
import { useLoad } from '../hub';
import type { Hub } from '../hub/types';

const evidenceLabels: Record<string, string> = {
  'results.jsonl.gz': 'per-fact outcomes',
  'per_query.jsonl.gz': 'per-query scores',
  'layer_grid.json': 'layer search',
  'learning_curve.json': 'calibration sizes',
  'summary.json': 'run summary',
};

const REPO_URL = 'https://github.com/ulukaya/platoskey';

/** Files behind the card's numbers, published with the site by scripts/sync-registry.mjs. */
function Evidence({ slug, name, isStatic }: { slug: string; name: string; isStatic: boolean }) {
  const files = (evidence as Record<string, string[]>)[slug];
  if (!files?.length) return null;
  return (
    <div><dt>{isStatic ? 'Seed-0 evidence' : 'Evidence'}</dt><dd>
      {files.map((file, index) => (
        <span key={file}>{index > 0 && ' · '}<a href={`/evidence/${slug}/${file}`} download>{evidenceLabels[file] ?? file}</a></span>
      ))}
      {isStatic && (
        <span> · <ExternalLink url={`${REPO_URL}/tree/main/registry/evidence/${name}`}>all 3 seeds on GitHub</ExternalLink></span>
      )}
    </dd></div>
  );
}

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

function Source({ item, isStatic }: { item: KeyRow; isStatic: boolean }) {
  const url = httpsUrl(item.artifact_url);
  if (isStatic) {
    if (item.name === COMMITTED_KEY_NAME) return <>Committed in <span className="mono">registry/cards/</span></>;
    if (isGemmaKey(item.card)) return <>Weights withheld (Gemma Terms of Use); evidence published</>;
    return <>Evidence published (weights not tracked in git; rebuild locally into <span className="mono">artifacts/runs/</span>)</>;
  }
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
  const isStatic = hub.mode === 'static';
  if (!item) {
    return (
      <>
        <h1 className="mono">{owner}/{name}</h1>
        <p>
          No published key has this name. <a href="/">Browse keys</a>
          {isStatic ? <> or <a href="/requests">browse reports from elsewhere</a></> : <> or <a href="/requests">request it</a></>}.
        </p>
      </>
    );
  }

  const { card } = item;
  const gemmaWithheld = isStatic && isGemmaKey(card);
  const committedLocal = isStatic && item.name === COMMITTED_KEY_NAME;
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
          <span className="muted"> · {trackLabels[item.track]} · {readable(card.direction)}{card.regime ? ` · ${regimeLabel(card.regime)}` : ''}</span>
        </p>
        {/* Generated from the slug/name and validated integers only. Author-supplied text never reaches a copy box. */}
        {isStatic ? (
          gemmaWithheld ? (
            <p className="muted">
              Weights (<span className="mono">.safetensors</span>) are withheld pending Gemma Terms of Use review. The Key Card and per-example evidence logs are published below.
            </p>
          ) : committedLocal ? (
            <>
              <CopyBlock text={localVerifyCommand(item.name)} />
              <CopyBlock text={localUsageSnippet(item.name, card)} label="Python" />
            </>
          ) : (
            <p className="muted">
              Weights (<span className="mono">.safetensors</span>) are not checked into git — only the{' '}
              <a href={`/${item.owner}/${COMMITTED_KEY_NAME}`}>SciFact exemplar</a> ships committed weights for one-command verification on a fresh clone.
              Inspect this card's seed-0 evidence below, browse all 3 seeds in{' '}
              <ExternalLink url={`${REPO_URL}/tree/main/registry/evidence/${item.name}`}>GitHub</ExternalLink>, or refit locally into{' '}
              <span className="mono">artifacts/runs/</span> from the pinned Hugging Face revisions.
            </p>
          )
        ) : (
          <>
            <CopyBlock text={pullCommand(item.owner, item.name)} />
            <CopyBlock text={usageSnippet(item.owner, item.name, card)} label="Python" />
          </>
        )}
        {card.summary && <p className="summary">{card.summary}</p>}
      </header>

      <section aria-labelledby="score-heading">
        <h2 id="score-heading">Score, reference and controls</h2>
        <ScoreChart evaluation={card.evaluation} reference={referenceScore(card)} />
      </section>

      <section aria-labelledby="repro-heading">
        <h2 id="repro-heading">Reproduction</h2>
        {!isStatic && (item.reproductions_count > 0 ? (
          <p>
            Reproduced by{' '}
            {item.reproducer_handles.map((handle, index) => (
              <span key={handle}>{index > 0 && ', '}<a className="mono" href={query('owner', handle)}>@{handle}</a></span>
            ))}
            . <a href="/docs#reproduced">What this means</a>
          </p>
        ) : <p className="muted">No independent reproductions yet. <a href="/docs#reproduced">What counts</a></p>)}
        {harnessOf(card) && (!isStatic || committedLocal) && (
          <>
            <CopyBlock text={isStatic ? localReproduceCommand(item.name) : reproduceCommand(item.owner, item.name)} />
            <p className="muted">
              Repeats this card's held-out test on your machine with the pinned model revisions and prints whether your score
              lands in its 95% interval.{!isStatic && <> Add <span className="mono">--attest</span> to report it.</>}
            </p>
          </>
        )}
        {isStatic && !committedLocal && !gemmaWithheld && (
          <p className="muted">
            All 3 seeds of per-example logs are committed under <span className="mono">registry/evidence/{item.name}/</span>.
            To reproduce from scratch, install the{' '}
            <span className="mono">{item.track === 'llm' ? 'llm' : 'embeddings'}</span> extras and refit into{' '}
            <span className="mono">artifacts/runs/</span> using the pinned model revisions in the Key Card below.
          </p>
        )}
        {gemmaWithheld && (
          <p className="muted">
            Evidence logs for all 3 seeds are committed in the repository. Refit locally with gated Hugging Face access to Gemma 2 to reproduce from scratch.
          </p>
        )}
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
          <div><dt>Source</dt><dd><Source item={item} isStatic={isStatic} /></dd></div>
          <div><dt>Author</dt><dd>
            <ExternalLink url={card.attribution.author_url}>{card.attribution.author}</ExternalLink>
            {!item.hosted && item.artifact_url && <span className="muted"> · indexed by @{item.owner}</span>}
          </dd></div>
          {!isStatic && <div><dt>Lookups</dt><dd className="mono" title="Times the CLI resolved this key. A lookup is not a completed download.">{formatCount(item.pulls)}</dd></div>}
          <Evidence slug={`${item.owner}/${item.name}`} name={item.name} isStatic={isStatic} />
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
