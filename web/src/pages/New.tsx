import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { NAME_RE } from '../../shared/card';
import { CopyBlock, Status } from '../components';
import { formatDate } from '../format';
import { useLoad, useSession } from '../hub';
import { ApiError } from '../hub/types';
import type { Hub } from '../hub/types';
import { keyPath, navigate } from '../router';

// Fixed text written by this site; nothing user- or author-supplied is interpolated.
// The model ids are examples of real Hugging Face models: the hub refuses a push whose
// card names a model it cannot find, so `fit` has to be told which two models the
// vectors came from (its defaults are placeholders).
const CLI_STEPS = [
  'pip install "git+https://github.com/ulukaya/platoskey.git#subdirectory=packages/platoskey"',
  'platoskey login',
  'platoskey fit --src donor.npy --tgt recipient.npy --out my-key --track embeddings --donor-model sentence-transformers/all-MiniLM-L6-v2 --recipient-model BAAI/bge-base-en-v1.5',
  'platoskey push my-key.card.json',
].join('\n');

const LOCAL_INSTALL = [
  'git clone https://github.com/ulukaya/platoskey.git && cd platoskey',
  'python3 -m venv .venv && source .venv/bin/activate',
  'pip install -e "packages/platoskey[embeddings]"',
].join('\n');

const describe = (error: unknown) =>
  (error instanceof ApiError && error.details.length ? `${error.message} ${error.details.join('; ')}` : error instanceof Error ? error.message : String(error));

function SignInGate({ hub }: { hub: Hub }) {
  if (hub.mode === 'static') return <p className="muted">This is a static snapshot. Publishing opens when the hub is live.</p>;
  return <p><button type="button" className="link-button" onClick={() => hub.signIn()}>Sign in with GitHub</button> to continue.</p>;
}

function Tokens({ hub }: { hub: Hub }) {
  const session = useSession(hub);
  const [tokens, reload] = useLoad(() => (session ? hub.listTokens() : Promise.resolve([])), [hub, session?.userId]);
  const [name, setName] = useState('');
  const [scopes, setScopes] = useState({ push: true, attest: true });
  const [minted, setMinted] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function create(event: FormEvent) {
    event.preventDefault();
    setError(null);
    try {
      const chosen = (['push', 'attest'] as const).filter((scope) => scopes[scope]);
      const result = await hub.api<{ token: string }>('POST', '/tokens', { name, scopes: chosen });
      setMinted(result.token);
      setName('');
      reload();
    } catch (failure) {
      setError(describe(failure));
    }
  }

  async function revoke(id: string) {
    setError(null);
    try {
      await hub.api('DELETE', `/tokens/${id}`);
      reload();
    } catch (failure) {
      setError(describe(failure));
    }
  }

  return (
    <section aria-labelledby="tokens-heading">
      <h2 id="tokens-heading">Access tokens</h2>
      <p className="muted">The CLI signs in with a token. Tokens expire after 90 days and are stored only as a hash, so each is shown once.</p>
      {!session ? <SignInGate hub={hub} /> : (
        <>
          {minted && (
            <div className="callout">
              <p>Copy this token now. It will not be shown again.</p>
              <CopyBlock text={minted} label="Token" />
            </div>
          )}
          {tokens.state === 'ready' && tokens.data.length > 0 && (
            <table className="token-table">
              <thead><tr><th scope="col">Name</th><th scope="col">Token</th><th scope="col">Scopes</th><th scope="col">Expires</th><th scope="col">Last used</th><th /></tr></thead>
              <tbody>{tokens.data.map((token) => (
                <tr key={token.id}>
                  <th scope="row">{token.name}</th>
                  <td className="mono">{token.prefix}…</td>
                  <td className="mono">{token.scopes.join(', ')}</td>
                  <td className="mono">{formatDate(token.expires_at)}</td>
                  <td className="mono">{token.last_used_at ? formatDate(token.last_used_at) : '—'}</td>
                  <td><button type="button" className="link-button" onClick={() => revoke(token.id)}>Revoke</button></td>
                </tr>
              ))}</tbody>
            </table>
          )}
          <form className="form inline" onSubmit={create}>
            <label>Name
              <input required maxLength={60} value={name} onChange={(event) => setName(event.target.value)} placeholder="laptop" />
            </label>
            {(['push', 'attest'] as const).map((scope) => (
              <label key={scope} className="check">
                <input type="checkbox" checked={scopes[scope]} onChange={(event) => setScopes({ ...scopes, [scope]: event.target.checked })} />
                <span className="mono">{scope}</span>
              </label>
            ))}
            <button type="submit" className="button-primary" disabled={!scopes.push && !scopes.attest}>Create token</button>
          </form>
          {error && <Status tone="error">{error}</Status>}
        </>
      )}
    </section>
  );
}

function HuggingFaceImport({ hub }: { hub: Hub }) {
  const session = useSession(hub);
  const [url, setUrl] = useState('');
  const [name, setName] = useState('');
  const [cardText, setCardText] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setError(null);
    let card: unknown;
    try {
      card = JSON.parse(cardText);
    } catch {
      setError('The Key Card is not valid JSON.');
      return;
    }
    setBusy(true);
    try {
      const result = await hub.api<{ slug: string }>('POST', '/keys', { mode: 'hf_link', hf_url: url, name, card });
      const [owner, key] = result.slug.split('/');
      navigate(keyPath(owner, key));
    } catch (failure) {
      setError(describe(failure));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="form" onSubmit={submit}>
      <p>
        Index a <span className="mono">.safetensors</span> key that already lives on Hugging Face. The hub pins the link to a commit,
        checks the file header and records its SHA-256. The file stays where it is and its author stays credited.
      </p>
      {!session && <SignInGate hub={hub} />}
      <fieldset disabled={!session || busy}>
        <label>Hugging Face file URL
          <input required type="url" value={url} onChange={(event) => setUrl(event.target.value)}
            pattern="https://huggingface\.co/.+\.safetensors" placeholder="https://huggingface.co/org/repo/blob/main/key.safetensors" />
        </label>
        <label>Name
          <input required value={name} onChange={(event) => setName(event.target.value)} pattern={NAME_RE.source} placeholder="donor-to-recipient" />
        </label>
        <label>Key Card JSON <span className="muted">(<a href="/docs#card">Key Card v0</a>, with a fixture)</span>
          <textarea required rows={8} spellCheck={false} value={cardText} onChange={(event) => setCardText(event.target.value)} />
        </label>
        <button type="submit" className="button-primary">Index key</button>
      </fieldset>
      {error && <Status tone="error">{error}</Status>}
    </form>
  );
}

export function New({ hub }: { hub: Hub }) {
  const [tab, setTab] = useState<'cli' | 'hf'>('cli');
  useEffect(() => {
    document.title = hub.mode === 'static' ? "Run locally · Plato's Key" : "New key · Plato's Key";
  }, [hub.mode]);

  if (hub.mode === 'static') {
    return (
      <>
        <h1>Static benchmark snapshot</h1>
        <p>
          This site is a read-only benchmark and evidence browser. There are no accounts, hosted uploads, or remote key pulls.
        </p>
        <p>
          Clone the repository from <a href="https://github.com/ulukaya/platoskey" rel="noreferrer noopener" target="_blank">GitHub</a> (which includes the committed SciFact exemplar card and all 54 evidence logs) and install with the <span className="mono">[embeddings]</span> or <span className="mono">[llm]</span> extra to verify or reproduce locally:
        </p>
        <CopyBlock text={LOCAL_INSTALL} />
      </>
    );
  }

  return (
    <>
      <h1>Publish a key</h1>
      <div className="tabs" role="tablist" aria-label="How to publish">
        <button type="button" role="tab" id="tab-cli" aria-selected={tab === 'cli'} aria-controls="panel" onClick={() => setTab('cli')}>CLI</button>
        <button type="button" role="tab" id="tab-hf" aria-selected={tab === 'hf'} aria-controls="panel" onClick={() => setTab('hf')}>Hugging Face URL</button>
      </div>
      <div id="panel" role="tabpanel" aria-labelledby={tab === 'cli' ? 'tab-cli' : 'tab-hf'}>
        {tab === 'cli' ? (
          <>
            <p>
              <span className="mono">fit</span> writes weights and a Key Card with a numerical fixture. Replace the two model ids with the
              models your vectors came from.{' '}
              <span className="mono">push</span> verifies both locally, uploads the weights, and publishes once the hub has inspected the file.
            </p>
            <CopyBlock text={CLI_STEPS} />
          </>
        ) : <HuggingFaceImport hub={hub} />}
      </div>
      <Tokens hub={hub} />
    </>
  );
}
