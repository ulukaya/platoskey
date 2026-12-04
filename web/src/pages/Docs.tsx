import { useEffect } from 'react';
import { ExternalLink } from '../components';
import type { Hub } from '../hub/types';

const UPSTREAM = 'https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key';
const REPO = 'https://github.com/ulukaya/platoskey';

export function Docs({ hub }: { hub: Hub | null }) {
  const isLive = hub?.mode === 'live';
  useEffect(() => {
    document.title = "Docs · Plato's Key";
    const target = window.location.hash && document.getElementById(window.location.hash.slice(1));
    if (target) target.scrollIntoView();
  }, []);

  return (
    <div className="docs">
      <h1>Docs</h1>

      <section id="card">
        <h2>Key Card v0</h2>
        <p>
          A key is a linear map between two models' representation spaces: a <span className="mono">.safetensors</span> file
          plus a Key Card, a JSON file that says exactly how to apply it and what evidence backs it.
          The <a href="/spec/key-card-v0.schema.json">JSON Schema</a> is the reference. A card records:
        </p>
        <ul>
          <li><strong>Endpoints.</strong> Donor and recipient model, revision, layer, hook, token position, prompt template and dimension.</li>
          <li><strong>Transform.</strong> Method, the exact <span className="mono">apply_order</span> (centering, matrix, scale, target mean, normalization), tensor names, and the SHA-256 of the weights.</li>
          <li><strong>Fixture.</strong> A seed and the expected output for a deterministic input. <span className="mono">platoskey verify</span> recomputes it, so a transposed matrix or a missing mean fails on your machine, not in your results.</li>
          <li><strong>Evaluation.</strong> Dataset, sample count, primary metric with a 95% interval, and every baseline and control run. A key page shows the score as a share of its <em>reference</em> (the recipient patched with its own state, or the searched index's own model: the same operation without a cross-model map) next to the highest <em>control</em> (shuffled pairs, a random rotation, the mean: what is left without the right map).</li>
          <li><strong>Failure modes.</strong> Where the key was observed to break.</li>
        </ul>
      </section>

      {isLive ? (
        <>
          <section id="reproduced">
            <h2>What "Reproduced by N" means</h2>
            <p>
              N is the number of <strong>reported independent reproductions</strong>: signed claims, not server-executed proofs.
              Each comes from a person other than the key's owner who pulled the same file (same SHA-256), re-ran the card's
              evaluation on their own machine, and got a score inside the card's 95% interval (or within 0.02, or 5%, of the
              reported score when the card has no interval).
            </p>
            <p>
              For a key evaluated with the platoskey harness, <span className="mono">platoskey reproduce owner/name --attest</span> does
              all of that: it pulls and verifies the key, checks that the dataset it rebuilds has the card's hash, loads both models at
              the card's pinned commits, repeats the held-out test without fitting anything, and reports the score it measured together
              with the SHA-256 of its per-example log. For any other key, <span className="mono">platoskey attest</span> reports a score
              you measured yourself.
            </p>
            <ul>
              <li>The hub runs no model code, so it cannot check a reported number itself. It records who reported it. Weigh who that is.</li>
              <li>Only GitHub accounts at least 30 days old count. Owners never count, and each account counts once per key.</li>
              <li>A report counts only if it evaluated at least as many examples as the card did.</li>
              <li>Handles are shown. A moderator can revoke a report, and a revoked report cannot be resubmitted.</li>
            </ul>
            <p>A key with no reproductions is the author's report and nothing more.</p>
            <p>
              The <strong>Lookups</strong> number counts how often the CLI asked the hub where a key lives. It is not a count of completed downloads.
            </p>
          </section>

          <section id="security">
            <h2>Security model</h2>
            <ul>
              <li><strong>Weights are safetensors only.</strong> No pickle, <span className="mono">.pt</span>, <span className="mono">.bin</span> or <span className="mono">.npz</span>. Before a file is published the hub reads its header and rejects it unless every byte is accounted for: float tensors only, contiguous offsets, no trailing data, shapes that match the card.</li>
              <li><strong>Downloads are content-addressed.</strong> Files are served from a separate download domain by SHA-256, as attachments. <span className="mono">platoskey pull</span> checks the hash and the fixture before anything reaches the cache.</li>
              <li><strong>The hub never runs submitted code.</strong> Validation is byte inspection. Evaluation happens on the machines of the people who attest.</li>
              <li><strong>Commands come from the hub, not from authors.</strong> The only command a key page offers is built from its <span className="mono">owner/name</span>. Shell text inside a card is discarded.</li>
              <li><strong>Attesting loads models named by someone else's card.</strong> The CLI refuses unless both revisions are pinned to a commit, and it loads with safetensors only and without remote code.</li>
              <li><strong>Tokens.</strong> CLI tokens are scoped (<span className="mono">push</span>, <span className="mono">attest</span>), expire after 90 days, are stored as a hash, and are sent only to this site.</li>
              <li><strong>Limits.</strong> 5 pushes and 500 MB per account per day, 512 MB per file.</li>
            </ul>
          </section>
        </>
      ) : (
        <section id="reproduce">
          <h2>Reproducing results locally</h2>
          <p>
            This site is a read-only static snapshot of the benchmark in{' '}
            <ExternalLink url={REPO}>github.com/ulukaya/platoskey</ExternalLink>.
            Every number in the findings is generated by <span className="mono">scripts/analyze_runs.py</span> from committed cards and evidence logs.
          </p>
          <ul>
            <li><strong>Weights are safetensors only.</strong> <span className="mono">platoskey verify</span> checks schema, SHA-256, and the numerical fixture before loading.</li>
            <li><strong>Pinned models and allow-listed datasets.</strong> <span className="mono">platoskey reproduce</span> requires 40-character Hugging Face commit SHAs, loads models with safetensors only and without remote code, refuses unapproved datasets, and checks the dataset hash.</li>
            <li><strong>Safe generated commands.</strong> Copyable commands on this site are built from validated card names and integers; author-supplied shell text inside cards is never rendered.</li>
          </ul>
        </section>
      )}

      <section id="closed-api">
        <h2>Closed-API models</h2>
        <p>
          Keys that map to or from a model available only through a provider's API (for example hosted embedding models) are allowed.
          Their pages always carry a notice, because two things are the user's responsibility:
        </p>
        <ul>
          <li><strong>Provider terms.</strong> Fitting a key needs the provider's outputs. Check the terms that govern storing, sharing and deriving from them.</li>
          <li><strong>Inversion risk.</strong> A map from a closed embedding space into an open one can make stored vectors easier to turn back into text. Treat mapped vectors as you would the source text.</li>
        </ul>
        <p>Mark such an endpoint by setting its <span className="mono">license</span> to <span className="mono">proprietary-api</span> in the card.</p>
      </section>

      <section id="about">
        <h2>About</h2>
        <p>
          Independent benchmark and static registry by <ExternalLink url="https://ulukaya.dev">Ibrahim Ulukaya</ExternalLink>.
          Plato's Key is research by Vivien Cheng, Jerry Liu, Morris Yau and Chris Ré at{' '}
          <ExternalLink url={UPSTREAM}>Stanford Hazy Research</ExternalLink>.
        </p>
      </section>
    </div>
  );
}
