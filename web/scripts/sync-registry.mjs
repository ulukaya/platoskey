// Build-time snapshot for the site's static mode (no Supabase configured).
//
// Reads ../registry/index.json (written by `platoskey build-index`) and writes
// src/data/registry.json in the same shape the live hub serves:
//
//   keys      cards that `platoskey pull` could verify: safetensors weights, a SHA-256,
//             and a numerical fixture. Named <owner>/<card id>.
//   requests  every other card (results reported without pullable weights). They seed
//             the request board, and show as fulfilled when a key covers the same pair.
//
// There is no sample fallback: a missing or malformed index fails the build.
// supabase/seed_from_registry.py applies the same rules when seeding the database.

import { createHash } from 'node:crypto';
import { copyFile, mkdir, readdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const web = new URL('../', import.meta.url);
const repo = new URL('../', web);
const indexUrl = process.env.REGISTRY_INDEX
  ? pathToFileURL(resolve(process.env.REGISTRY_INDEX))
  : new URL('registry/index.json', repo);
const owner = process.env.HUB_OWNER ?? 'ulukaya';

const NAME_RE = /^[a-z0-9][a-z0-9._-]{2,63}$/;
const SHA256_RE = /^[0-9a-f]{64}$/;
const TRACKS = ['llm', 'embeddings', 'vision'];

function fail(message) {
  console.error(`sync-registry: ${message}`);
  process.exit(1);
}

/** Card ids longer than a hub name are shortened deterministically. */
function hubName(id) {
  if (NAME_RE.test(id) && !id.endsWith('.json')) return id;
  const digest = createHash('sha256').update(id).digest('hex').slice(0, 8);
  return `${id.toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^[^a-z0-9]+/, '').slice(0, 55).replace(/[._-]+$/, '')}-${digest}`;
}

function https(value) {
  if (typeof value !== 'string') return null;
  try {
    const url = new URL(value);
    return url.protocol === 'https:' && !url.username && !url.password ? url.href : null;
  } catch {
    return null;
  }
}

function assertCard(card, index) {
  const where = `cards[${index}]${typeof card?.id === 'string' ? ` (${card.id})` : ''}`;
  const need = (ok, what) => ok || fail(`${where}: ${what}`);
  need(card && typeof card === 'object', 'is not an object');
  need(typeof card.id === 'string' && card.id, 'has no id');
  need(TRACKS.includes(card.track), `has unknown track ${JSON.stringify(card.track)}`);
  need(typeof card.title === 'string', 'has no title');
  for (const side of ['donor', 'recipient']) {
    need(typeof card[side]?.model_id === 'string' && card[side].model_id, `has no ${side}.model_id`);
  }
  need(card.transform && Array.isArray(card.transform.apply_order), 'has no transform.apply_order');
  need(card.evaluation && typeof card.evaluation.primary_metric === 'string', 'has no evaluation.primary_metric');
  need(card.evaluation.baselines && typeof card.evaluation.baselines === 'object', 'has no evaluation.baselines');
  need(typeof card.attribution?.author === 'string' && typeof card.attribution?.date === 'string', 'has no attribution');
}

const isPullable = (entry) =>
  entry.transform.tensor_format === 'safetensors'
  && SHA256_RE.test(entry.transform.artifact_sha256 ?? '')
  && entry.transform.fixture != null
  && Number.isInteger(entry.donor.dim) && Number.isInteger(entry.recipient.dim)
  && entry.verification?.schema_ok !== false
  && entry.verification?.sha256_ok !== false
  && entry.verification?.fixture_ok !== false;

/** Size of the local weights file, when this checkout has it. */
async function weightsBytes(card) {
  const file = card.transform.artifact_url;
  if (typeof file !== 'string' || file.includes('/') || file.includes('\\') || !file.endsWith('.safetensors')) return null;
  const candidates = [new URL(`registry/cards/${file}`, repo)];
  for (const dir of ['artifacts/runs-v3/', 'artifacts/runs/']) {
    try {
      for (const run of await readdir(new URL(dir, repo))) {
        candidates.push(new URL(`${dir}${run}/${file}`, repo));
      }
    } catch {
      // No local runs directory (for example on the deploy builder).
    }
  }
  for (const candidate of candidates) {
    try {
      return (await stat(candidate)).size;
    } catch {
      // Try the next location.
    }
  }
  return null;
}

let index;
try {
  index = JSON.parse(await readFile(indexUrl, 'utf8'));
} catch (error) {
  fail(`cannot read ${indexUrl.pathname}: ${error.message}. Run \`platoskey build-index\` first; there is no sample fallback.`);
}
if (!Array.isArray(index?.cards) || typeof index.generated_at !== 'string') fail('index has no cards array or generated_at');
index.cards.forEach(assertCard);

const pairKey = (track, donor, recipient) => `${track}\u0000${donor.toLowerCase()}\u0000${recipient.toLowerCase()}`;
const keys = [];
const names = new Set();
for (const entry of index.cards.filter(isPullable)) {
  const { card_path: _path, verification: _verification, ...card } = entry;
  // Same rule as the hub API: author-supplied shell text is never published.
  card.evaluation = { ...card.evaluation, repro_command: null };
  const name = hubName(card.id);
  if (names.has(name)) fail(`two cards map to the hub name ${name}`);
  names.add(name);
  keys.push({
    owner,
    name,
    card,
    track: card.track,
    donor_model: card.donor.model_id,
    recipient_model: card.recipient.model_id,
    artifact_sha256: card.transform.artifact_sha256,
    artifact_bytes: await weightsBytes(card),
    artifact_url: null,
    hosted: false,
    pulls: null,
    created_at: `${card.attribution.date}T00:00:00Z`,
    reproductions_count: 0,
    reproducer_handles: [],
  });
}
keys.sort((a, b) => a.name.localeCompare(b.name));

const byPair = new Map(keys.map((key) => [pairKey(key.track, key.donor_model, key.recipient_model), key]));
const requests = [];
const seen = new Set();
for (const card of index.cards.filter((entry) => !isPullable(entry))) {
  const pair = pairKey(card.track, card.donor.model_id, card.recipient.model_id);
  if (seen.has(pair)) continue;
  seen.add(pair);
  const fulfilled = byPair.get(pair);
  requests.push({
    id: `registry:${card.id}`,
    track: card.track,
    donor_model: card.donor.model_id,
    recipient_model: card.recipient.model_id,
    note: card.title.slice(0, 280),
    source_url: https(card.attribution.source_url) ?? https(card.transform.artifact_url),
    created_at: `${card.attribution.date}T00:00:00Z`,
    author: card.attribution.author,
    votes: null,
    fulfilled_owner: fulfilled?.owner ?? null,
    fulfilled_name: fulfilled?.name ?? null,
  });
}

const data = new URL('src/data/', web);
const publicSpec = new URL('public/spec/', web);
await mkdir(data, { recursive: true });
await mkdir(publicSpec, { recursive: true });
await copyFile(new URL('spec/key-card-v0.schema.json', repo), new URL('key-card-v0.schema.json', publicSpec));

// Evidence behind each key's numbers (registry/evidence/<card id>/, written by
// scripts/publish_registry.py) is served as static files at /evidence/<owner>/<name>/.
const publicEvidence = new URL('public/evidence/', web);
await rm(publicEvidence, { recursive: true, force: true });
const evidence = {};
for (const key of keys) {
  const source = new URL(`registry/evidence/${key.card.id}/`, repo);
  let files = [];
  try {
    files = (await readdir(source)).filter((file) => /^[a-z_]+\.(?:json|jsonl\.gz)$/.test(file)).sort();
  } catch {
    // No published evidence for this card.
  }
  if (!files.length) continue;
  const target = new URL(`${key.owner}/${key.name}/`, publicEvidence);
  await mkdir(target, { recursive: true });
  for (const file of files) await copyFile(new URL(file, source), new URL(file, target));
  evidence[`${key.owner}/${key.name}`] = files;
}

async function writeJson(name, value) {
  const destination = new URL(name, data);
  const temporary = new URL(`${name}.${process.pid}.tmp`, data);
  try {
    await writeFile(temporary, `${JSON.stringify(value, null, 1)}\n`);
    await rename(temporary, destination);
  } finally {
    await rm(temporary, { force: true });
  }
}
await writeJson('registry.json', { generated_at: index.generated_at, owner, keys, requests });
await writeJson('evidence.json', evidence);
console.log(`Registry snapshot ${index.generated_at}: ${keys.length} keys (${Object.keys(evidence).length} with evidence), ${requests.length} requests (from ${index.cards.length} cards)`);
