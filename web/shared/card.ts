// Types and rules shared by the site (src/) and the API (functions/). No runtime dependencies.

export type Track = 'llm' | 'embeddings' | 'vision';
export const TRACKS: readonly Track[] = ['llm', 'embeddings', 'vision'];

/** Key name: the second half of an `owner/name` slug. */
export const NAME_RE = /^[a-z0-9][a-z0-9._-]{2,63}$/;
/** GitHub login. */
export const HANDLE_RE = /^[A-Za-z0-9][A-Za-z0-9-]{0,38}$/;
export const SHA256_RE = /^[0-9a-f]{64}$/;

export interface Endpoint {
  model_id: string;
  family: string;
  variant: 'base' | 'instruct' | 'embedding' | 'vision' | 'diffusion_encoder' | 'multimodal';
  dim: number | number[];
  revision?: string | null;
  dtype?: string | null;
  layer?: number | number[] | null;
  hook?: string | null;
  token_position?: string | null;
  prompt_template?: string | null;
  prefix?: string | null;
  normalize_input?: boolean;
  license?: string | null;
}

export interface Fixture {
  seed?: number;
  input_head?: number[];
  expected_output_head?: number[];
  atol?: number;
}

export interface Evaluation {
  dataset_id: string;
  dataset_hash?: string | null;
  n_eval?: number | null;
  primary_metric: string;
  primary_metric_label?: string;
  score: number | null;
  ci_95?: [number, number] | null;
  baselines: Record<string, number | null>;
  secondary_metrics?: Record<string, number | string | boolean | null>;
  repro_command?: string | null;
  evaluator_commit?: string | null;
}

export interface KeyCard {
  schema_version: '0.1.0';
  id: string;
  track: Track;
  status: 'verified_reproduced' | 'verified_original' | 'author_reported' | 'failed_or_limited';
  title: string;
  summary?: string;
  direction: string;
  regime?: string | null;
  donor: Endpoint;
  recipient: Endpoint;
  transform: {
    method: string;
    apply_order: string[];
    matrix_orientation?: 'row_vector_xW' | 'col_vector_Wx';
    rank?: number | null;
    ridge_lambda?: number | null;
    tensor_format?: 'safetensors' | 'npz' | 'external_none';
    artifact_url?: string | null;
    artifact_sha256?: string | null;
    tensor_names?: Record<string, string>;
    fixture?: Fixture | null;
  };
  calibration?: {
    dataset_id?: string;
    dataset_hash?: string | null;
    n_samples?: number | null;
    split_strategy?: string | null;
    leak_filtered?: boolean | null;
    outlier_filtered?: boolean | null;
  };
  evaluation: Evaluation;
  failure_modes?: string[];
  notes?: string;
  attribution: {
    author: string;
    author_url?: string | null;
    source_url?: string | null;
    verified_by?: string | null;
    date: string;
  };
}

/** One published key, as returned by the `published_keys_with_stats` view. */
export interface KeyRow {
  owner: string;
  name: string;
  card: KeyCard;
  track: Track;
  donor_model: string;
  recipient_model: string;
  artifact_sha256: string;
  /** null only in the static snapshot, when the weights file was not found at build time. */
  artifact_bytes: number | null;
  /** null in the static snapshot: nothing is hosted until the hub is live. */
  artifact_url: string | null;
  hosted: boolean;
  /** null in the static snapshot: there is no counter to read. */
  pulls: number | null;
  created_at: string;
  reproductions_count: number;
  reproducer_handles: string[];
}

/** One row of the request board, as returned by the `requests_with_votes` view. */
export interface RequestRow {
  id: string;
  track: Track;
  donor_model: string;
  recipient_model: string;
  note: string | null;
  source_url: string | null;
  created_at: string;
  author: string | null;
  /** null in the static snapshot. */
  votes: number | null;
  fulfilled_owner: string | null;
  fulfilled_name: string | null;
}

// Closed-API policy: keys whose donor or recipient is a hosted, weights-unavailable model
// are allowed, and always carry a notice. An endpoint counts as closed when the card says
// so through `license`, or when the model id names a provider that only ships an API.
const CLOSED_LICENSES = new Set(['proprietary', 'proprietary-api', 'closed', 'closed-api', 'api-only']);
const CLOSED_MODEL_ID = new RegExp(
  '^(?:' +
    '(?:openai|anthropic|voyage|voyageai|cohere|gemini|vertex|vertexai|azure|bedrock|mistral-api)[/:]' +
    '|text-embedding-(?:3|ada)' +
    '|gemini-embedding|text-embedding-00\\d|embedding-00\\d' +
    '|voyage-' +
    '|embed-(?:english|multilingual|v\\d)' +
    '|(?:amazon\\.)?titan-embed' +
  ')',
  'i',
);

export function isClosedApi(endpoint: Pick<Endpoint, 'model_id' | 'license'>): boolean {
  const license = (endpoint.license ?? '').trim().toLowerCase();
  return CLOSED_LICENSES.has(license) || CLOSED_MODEL_ID.test(endpoint.model_id.trim());
}

export function closedApiSides(card: Pick<KeyCard, 'donor' | 'recipient'>): Array<'donor' | 'recipient'> {
  return (['donor', 'recipient'] as const).filter((side) => isClosedApi(card[side]));
}

export interface NamedScore {
  name: string;
  value: number;
}

/** Baselines that show what the score is without the right map (shuffled pairs, a random rotation, the mean, no patch). */
export const isControl = (name: string) => /control|shuffl|random|mean_key|unpatched/i.test(name);

/**
 * The same operation done without a cross-model map: the recipient patched with its own
 * state, or the searched space's own model. A key is read as a share of this, which is why
 * it is a reference and not a baseline to beat (it is measured, though, not a ceiling).
 */
export function referenceScore(card: Pick<KeyCard, 'direction' | 'evaluation'>): NamedScore | null {
  const name = { donor_to_recipient_patch: 'self_swap', query_to_old_index: 'old_native', doc_to_new_index: 'new_native' }[card.direction];
  const value = name === undefined ? null : card.evaluation.baselines[name];
  return name !== undefined && typeof value === 'number' ? { name, value } : null;
}

/** The highest-scoring control. */
export function topControl(evaluation: Pick<Evaluation, 'baselines'>): NamedScore | null {
  let top: NamedScore | null = null;
  for (const [name, value] of Object.entries(evaluation.baselines)) {
    if (isControl(name) && typeof value === 'number' && (!top || value > top.value)) top = { name, value };
  }
  return top;
}

/** Marks a card whose evaluation `platoskey reproduce` can repeat. */
export function harnessOf(card: Pick<KeyCard, 'evaluation'>): string | null {
  const harness = card.evaluation.secondary_metrics?.['protocol.harness'];
  return typeof harness === 'string' && /^platoskey\.[a-z_]+\/\d+$/.test(harness) ? harness : null;
}

export const COMMITTED_KEY_NAME = 'bge-base-to-minilm-query-scifact-index';

export function isGemmaKey(card: Pick<KeyCard, 'donor' | 'recipient'>): boolean {
  return (card.donor.license ?? '').toLowerCase() === 'gemma' || (card.recipient.license ?? '').toLowerCase() === 'gemma';
}

function validName(name: string): string {
  if (!NAME_RE.test(name)) throw new Error('invalid key name');
  return name;
}

function slug(owner: string, name: string): string {
  if (!HANDLE_RE.test(owner) || !NAME_RE.test(name)) throw new Error('invalid key slug');
  return `${owner}/${name}`;
}

/**
 * The only text the site ever offers for copying is built here, from the slug and from
 * integers the card validator has checked. Both halves of a slug are restricted to
 * [A-Za-z0-9._-], so no author-supplied string can reach a user's terminal or editor.
 */
export function pullCommand(owner: string, name: string): string {
  return `platoskey pull ${slug(owner, name)}`;
}

export function reproduceCommand(owner: string, name: string): string {
  return `platoskey reproduce ${slug(owner, name)}`;
}

export function localVerifyCommand(name: string): string {
  return `platoskey verify registry/cards/${validName(name)}.card.json`;
}

export function localReproduceCommand(name: string): string {
  return `platoskey reproduce registry/cards/${validName(name)}.card.json`;
}

const wholeNumber = (value: unknown) => (typeof value === 'number' && Number.isSafeInteger(value) ? String(value) : '?');

function applyLine(card: Pick<KeyCard, 'track' | 'direction' | 'donor' | 'recipient'>): string {
  const shapes = `(n, ${wholeNumber(card.donor.dim)}) -> (n, ${wholeNumber(card.recipient.dim)})`;
  if (card.direction === 'donor_to_recipient_patch') {
    return `recipient_state = key.apply(donor_state)  # donor layer ${wholeNumber(card.donor.layer)} -> recipient layer ${wholeNumber(card.recipient.layer)}, ${shapes}`;
  }
  if (card.direction === 'query_to_old_index') return `old_space_queries = key.apply(new_queries)  # search the old index with these, ${shapes}`;
  if (card.direction === 'doc_to_new_index') return `new_space_docs = key.apply(old_docs)  # index these for the new model, ${shapes}`;
  return `mapped = key.apply(vectors)  # ${shapes}`;
}

/** Three lines of Python that apply a hub-pulled key, with the shapes and layers the card declares. */
export function usageSnippet(owner: string, name: string, card: Pick<KeyCard, 'track' | 'direction' | 'donor' | 'recipient'>): string {
  return `from platoskey import pull_key\nkey = pull_key("${slug(owner, name)}")\n${applyLine(card)}`;
}

/** Three lines of Python that apply a local key card, with the shapes and layers the card declares. */
export function localUsageSnippet(name: string, card: Pick<KeyCard, 'track' | 'direction' | 'donor' | 'recipient'>): string {
  return `from platoskey import load_key\nkey = load_key("registry/cards/${validName(name)}.card.json")\n${applyLine(card)}`;
}

/** https:// URL with no embedded credentials, or undefined. */
export function httpsUrl(value: unknown): string | undefined {
  if (typeof value !== 'string' || value.length > 1000) return undefined;
  try {
    const url = new URL(value);
    if (url.protocol !== 'https:' || url.username || url.password) return undefined;
    return url.href;
  } catch {
    return undefined;
  }
}
