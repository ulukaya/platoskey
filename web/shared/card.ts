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

/**
 * The only shell text the site ever offers for copying. It is built from the slug and
 * nothing else: both halves are restricted to [A-Za-z0-9._-], so no author-supplied
 * string can reach a user's terminal.
 */
export function pullCommand(owner: string, name: string): string {
  if (!HANDLE_RE.test(owner) || !NAME_RE.test(name)) throw new Error('invalid key slug');
  return `platoskey pull ${owner}/${name}`;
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
