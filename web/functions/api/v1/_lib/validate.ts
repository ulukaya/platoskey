// Hand-written Key Card v0 validator for the hub. It mirrors spec/key-card-v0.schema.json
// (no schema compiler: Workers forbid runtime code generation) and adds the hub's own
// rules on top:
//
//   * weights must be safetensors, with a W tensor and a numerical fixture, so every pull
//     can be checked end to end;
//   * every URL must be https:// with no embedded credentials;
//   * model ids and revisions use a shell-safe character set;
//   * author-supplied shell text (`evaluation.repro_command`) is dropped, and self-declared
//     "verified" statuses are downgraded: the hub derives trust from attestations;
//   * strings are length-capped and may not contain control or bidi-override characters;
//   * unknown fields are dropped, so the stored card contains only what was validated.

import { httpsUrl, NAME_RE, SHA256_RE, TRACKS } from '../../../../shared/card';
import type { Endpoint, KeyCard, Track } from '../../../../shared/card';
import { MAX_CARD_BYTES } from './limits';

const STATUSES = ['verified_reproduced', 'verified_original', 'author_reported', 'failed_or_limited'] as const;
const DIRECTIONS = ['donor_to_recipient_patch', 'query_to_old_index', 'doc_to_new_index', 'symmetric_retrieval', 'encoder_swap', 'vision_to_vision'];
const REGIMES = ['base_to_base', 'instruct_to_instruct_raw', 'instruct_to_instruct_chat', 'base_to_instruct', 'instruct_to_base', 'out_of_domain', 'in_domain_disjoint', 'in_domain_index_sample'];
const VARIANTS = ['base', 'instruct', 'embedding', 'vision', 'diffusion_encoder', 'multimodal'];
const METHODS = ['orthogonal_procrustes', 'scaled_procrustes', 'semi_orthogonal', 'ridge', 'lstsq', 'low_rank_svd', 'multi_layer_ridge', 'trained_projector', 'composed'];
const OP_TENSOR: Record<string, string | null> = {
  l2_normalize_src: null,
  center_src: 'mu_src',
  matmul_W: 'W',
  scale: 'scale',
  add_bias: 'bias',
  add_mu_tgt: 'mu_tgt',
  l2_normalize_out: null,
};
const ROLES = ['W', 'mu_src', 'mu_tgt', 'scale', 'bias'];

const CARD_ID_RE = /^[a-z0-9][a-z0-9._-]{2,120}$/;
/** Hugging Face style id, or a bare/namespaced API model name. No spaces, quotes or shell metacharacters. */
export const MODEL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]*(?:\/[A-Za-z0-9][A-Za-z0-9._:-]*)?$/;
const REVISION_RE = /^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$/;
const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;
const METRIC_KEY_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;
const COMMIT_RE = /^[0-9a-f]{7,64}$/;
// C0 controls, DEL, C1 controls, line/paragraph separators, bidi embeddings/overrides/isolates.
const UNSAFE_CHARS = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u2028\u2029\u202a-\u202e\u2066-\u2069]/;
const LINE_BREAKS = /[\n\t]/;

type Obj = Record<string, unknown>;
const isObj = (value: unknown): value is Obj => typeof value === 'object' && value !== null && !Array.isArray(value);
const isInt = (value: unknown): value is number => typeof value === 'number' && Number.isSafeInteger(value);
const isFiniteNumber = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && Math.abs(value) <= 1e9;

class Check {
  readonly errors: string[] = [];

  fail(path: string, message: string): undefined {
    if (this.errors.length < 25) this.errors.push(`${path}: ${message}`);
    return undefined;
  }

  /** Required single- or multi-line text. */
  text(value: unknown, path: string, max: number, options: { multiline?: boolean; pattern?: RegExp } = {}): string | undefined {
    if (typeof value !== 'string') return this.fail(path, 'must be a string');
    if (!value.length || value.length > max) return this.fail(path, `must be 1-${max} characters`);
    if (UNSAFE_CHARS.test(value) || (!options.multiline && LINE_BREAKS.test(value))) {
      return this.fail(path, 'contains control or bidi-override characters');
    }
    if (options.pattern && !options.pattern.test(value)) return this.fail(path, 'has an invalid format');
    return value;
  }

  optionalText(value: unknown, path: string, max: number, options: { multiline?: boolean; pattern?: RegExp } = {}): string | null {
    if (value === undefined || value === null) return null;
    return this.text(value, path, max, options) ?? null;
  }

  oneOf<T extends string>(value: unknown, path: string, allowed: readonly T[]): T | undefined {
    if (typeof value !== 'string' || !allowed.includes(value as T)) return this.fail(path, `must be one of ${allowed.join(', ')}`);
    return value as T;
  }

  int(value: unknown, path: string, min: number, max: number): number | undefined {
    if (!isInt(value) || value < min || value > max) return this.fail(path, `must be an integer in [${min}, ${max}]`);
    return value;
  }

  optionalInt(value: unknown, path: string, min: number, max: number): number | null {
    if (value === undefined || value === null) return null;
    return this.int(value, path, min, max) ?? null;
  }

  number(value: unknown, path: string): number | undefined {
    if (!isFiniteNumber(value)) return this.fail(path, 'must be a finite number');
    return value;
  }

  optionalNumber(value: unknown, path: string): number | null {
    if (value === undefined || value === null) return null;
    return this.number(value, path) ?? null;
  }

  optionalBool(value: unknown, path: string): boolean | null {
    if (value === undefined || value === null) return null;
    if (typeof value !== 'boolean') return this.fail(path, 'must be a boolean') ?? null;
    return value;
  }

  httpsUrl(value: unknown, path: string): string | null {
    if (value === undefined || value === null) return null;
    const url = httpsUrl(value);
    if (!url) return this.fail(path, 'must be an https:// URL without credentials') ?? null;
    return url;
  }

  numbers(value: unknown, path: string, min: number, max: number): number[] | undefined {
    if (!Array.isArray(value) || value.length < min || value.length > max || !value.every(isFiniteNumber)) {
      return this.fail(path, `must be an array of ${min}-${max} finite numbers`);
    }
    return value as number[];
  }
}

function endpoint(check: Check, value: unknown, path: string): Endpoint | undefined {
  if (!isObj(value)) return check.fail(path, 'must be an object');
  const layer = value.layer;
  let layerOut: number | number[] | null = null;
  if (Array.isArray(layer)) {
    if (layer.length > 64 || !layer.every((item) => isInt(item) && Math.abs(item) <= 100000)) check.fail(`${path}.layer`, 'must be an integer or a short array of integers');
    else layerOut = layer as number[];
  } else if (layer !== undefined && layer !== null) {
    layerOut = check.int(layer, `${path}.layer`, -100000, 100000) ?? null;
  }
  const normalize = value.normalize_input;
  if (normalize !== undefined && typeof normalize !== 'boolean') check.fail(`${path}.normalize_input`, 'must be a boolean');
  return {
    model_id: check.text(value.model_id, `${path}.model_id`, 200, { pattern: MODEL_ID_RE }) ?? '',
    revision: check.optionalText(value.revision, `${path}.revision`, 100, { pattern: REVISION_RE }),
    family: check.text(value.family, `${path}.family`, 100) ?? '',
    variant: (check.oneOf(value.variant, `${path}.variant`, VARIANTS) ?? 'base') as Endpoint['variant'],
    // The schema also allows an array of dims; a hub key is one linear map, so one integer.
    dim: check.int(value.dim, `${path}.dim`, 1, 1_000_000) ?? 0,
    dtype: check.optionalText(value.dtype, `${path}.dtype`, 32),
    layer: layerOut,
    hook: check.optionalText(value.hook, `${path}.hook`, 100),
    token_position: check.optionalText(value.token_position, `${path}.token_position`, 100),
    prompt_template: check.optionalText(value.prompt_template, `${path}.prompt_template`, 2000, { multiline: true }),
    prefix: check.optionalText(value.prefix, `${path}.prefix`, 500, { multiline: true }),
    normalize_input: normalize === true,
    license: check.optionalText(value.license, `${path}.license`, 100),
  };
}

function transform(check: Check, value: unknown): KeyCard['transform'] | undefined {
  const path = '$.transform';
  if (!isObj(value)) return check.fail(path, 'must be an object');

  const order: string[] = [];
  if (!Array.isArray(value.apply_order) || !value.apply_order.length || value.apply_order.length > 16) {
    check.fail(`${path}.apply_order`, 'must be an array of 1-16 ops');
  } else {
    value.apply_order.forEach((op, index) => {
      const known = check.oneOf(op, `${path}.apply_order[${index}]`, Object.keys(OP_TENSOR));
      if (known) order.push(known);
    });
    if (!order.includes('matmul_W')) check.fail(`${path}.apply_order`, 'must include matmul_W');
  }

  if ((value.tensor_format ?? 'safetensors') !== 'safetensors') {
    check.fail(`${path}.tensor_format`, 'the hub only accepts safetensors weights');
  }

  const names: Record<string, string> = {};
  if (!isObj(value.tensor_names)) {
    check.fail(`${path}.tensor_names`, 'must map tensor roles to stored names');
  } else {
    for (const [role, stored] of Object.entries(value.tensor_names)) {
      if (!ROLES.includes(role)) check.fail(`${path}.tensor_names.${role}`, `unknown role; allowed: ${ROLES.join(', ')}`);
      else {
        const name = check.text(stored, `${path}.tensor_names.${role}`, 128);
        if (name) names[role] = name;
      }
    }
    if (!names.W) check.fail(`${path}.tensor_names`, 'must name the W tensor');
    for (const op of order) {
      const role = OP_TENSOR[op];
      if (role && !names[role]) check.fail(`${path}.apply_order`, `op ${op} needs tensor role ${role}, which tensor_names does not provide`);
    }
  }

  let fixture: KeyCard['transform']['fixture'] = null;
  if (!isObj(value.fixture)) {
    check.fail(`${path}.fixture`, 'is required: the hub only lists keys whose numerical fixture can be checked on pull');
  } else {
    const f = value.fixture;
    const atol = f.atol === undefined ? 1e-4 : check.number(f.atol, `${path}.fixture.atol`);
    if (atol !== undefined && !(atol > 0 && atol <= 0.01)) check.fail(`${path}.fixture.atol`, 'must be in (0, 0.01]');
    fixture = {
      seed: check.int(f.seed, `${path}.fixture.seed`, 0, Number.MAX_SAFE_INTEGER) ?? 0,
      input_head: f.input_head === undefined ? [] : check.numbers(f.input_head, `${path}.fixture.input_head`, 0, 64) ?? [],
      expected_output_head: check.numbers(f.expected_output_head, `${path}.fixture.expected_output_head`, 1, 64) ?? [],
      atol: atol ?? 1e-4,
    };
  }

  const sha = value.artifact_sha256;
  if (sha !== undefined && sha !== null && !(typeof sha === 'string' && SHA256_RE.test(sha))) {
    check.fail(`${path}.artifact_sha256`, 'must be 64 lowercase hex characters');
  }
  const ridge = check.optionalNumber(value.ridge_lambda, `${path}.ridge_lambda`);
  if (ridge !== null && ridge < 0) check.fail(`${path}.ridge_lambda`, 'must be >= 0');

  return {
    method: check.oneOf(value.method, `${path}.method`, METHODS) ?? '',
    apply_order: order,
    matrix_orientation: check.oneOf(value.matrix_orientation ?? 'row_vector_xW', `${path}.matrix_orientation`, ['row_vector_xW', 'col_vector_Wx'] as const) ?? 'row_vector_xW',
    rank: check.optionalInt(value.rank, `${path}.rank`, 1, 1_000_000),
    ridge_lambda: ridge,
    tensor_format: 'safetensors',
    // Both are overwritten by the API with the values it verified.
    artifact_url: null,
    artifact_sha256: typeof sha === 'string' ? sha : null,
    tensor_names: names,
    fixture,
  };
}

function evaluation(check: Check, value: unknown): KeyCard['evaluation'] | undefined {
  const path = '$.evaluation';
  if (!isObj(value)) return check.fail(path, 'must be an object');

  let ci: [number, number] | null = null;
  if (value.ci_95 !== undefined && value.ci_95 !== null) {
    const pair = check.numbers(value.ci_95, `${path}.ci_95`, 2, 2);
    if (pair) {
      if (pair[0] > pair[1]) check.fail(`${path}.ci_95`, 'lower bound exceeds upper bound');
      else ci = [pair[0], pair[1]];
    }
  }

  const baselines: Record<string, number | null> = {};
  if (!isObj(value.baselines)) check.fail(`${path}.baselines`, 'must be an object');
  else if (Object.keys(value.baselines).length > 32) check.fail(`${path}.baselines`, 'allows at most 32 entries');
  else {
    for (const [name, item] of Object.entries(value.baselines)) {
      if (!METRIC_KEY_RE.test(name)) check.fail(`${path}.baselines`, `invalid baseline name ${JSON.stringify(name.slice(0, 40))}`);
      else baselines[name] = check.optionalNumber(item, `${path}.baselines.${name}`);
    }
  }

  const secondary: Record<string, number | string | boolean | null> = {};
  if (value.secondary_metrics !== undefined) {
    if (!isObj(value.secondary_metrics) || Object.keys(value.secondary_metrics).length > 64) {
      check.fail(`${path}.secondary_metrics`, 'must be an object with at most 64 entries');
    } else {
      for (const [name, item] of Object.entries(value.secondary_metrics)) {
        const itemPath = `${path}.secondary_metrics.${name.slice(0, 40)}`;
        if (!METRIC_KEY_RE.test(name)) check.fail(itemPath, 'invalid metric name');
        else if (item === null || typeof item === 'boolean') secondary[name] = item;
        else if (typeof item === 'number') secondary[name] = check.number(item, itemPath) ?? null;
        else secondary[name] = check.text(item, itemPath, 500) ?? null;
      }
    }
  }

  return {
    dataset_id: check.text(value.dataset_id, `${path}.dataset_id`, 200) ?? '',
    dataset_hash: check.optionalText(value.dataset_hash, `${path}.dataset_hash`, 200),
    n_eval: check.optionalInt(value.n_eval, `${path}.n_eval`, 0, 1_000_000_000),
    primary_metric: check.text(value.primary_metric, `${path}.primary_metric`, 100) ?? '',
    ...(value.primary_metric_label === undefined ? {} : { primary_metric_label: check.text(value.primary_metric_label, `${path}.primary_metric_label`, 200) ?? '' }),
    score: check.optionalNumber(value.score, `${path}.score`),
    ci_95: ci,
    baselines,
    secondary_metrics: secondary,
    // Author-supplied shell text is never stored: a copyable command on a hub is a
    // paste-to-run attack. The site generates its commands from the slug.
    repro_command: null,
    evaluator_commit: check.optionalText(value.evaluator_commit, `${path}.evaluator_commit`, 64, { pattern: COMMIT_RE }),
  };
}

export type CardResult = { ok: true; card: KeyCard } | { ok: false; errors: string[] };

/** Validate an untrusted Key Card and return the normalized copy the hub will store. */
export function validateCard(input: unknown): CardResult {
  const check = new Check();
  if (!isObj(input)) return { ok: false, errors: ['$: card must be a JSON object'] };
  let size = 0;
  try {
    size = new TextEncoder().encode(JSON.stringify(input)).byteLength;
  } catch {
    return { ok: false, errors: ['$: card is not serializable'] };
  }
  if (size > MAX_CARD_BYTES) return { ok: false, errors: [`$: card is larger than ${MAX_CARD_BYTES} bytes`] };

  if (input.schema_version !== '0.1.0') check.fail('$.schema_version', 'must equal "0.1.0"');
  const status = check.oneOf(input.status, '$.status', STATUSES);
  const regime = input.regime === undefined || input.regime === null ? null : check.oneOf(input.regime, '$.regime', REGIMES) ?? null;

  let failureModes: string[] = [];
  if (input.failure_modes !== undefined) {
    if (!Array.isArray(input.failure_modes) || input.failure_modes.length > 20) check.fail('$.failure_modes', 'must be an array of at most 20 strings');
    else failureModes = input.failure_modes.flatMap((mode, index) => check.text(mode, `$.failure_modes[${index}]`, 500, { multiline: true }) ?? []);
  }

  let calibration: KeyCard['calibration'];
  if (input.calibration !== undefined) {
    if (!isObj(input.calibration)) check.fail('$.calibration', 'must be an object');
    else {
      const c = input.calibration;
      calibration = {
        ...(c.dataset_id === undefined ? {} : { dataset_id: check.text(c.dataset_id, '$.calibration.dataset_id', 200) ?? '' }),
        dataset_hash: check.optionalText(c.dataset_hash, '$.calibration.dataset_hash', 200),
        n_samples: check.optionalInt(c.n_samples, '$.calibration.n_samples', 0, 1_000_000_000),
        split_strategy: check.optionalText(c.split_strategy, '$.calibration.split_strategy', 500),
        leak_filtered: check.optionalBool(c.leak_filtered, '$.calibration.leak_filtered'),
        outlier_filtered: check.optionalBool(c.outlier_filtered, '$.calibration.outlier_filtered'),
      };
    }
  }

  let attribution: KeyCard['attribution'] = { author: '', date: '' };
  if (!isObj(input.attribution)) check.fail('$.attribution', 'must be an object');
  else {
    const a = input.attribution;
    attribution = {
      author: check.text(a.author, '$.attribution.author', 200) ?? '',
      author_url: check.httpsUrl(a.author_url, '$.attribution.author_url'),
      source_url: check.httpsUrl(a.source_url, '$.attribution.source_url'),
      verified_by: null,
      date: check.text(a.date, '$.attribution.date', 10, { pattern: DATE_RE }) ?? '',
    };
  }

  const summary = input.summary === undefined ? undefined : check.text(input.summary, '$.summary', 1000, { multiline: true });
  const notes = input.notes === undefined ? undefined : check.text(input.notes, '$.notes', 4000, { multiline: true });
  const card: KeyCard = {
    schema_version: '0.1.0',
    id: check.text(input.id, '$.id', 121, { pattern: CARD_ID_RE }) ?? '',
    track: (check.oneOf(input.track, '$.track', TRACKS) ?? 'llm') as Track,
    // "verified_*" is a claim only attestations can back; pushes are author-reported.
    status: status === 'failed_or_limited' ? 'failed_or_limited' : 'author_reported',
    title: check.text(input.title, '$.title', 200) ?? '',
    ...(summary === undefined ? {} : { summary }),
    direction: check.oneOf(input.direction, '$.direction', DIRECTIONS) ?? '',
    regime,
    donor: endpoint(check, input.donor, '$.donor')!,
    recipient: endpoint(check, input.recipient, '$.recipient')!,
    transform: transform(check, input.transform)!,
    ...(calibration === undefined ? {} : { calibration }),
    evaluation: evaluation(check, input.evaluation)!,
    failure_modes: failureModes,
    ...(notes === undefined ? {} : { notes }),
    attribution,
  };
  return check.errors.length ? { ok: false, errors: check.errors } : { ok: true, card };
}

export function validateName(value: unknown): string | null {
  return typeof value === 'string' && NAME_RE.test(value) && !value.endsWith('.json') ? value : null;
}

/** Free-text model name for the request board (not used in any command). */
export function requestModel(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const text = value.trim();
  if (text.length < 2 || text.length > 200 || UNSAFE_CHARS.test(text) || LINE_BREAKS.test(text)) return null;
  return text;
}

export function shortText(value: unknown, max: number): string | null | undefined {
  if (value === undefined || value === null || value === '') return null;
  if (typeof value !== 'string') return undefined;
  const text = value.trim();
  if (text.length > max || UNSAFE_CHARS.test(text) || LINE_BREAKS.test(text)) return undefined;
  return text || null;
}

export { isObj, isInt, isFiniteNumber };
