import type { Evaluation, NamedScore, Track } from '../shared/card';

export const trackLabels: Record<Track, string> = { llm: 'LLM', embeddings: 'Embeddings', vision: 'Vision' };

const baselineLabels: Record<string, string> = {
  self_swap: 'self swap',
  shuffled_control: 'shuffled control',
  random_orthogonal: 'random orthogonal',
  mean_key: 'mean key',
  old_native: 'old native',
  new_native: 'new native',
  unpatched: 'unpatched',
  ridge: 'ridge',
  least_squares_scale: 'least-squares scale',
  norm_ratio_scale: 'norm-ratio scale',
  fit_all_facts: 'fit on all facts',
  fit_known_facts: 'fit on known facts',
  scaled_procrustes: 'with target mean',
  scaled_procrustes_no_mu_tgt: 'without target mean',
};

const regimeLabels: Record<string, string> = {
  out_of_domain: 'calibrated on out-of-domain text',
  in_domain_index_sample: 'calibrated on a sample of the index',
  in_domain_disjoint: 'calibrated in domain',
};

export const readable = (value: string) => value.replaceAll('_', ' ');
export const shortModel = (value: string) => value.split('/').at(-1) || value;
export const baselineLabel = (name: string) => (Object.hasOwn(baselineLabels, name) ? baselineLabels[name] : readable(name));
export const regimeLabel = (regime: string) => (Object.hasOwn(regimeLabels, regime) ? regimeLabels[regime] : readable(regime));
export const metricLabel = (evaluation: Evaluation) => evaluation.primary_metric_label || readable(evaluation.primary_metric);

/** "88% of self swap": the score as a share of the same operation done without a cross-model map. */
export function shareOfReference(score: number | null | undefined, reference: NamedScore | null): string | null {
  if (score == null || !reference || reference.value <= 0) return null;
  return `${Math.round((score / reference.value) * 100)}% of ${baselineLabel(reference.name)}`;
}

/** Format a metric value in the card's own scale (fractions of accuracy-like metrics as percentages). */
export function numericScore(evaluation: Evaluation, value: number): string {
  const metric = evaluation.primary_metric.toLowerCase();
  if (/%|_pct|percent/.test(metric)) return `${value.toFixed(1)}%`;
  if (/accuracy|top1_match_rate|task_success/.test(metric)) {
    const points = [evaluation.score, ...Object.values(evaluation.baselines), ...(evaluation.ci_95 ?? [])];
    const scale = points.some((point) => point != null && Math.abs(point) > 1) ? 1 : 100;
    return `${(value * scale).toFixed(1)}%`;
  }
  return value.toFixed(3);
}

export const formatScore = (evaluation: Evaluation, value: number | null | undefined) =>
  (value == null ? '—' : numericScore(evaluation, value));

export function formatBytes(bytes: number | null): string {
  if (bytes == null) return 'unknown';
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KB', 'MB', 'GB'];
  let value = bytes / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(value >= 100 ? 0 : 1)} ${units[unit]}`;
}

export const formatCount = (value: number | null) => (value == null ? '—' : value.toLocaleString('en-US'));
export const formatDate = (iso: string) => iso.slice(0, 10);
