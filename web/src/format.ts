import type { Evaluation, Track } from '../shared/card';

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
};

export const readable = (value: string) => value.replaceAll('_', ' ');
export const shortModel = (value: string) => value.split('/').at(-1) || value;
export const baselineLabel = (name: string) => (Object.hasOwn(baselineLabels, name) ? baselineLabels[name] : readable(name));
export const isControl = (name: string) => /control|shuffl|random|mean_key|unpatched/i.test(name);
export const metricLabel = (evaluation: Evaluation) => evaluation.primary_metric_label || readable(evaluation.primary_metric);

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

/** The strongest baseline the card reports: the number the key has to beat. */
export function bestBaseline(evaluation: Evaluation): { name: string; value: number } | null {
  let best: { name: string; value: number } | null = null;
  for (const [name, value] of Object.entries(evaluation.baselines)) {
    if (typeof value === 'number' && (!best || value > best.value)) best = { name, value };
  }
  return best;
}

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
