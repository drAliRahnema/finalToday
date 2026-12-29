import type { JobSummary } from '../types';

/** Map a backend stage token (e.g. `oracle:12/96`, `model:loading`) to a label. */
export function stageLabel(t: (key: string) => string, stage: string | null | undefined): string {
  if (!stage) return '';
  const [head, detail] = stage.split(':', 2);
  const map: Record<string, string> = {
    queued: 'stage_queued',
    starting: 'stage_starting',
    tokenizing: 'stage_tokenizing',
    generating_continuation: 'stage_generating_continuation',
    capturing_attention: 'stage_capturing_attention',
    evaluating_methods: 'stage_evaluating_methods',
    finalizing: 'stage_finalizing',
    done: 'stage_done',
    error: 'error_title',
    cancelled: 'status_cancelled',
    model: 'stage_model_loading',
    oracle: detail === 'reference' ? 'stage_oracle_reference' : 'stage_oracle',
    methods: 'stage_methods',
  };
  const key = map[head] ?? head;
  const label = t(key);
  if (detail) return `${label} · ${detail}`;
  return label;
}

export function statusLabel(t: (key: string) => string, status: string): string {
  const map: Record<string, string> = {
    queued: 'status_queued',
    running: 'status_running',
    done: 'status_done',
    error: 'status_error',
    cancelled: 'status_cancelled',
  };
  return t(map[status] ?? status);
}

export function configSummary(job: Pick<JobSummary, 'config'>): string {
  const c = job.config || {};
  const parts: string[] = [];
  if (c.m !== undefined) parts.push(`m=${c.m}`);
  if (c.frac !== undefined) parts.push(`frac=${c.frac}`);
  if (c.sink !== undefined) parts.push(`sink=${c.sink}`);
  if (c.max_tokens !== undefined) parts.push(`cap=${c.max_tokens}`);
  if (c.dataset_idx !== undefined) parts.push(`item=${c.dataset_idx}`);
  return parts.join(' · ');
}

export function downloadText(filename: string, content: string, mime = 'application/json'): void {
  const blob = new Blob([content], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function categoryLabel(t: (key: string) => string, category: string): string {
  const known = [
    'qa_short', 'math_cot', 'mcq', 'code', 'multi_turn', 'qa_multidoc', 'niah', 'kv',
    'math_hard_think', 'chat_multiturn', 'tool_call', 'persian_fertility', 'synth_niah', 'synth_kv', 'qa_multidoc',
  ];
  if (known.includes(category)) {
    const candidate = t(`category_${category}`);
    if (candidate !== `category_${category}`) return candidate;
  }
  return category.replace(/_/g, ' ');
}
