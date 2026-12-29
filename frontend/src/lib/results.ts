import type { RunResult } from '../types';

type Cell = string | number | boolean | null | undefined;

function csvCell(value: Cell): string {
  if (value == null) return '';
  if (typeof value !== 'string') return String(value);
  // Keep spreadsheet formulas inert, including in arbitrary prompt tokens.
  const text = /^[\t\r\n]|^\s*[=+@-]/.test(value) ? `'${value}` : value;
  return `"${text.replaceAll('"', '""')}"`;
}

export function resultCsv(id: string, result: RunResult, kind: 'tokens' | 'methods'): string {
  const { model, protocol, schema, task } = result;
  const columns = ['run_id', 'schema', 'model_id', 'task', 'intervention', 'm_eff', 'frac', 'sink', 'budget'];
  const meta = [id, schema, model.id, task, protocol.intervention, protocol.m_eff, protocol.frac, protocol.sink, protocol.budget];
  let rows: Cell[][];
  if (kind === 'methods') {
    columns.push('name', 'group', 'spearman', 'kendall', 'recall_at_k', 'jaccard', 'delta_nll', 'kl_remove', 'kept_count', 'method_budget', 'has_scores');
    rows = (result.methods ?? []).map(m => [m.name, m.group, m.spearman, m.kendall, m.recall_at_k, m.jaccard, m.delta_nll, m.kl_remove, m.kept_count, m.budget, m.has_scores]);
  } else {
    const steps = Array.from({ length: protocol.m_eff }, (_, k) => k);
    columns.push('i', 'id', 'text', 'is_sink', 'importance', 'normalized', 'rank', 'kept_by_oracle', ...steps.map(k => `kl_${k}`));
    rows = result.tokens.map(t => [t.i, t.id, t.text, t.is_sink, t.importance, t.normalized, t.rank, t.kept_by_oracle,
      ...steps.map(k => result.oracle.diffs[t.i]?.[k])]);
  }
  return '\uFEFF' + [columns.join(','), ...rows.map(row => [...meta, ...row].map(csvCell).join(','))].join('\r\n');
}