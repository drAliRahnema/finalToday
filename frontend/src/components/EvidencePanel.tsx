import { RefreshCw } from 'lucide-react';
import { useApp } from '../context/AppContext';
import { useVisibleData } from '../hooks/useVisibleData';
import { api } from '../lib/api';
import { Badge, Button, Card, ErrorBanner, InfoNote, Spinner, fmtNum } from './ui';

export function EvidencePanel() {
  const { t, lang } = useApp();
  const fa = lang === 'fa';
  const { data, error, loading, refresh } = useVisibleData(api.evidence);
  return (
    <Card className="border-cyan-800/70" title={
      <span className="flex flex-wrap items-center gap-2">
        {fa ? 'اجراهای تازه' : 'Fresh runs'} <Badge tone="cyan">final_res</Badge>
      </span>
    } actions={
      <Button size="sm" loading={loading} onClick={refresh} icon={<RefreshCw size={14} />}>{t('refresh')}</Button>
    }>
      <div className="space-y-4">
        <InfoNote tone="warn">{t('evidence_scope')}</InfoNote>
        {loading && <Spinner label={t('loading')} />}
        {error && <ErrorBanner message={`${t('api_error')} · ${error}`} onRetry={refresh} retryLabel={t('retry')} />}
        {data && (
          <>
            {error && <p className="text-xs text-amber-200">{fa ? 'آخرین داده‌های دریافتی را می‌بینید.' : 'Showing the last successful response.'}</p>}
            <h3 className="text-sm font-bold">{fa ? 'خلاصهٔ اجراها' : 'Run summaries'} ({data.runs.length})</h3>
            {!data.runs.length ? (
              <p role="status" className="text-sm text-slate-400">{fa ? 'هنوز اجرایی در final_res ثبت نشده است.' : 'No runs recorded in final_res yet.'}</p>
            ) : (
              <div className="max-h-96 overflow-auto rounded-xl border border-slate-800" tabIndex={0} role="region" aria-label={t('nav_findings')}>
                <table className="w-full text-xs text-start whitespace-nowrap">
                  <thead className="sticky top-0 bg-slate-950 text-slate-300">
                    <tr>{[t('col_id'), fa ? 'نوع اجرا' : 'Profile', t('col_model'), t('col_task'), t('dataset_item'), 'm_eff', t('methods_count'), t('runtime')].map(label => (
                      <th scope="col" key={label} className="text-start p-3">{label}</th>
                    ))}</tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {data.runs.map(run => (
                      <tr key={run.id} className="[&>*]:p-3 hover:bg-slate-800/40">
                        <th scope="row" className="text-start"><bdi dir="ltr" title={run.id}>{run.id.slice(0, 12)}</bdi></th>
                        <td><Badge tone={/smoke|random/i.test(run.profile) ? 'amber' : 'slate'}>{run.profile || '—'}</Badge></td>
                        <td><bdi dir="ltr">{run.model}</bdi></td>
                        <td>{run.task}</td><td>{run.dataset_idx ?? '—'}</td>
                        <td>{run.m_eff}</td><td>{run.methods}</td><td>{fmtNum(run.runtime_s, 2)} {t('seconds')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <h3 className="text-sm font-bold">{fa ? 'آزمون‌های مرجع با وزن‌های تصادفی' : 'Random-weight reference tests'} ({data.references.length})</h3>
            {!data.references.length && <p role="status" className="text-sm text-slate-400">{fa ? 'آزمون مرجعی ثبت نشده است.' : 'No reference tests recorded.'}</p>}
            <ul className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {data.references.map(ref => (
                <li key={ref.name} className="rounded-xl bg-slate-950/60 p-3 text-xs">
                  <div className="flex items-center justify-between gap-2"><bdi>{ref.name}</bdi><Badge tone={ref.error ? 'red' : 'slate'}>{ref.status}</Badge></div>
                  {ref.error && <p dir="auto" className="mt-2 text-rose-200 whitespace-pre-wrap">{ref.error}</p>}
                </li>
              ))}
            </ul>
          </>
        )}
      </div>
    </Card>
  );
}