import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Clock3,
  Eye,
  RefreshCw,
  Square,
  Trash2,
} from 'lucide-react';
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  Spinner,
  cx,
  fmtNum,
  fmtTime,
} from '../components/ui';
import { useApp } from '../context/AppContext';
import { api } from '../lib/api';
import { configSummary, statusLabel } from '../lib/format';
import { statusTone } from '../lib/a11y';
import type { JobDetail, JobSummary } from '../types';

export function HistoryPage({ onOpenRun }: { onOpenRun: (job: JobDetail) => void }) {
  const { t, lang, pushToast } = useApp();
  const isFa = lang === 'fa';
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const pollRef = useRef<number | null>(null);

  const load = useCallback(async (silent = false) => {
    if (!silent) setLoading(true);
    try {
      const list = await api.listRuns(150);
      setJobs(list);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'failed to load runs');
    } finally {
      if (!silent) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
    pollRef.current = window.setInterval(() => {
      void load(true);
    }, 3500);
    return () => {
      if (pollRef.current !== null) window.clearInterval(pollRef.current);
    };
  }, [load]);

  const view = async (id: string) => {
    setBusyId(id);
    try {
      const detail = await api.getRun(id);
      onOpenRun(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'load failed');
    } finally {
      setBusyId(null);
    }
  };

  const cancel = async (id: string) => {
    setBusyId(id);
    try {
      await api.cancelRun(id);
      pushToast('info', t('toast_cancelled'));
      void load(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'cancel failed');
    } finally {
      setBusyId(null);
    }
  };

  const remove = async (id: string) => {
    if (!window.confirm(t('confirm_delete'))) return;
    setBusyId(id);
    try {
      const res = await api.deleteRun(id);
      if (res.action === 'cancel_requested') pushToast('info', t('toast_cancelled'));
      else pushToast('success', t('toast_deleted'));
      void load(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'delete failed');
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="space-y-5">
      <Card
        title={
          <span className="flex items-center gap-2">
            <Clock3 className="w-4 h-4 text-indigo-400" />
            {t('history_title')}
          </span>
        }
        subtitle={t('history_intro')}
        actions={
          <Button size="sm" variant="outline" icon={<RefreshCw className="w-3.5 h-3.5" />} loading={loading} onClick={() => void load()}>
            {t('refresh')}
          </Button>
        }
      >
        {error && <div className="mb-3"><ErrorBanner message={error} onRetry={() => void load()} retryLabel={t('retry')} /></div>}
        {loading && jobs.length === 0 && <Spinner label={t('loading')} />}
        {!loading && jobs.length === 0 && !error && (
          <EmptyState icon={<Clock3 className="w-10 h-10" />} title={t('empty_history')} />
        )}
        {jobs.length > 0 && (
          <div className="overflow-x-auto rounded-xl border border-slate-800">
            <table className="w-full text-[11px]">
              <thead className="bg-slate-950/70 border-b border-slate-800">
                <tr className="text-slate-400">
                  <th className="py-2 px-2 text-start font-semibold">{t('col_id')}</th>
                  <th className="py-2 px-2 text-start font-semibold">{t('col_status')}</th>
                  <th className="py-2 px-2 text-start font-semibold">{t('col_task')}</th>
                  <th className="py-2 px-2 text-start font-semibold">{t('col_model')}</th>
                  <th className="py-2 px-2 text-start font-semibold">{t('col_prompt')}</th>
                  <th className="py-2 px-2 text-start font-semibold">{t('col_config')}</th>
                  <th className="py-2 px-2 text-start font-semibold">{t('col_created')}</th>
                  <th className="py-2 px-2 text-start font-semibold">{t('col_runtime')}</th>
                  <th className="py-2 px-2 text-start font-semibold">{t('col_actions')}</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((job) => {
                  const active = job.status === 'queued' || job.status === 'running';
                  const busy = busyId === job.id;
                  return (
                    <tr key={job.id} className="border-b border-slate-800/50 hover:bg-slate-800/30 align-top">
                      <td className="py-2 px-2 font-mono text-slate-300 ltr-nums whitespace-nowrap">{job.id}</td>
                      <td className="py-2 px-2">
                        <div className="flex flex-col gap-1">
                          <Badge tone={statusTone(job.status)}>{statusLabel(t, job.status)}</Badge>
                          {active && (
                            <div className="w-24 h-1.5 rounded-full bg-slate-800 overflow-hidden">
                              <div className="h-full bg-indigo-500" style={{ width: `${Math.round(job.progress * 100)}%` }} />
                            </div>
                          )}
                          {job.error && !active && (
                            <span className="text-[10px] text-rose-300 max-w-[180px] truncate" title={job.error}>{job.error}</span>
                          )}
                        </div>
                      </td>
                      <td className="py-2 px-2">
                        <Badge tone={job.task === 'methods' ? 'violet' : 'blue'}>{job.task}</Badge>
                      </td>
                      <td className="py-2 px-2 text-slate-300 ltr-nums whitespace-nowrap" dir="ltr">{job.model_id || '—'}</td>
                      <td className="py-2 px-2 text-slate-400 max-w-[220px]">
                        <div className="truncate" title={job.prompt_preview || ''}>{job.prompt_preview || '—'}</div>
                        <div className="text-[10px] text-slate-600">{job.prompt_kind || ''}</div>
                      </td>
                      <td className="py-2 px-2 text-slate-400 whitespace-nowrap ltr-nums" dir="ltr">{configSummary(job) || '—'}</td>
                      <td className="py-2 px-2 text-slate-400 whitespace-nowrap">{fmtTime(job.created_at, lang)}</td>
                      <td className="py-2 px-2 text-slate-400 ltr-nums whitespace-nowrap">
                        {job.runtime_s !== null ? `${fmtNum(job.runtime_s, 1)} ${t('seconds')}` : '—'}
                      </td>
                      <td className="py-2 px-2">
                        <div className="flex items-center gap-1">
                          <Button
                            size="sm"
                            variant="ghost"
                            disabled={!job.result_available || busy}
                            loading={busy}
                            icon={<Eye className="w-3.5 h-3.5" />}
                            onClick={() => void view(job.id)}
                            title={t('view')}
                          >
                            {t('view')}
                          </Button>
                          {active ? (
                            <Button size="sm" variant="danger" icon={<Square className="w-3 h-3" />} onClick={() => void cancel(job.id)}>
                              {t('cancel')}
                            </Button>
                          ) : (
                            <Button size="sm" variant="ghost" disabled={busy} icon={<Trash2 className="w-3.5 h-3.5" />} onClick={() => void remove(job.id)} title={t('delete')}>
                              {t('delete')}
                            </Button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        {jobs.length > 0 && (
          <p className={cx('text-[10px] text-slate-500 mt-2', isFa ? 'text-start' : 'text-end')}>
            {isFa ? 'فهرست هر ۳٫۵ ثانیه به‌روزرسانی می‌شود؛ اجراهای در حال انجام را می‌توانید لغو کنید.' : 'List refreshes every 3.5 s; running jobs can be cancelled.'}
          </p>
        )}
      </Card>
    </div>
  );
}
