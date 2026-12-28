import { useEffect, useMemo, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Activity,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Download,
  FileText,
  RefreshCw,
  Search,
  ShieldCheck,
} from 'lucide-react';
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  InfoNote,
  Spinner,
  StatCard,
  cx,
  fmtNum,
} from '../components/ui';
import { useApp } from '../context/AppContext';
import { api } from '../lib/api';
import { downloadText } from '../lib/format';
import type { Findings, Lang } from '../types';

const OVERVIEW_LABELS: Record<string, { fa: string; en: string }> = {
  model: { fa: 'مدل', en: 'Model' },
  dir: { fa: 'پوشه', en: 'Folder' },
  valid_items: { fa: 'پرسش‌های معتبر', en: 'Valid items' },
  N_mean: { fa: 'میانگین N', en: 'Mean N' },
  f3_top: { fa: 'F3: آسیب حذف مهم‌ترین‌ها', en: 'F3: top removal damage' },
  f3_random: { fa: 'F3: آسیب تصادفی', en: 'F3: random damage' },
  f3_bottom: { fa: 'F3: آسیب کم‌اهمیت‌ها', en: 'F3: bottom damage' },
  f3_verdict: { fa: 'نتیجهٔ F3', en: 'F3 verdict' },
  x1_rho: { fa: 'X1: ρ نویز دسته', en: 'X1: batch noise ρ' },
  x1_jacc: { fa: 'X1: جاکارد', en: 'X1: Jaccard' },
  x2_rho: { fa: 'X2: ρ پرش/پیوسته', en: 'X2: gap vs compact ρ' },
  x2_jacc: { fa: 'X2: جاکارد', en: 'X2: Jaccard' },
  x9_greedy_sampled_rho: { fa: 'X9: حریصانه/نمونه‌گیری', en: 'X9: greedy/sampled ρ' },
  x9_greedy_gold_rho: { fa: 'X9: حریصانه/طلا', en: 'X9: greedy/gold ρ' },
  x8_rho_damage: { fa: 'X8: ρ همبستگی/آسیب', en: 'X8: ρ agreement/damage' },
  x8_frac_neg: { fa: 'X8: سهم منفی', en: 'X8: negative fraction' },
  oracle_keep_dNLL: { fa: 'ΔNLL مجموعهٔ داور', en: 'Oracle keep ΔNLL' },
};

const MATRIX_LABELS: Record<string, { fa: string; en: string }> = {
  model: { fa: 'مدل', en: 'Model' },
  method: { fa: 'روش', en: 'Method' },
  spearman: { fa: 'اسپیرمن ρ', en: 'Spearman ρ' },
  kendall: { fa: 'کندال τ', en: 'Kendall τ' },
  recall_at_k: { fa: 'Recall@K', en: 'Recall@K' },
  jaccard: { fa: 'جاکارد', en: 'Jaccard' },
  delta_nll: { fa: 'ΔNLL', en: 'ΔNLL' },
  kl_remove: { fa: 'KL حذف', en: 'KL remove' },
  kept: { fa: 'نگه‌داشته', en: 'Kept' },
  budget: { fa: 'سهمیه', en: 'Budget' },
  has_scores: { fa: 'دارای نمره', en: 'Has scores' },
  delta_nll_remove: { fa: 'ΔNLL حذف', en: 'ΔNLL remove' },
  kl_remove_mean: { fa: 'KL حذف', en: 'KL remove mean' },
};

function labelOf(key: string, lang: Lang): string {
  const entry = OVERVIEW_LABELS[key] ?? MATRIX_LABELS[key];
  if (entry) return lang === 'fa' ? entry.fa : entry.en;
  return key.replace(/_/g, ' ');
}

function isNumericColumn(key: string): boolean {
  return !['model', 'dir', 'hidden', 'model_id', 'method', 'category', 'note'].includes(key);
}

function fmtCell(key: string, value: string, lang: Lang): string {
  if (value === '' || value === 'undefined') return '—';
  if (key === 'model' || key === 'method' || key === 'dir' || key === 'f3_verdict') return value;
  const n = Number(value);
  if (!Number.isFinite(n)) return value;
  if (key === 'valid_items' || key === 'budget' || key === 'kept') return String(Math.round(n));
  if (key === 'N_mean') return n.toFixed(1).replace(/^-/, '−');
  if (key === 'oracle_keep_dNLL' && lang === 'fa') return fmtNum(n, 3);
  if (Math.abs(n) >= 100) return n.toFixed(1);
  return n.toFixed(4).replace(/^-/, '−');
}

export function FindingsPage() {
  const { t, lang, palette } = useApp();
  const isFa = lang === 'fa';
  const [data, setData] = useState<Findings | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [modelFilter, setModelFilter] = useState('all');
  const [methodSearch, setMethodSearch] = useState('');
  const [sortKey, setSortKey] = useState<string>('spearman');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');

  const load = (force = false) => {
    setLoading(true);
    setError(null);
    api
      .findings(force)
      .then((d) => setData(d))
      .catch((e) => setError(e instanceof Error ? e.message : 'failed to load findings'))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const overview = data?.overview ?? [];
  const matrix = data?.method_matrix ?? [];
  const matrixModels = useMemo(() => [...new Set(matrix.map((r) => r.model).filter(Boolean))], [matrix]);
  const matrixMethods = useMemo(() => [...new Set(matrix.map((r) => r.method).filter(Boolean))], [matrix]);

  const matrixRows = useMemo(() => {
    const q = methodSearch.trim().toLowerCase();
    const filtered = matrix.filter((r) => {
      if (modelFilter !== 'all' && r.model !== modelFilter) return false;
      if (q && !r.method.toLowerCase().includes(q)) return false;
      return true;
    });
    const dir = sortDir === 'asc' ? 1 : -1;
    return [...filtered].sort((a, b) => {
      const va = a[sortKey] ?? '';
      const vb = b[sortKey] ?? '';
      const na = Number(va);
      const nb = Number(vb);
      if (Number.isFinite(na) && Number.isFinite(nb)) return (na - nb) * dir;
      return String(va).localeCompare(String(vb)) * dir;
    });
  }, [matrix, modelFilter, methodSearch, sortKey, sortDir]);

  const kpis = useMemo(() => {
    const f3Strong = overview.filter((r) => r.f3_verdict === 'strong').length;
    const mean = (key: string) => {
      const vals = overview.map((r) => Number(r[key])).filter((v) => Number.isFinite(v));
      return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
    };
    return {
      models: overview.length,
      f3Strong,
      x1: mean('x1_rho'),
      x2: mean('x2_rho'),
      x9: mean('x9_greedy_sampled_rho'),
      oracleDnll: mean('oracle_keep_dNLL'),
    };
  }, [overview]);

  const toggleSort = (key: string) => {
    if (sortKey === key) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    else {
      setSortKey(key);
      setSortDir(key === 'model' || key === 'method' ? 'asc' : 'desc');
    }
  };

  const matrixCols = data?.method_matrix_columns?.length
    ? data.method_matrix_columns
    : ['model', 'method', 'spearman', 'kendall', 'recall_at_k', 'jaccard', 'delta_nll'];
  const visibleMatrixCols = matrixCols.filter((c) => ['model', 'method', 'spearman', 'kendall', 'recall_at_k', 'jaccard', 'delta_nll', 'kl_remove', 'delta_nll_remove'].includes(c));
  const colsToUse = visibleMatrixCols.length >= 4 ? visibleMatrixCols : matrixCols;

  return (
    <div className="space-y-5">
      <Card>
        <div className="flex items-start justify-between gap-4 flex-wrap">
          <div className="flex items-start gap-3 min-w-0">
            <div className="w-10 h-10 rounded-xl bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center shrink-0">
              <Activity className="w-5 h-5 text-emerald-300" />
            </div>
            <div>
              <h1 className="text-base font-bold text-white">{t('findings_title')}</h1>
              <p className="text-xs text-slate-400 leading-relaxed mt-1 max-w-3xl">{t('findings_intro')}</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Button size="sm" variant="outline" icon={<RefreshCw className="w-3.5 h-3.5" />} loading={loading} onClick={() => load(true)}>
              {t('refresh_findings')}
            </Button>
            {data?.report_markdown && (
              <Button
                size="sm"
                variant="secondary"
                icon={<Download className="w-3.5 h-3.5" />}
                onClick={() => downloadText('futurekl_cleanroom_report_fa.md', data.report_markdown, 'text/markdown')}
              >
                {t('export_report')}
              </Button>
            )}
          </div>
        </div>
      </Card>

      {error && <ErrorBanner message={error} onRetry={() => load(true)} retryLabel={t('retry')} />}
      {loading && !data && (
        <Card><Spinner label={t('loading')} /></Card>
      )}

      {data && !loading && !data.available && (
        <Card>
          <EmptyState icon={<FileText className="w-10 h-10" />} title={t('findings_unavailable')} text={data.source_dir} />
        </Card>
      )}

      {data?.available && (
        <>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
            <StatCard label={t('models')} value={kpis.models} icon={<ShieldCheck className="w-3.5 h-3.5" />} accent={palette.accent} hint={isFa ? 'مدل‌های از-صفر آزمایش‌شده' : 'scratch models evaluated'} />
            <StatCard label={isFa ? 'F3 قوی' : 'Strong F3'} value={`${kpis.f3Strong} / ${kpis.models}`} icon={<ShieldCheck className="w-3.5 h-3.5" />} accent={palette.good} hint={isFa ? 'آسیب مهم‌ها > تصادفی > کم‌اهمیت‌ها' : 'top > random > bottom damage'} />
            <StatCard label={isFa ? 'X1 میانگین ρ' : 'X1 mean ρ'} value={fmtNum(kpis.x1, 3)} icon={<Activity className="w-3.5 h-3.5" />} accent={palette.warn} hint={isFa ? 'نویز دستهٔ bf16' : 'bf16 batch noise'} />
            <StatCard label={isFa ? 'X2 میانگین ρ' : 'X2 mean ρ'} value={fmtNum(kpis.x2, 3)} icon={<Activity className="w-3.5 h-3.5" />} accent={palette.accent2} hint={isFa ? 'حساسیت سیاست جایگاه' : 'position policy sensitivity'} />
            <StatCard label={isFa ? 'X9 میانگین ρ' : 'X9 mean ρ'} value={fmtNum(kpis.x9, 3)} icon={<Activity className="w-3.5 h-3.5" />} accent={palette.accent} hint={isFa ? 'پایداری ادامهٔ مرجع' : 'continuation stability'} />
            <StatCard label={isFa ? 'ΔNLL داور' : 'Oracle ΔNLL'} value={fmtNum(kpis.oracleDnll, 3)} icon={<Activity className="w-3.5 h-3.5" />} accent={palette.warn} hint={isFa ? 'حذف ۸۰٪ با نگه‌داشتهٔ داور' : '80% removal keeping oracle set'} />
          </div>

          <InfoNote tone="success">
            {isFa
              ? 'صحت پیاده‌سازی: برابری لاجیت و کش مدل‌های از-صفر با HuggingFace در حد ۰٫۰، برابری داور حذف با حلقهٔ کند مستقل در حد 1e-5، و برابری با run_remove قدیم در حد 6e-8. تنها مداخلهٔ آزمایش‌ها remove_gap است.'
              : 'Implementation correctness: scratch models match HuggingFace logits/cache at 0.0, the removal oracle matches an independent slow loop to 1e-5 and the old run_remove to 6e-8. All experiments use remove_gap only.'}
          </InfoNote>

          <Card title={t('overview_title')} subtitle={`${isFa ? 'منبع' : 'source'}: ${data.source_dir}`}>
            <div className="overflow-x-auto rounded-xl border border-slate-800">
              <table className="w-full text-[11px]">
                <thead className="bg-slate-950/70 border-b border-slate-800">
                  <tr>
                    {Object.keys(overview[0] ?? {}).map((col) => (
                      <th key={col} className="py-2 px-2 text-start font-semibold text-slate-400 whitespace-nowrap">
                        {labelOf(col, lang)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {overview.map((row, ri) => (
                    <tr key={ri} className="border-b border-slate-800/60 hover:bg-slate-800/30">
                      {Object.keys(row).map((col) => (
                        <td key={col} className={cx('py-2 px-2 whitespace-nowrap', isNumericColumn(col) ? 'ltr-nums text-slate-200' : 'text-slate-300')} dir={col === 'model' || col === 'dir' ? 'ltr' : undefined}>
                          {col === 'f3_verdict' ? (
                            <Badge tone={row[col] === 'strong' ? 'green' : 'amber'}>{row[col]}</Badge>
                          ) : (
                            fmtCell(col, row[col], lang)
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card
            title={t('matrix_title')}
            subtitle={`${matrix.length} ${isFa ? 'ردیف' : 'rows'} · ${matrixModels.length} ${t('models')} · ${matrixMethods.length} ${isFa ? 'روش' : 'methods'}`}
            actions={
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-slate-500 absolute top-1/2 -translate-y-1/2 start-2" />
                  <input
                    value={methodSearch}
                    onChange={(e) => setMethodSearch(e.target.value)}
                    placeholder={t('search_method')}
                    className="rounded-lg border border-slate-700 bg-slate-950/80 ps-8 pe-2 py-1.5 text-[11px] text-slate-200 w-36 focus:outline-none focus:border-indigo-500"
                  />
                </div>
                <select
                  value={modelFilter}
                  onChange={(e) => setModelFilter(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950/80 px-2 py-1.5 text-[11px] text-slate-200"
                >
                  <option value="all">{t('all_models')}</option>
                  {matrixModels.map((m) => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
              </div>
            }
          >
            <div className="overflow-auto max-h-[460px] rounded-xl border border-slate-800">
              <table className="w-full text-[11px]">
                <thead className="bg-slate-950/90 sticky top-0 z-10 border-b border-slate-800">
                  <tr>
                    {colsToUse.map((col) => (
                      <th key={col} className="py-2 px-2 text-start font-semibold text-slate-400 whitespace-nowrap">
                        <button type="button" onClick={() => toggleSort(col)} className="inline-flex items-center gap-1 hover:text-slate-100 cursor-pointer">
                          {labelOf(col, lang)}
                          {sortKey === col ? (
                            sortDir === 'asc' ? <ArrowUp className="w-3 h-3 text-indigo-300" /> : <ArrowDown className="w-3 h-3 text-indigo-300" />
                          ) : (
                            <ArrowUpDown className="w-3 h-3 opacity-40" />
                          )}
                        </button>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {matrixRows.map((row, ri) => (
                    <tr key={ri} className="border-b border-slate-800/50 hover:bg-slate-800/30">
                      {colsToUse.map((col) => (
                        <td key={col} className={cx('py-1.5 px-2 whitespace-nowrap', isNumericColumn(col) ? 'ltr-nums text-slate-200' : 'text-slate-300')} dir={col === 'model' || col === 'method' ? 'ltr' : undefined}>
                          {fmtCell(col, row[col] ?? '', lang)}
                        </td>
                      ))}
                    </tr>
                  ))}
                  {matrixRows.length === 0 && (
                    <tr><td colSpan={colsToUse.length} className="py-8 text-center text-slate-500">{isFa ? 'ردیفی یافت نشد.' : 'No rows.'}</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </Card>

          <Card
            title={t('report_title')}
            subtitle={isFa ? 'متن کامل گزارش محلی (اسکرول‌شدنی) — همهٔ بخش‌ها از فایل گزارش خوانده می‌شوند.' : 'Full local report (scrollable).'}
            actions={
              <Button
                size="sm"
                variant="outline"
                icon={<Download className="w-3.5 h-3.5" />}
                onClick={() => downloadText('futurekl_cleanroom_report_fa.md', data.report_markdown, 'text/markdown')}
              >
                Markdown
              </Button>
            }
          >
            <div className="max-h-[620px] overflow-y-auto rounded-xl border border-slate-800 bg-slate-950/40 p-4 markdown">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{data.report_markdown}</ReactMarkdown>
            </div>
          </Card>
        </>
      )}
    </div>
  );
}
