import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  BarChart3,
  Download,
  Info,
  Layers,
  Search,
  Sparkles,
  Target,
  TrendingDown,
  Trophy,
} from 'lucide-react';
import {
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ConfigPanel, buildRunRequest, configFromJob, defaultRunConfig } from '../components/ConfigPanel';
import type { RunConfigState } from '../components/ConfigPanel';
import { TokenView } from '../components/TokenView';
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
  fmtPct,
} from '../components/ui';
import { useApp } from '../context/AppContext';
import { useRunJob } from '../hooks/useRunJob';
import { api } from '../lib/api';
import { categoryLabel, downloadText, stageLabel } from '../lib/format';
import type { DatasetList, JobDetail, MethodInfo, MethodRow, TokenRow } from '../types';

type SortKey = 'name' | 'group' | 'spearman' | 'kendall' | 'recall_at_k' | 'jaccard' | 'delta_nll' | 'kl_remove' | 'kept_count';
type SortDir = 'asc' | 'desc';
type OverlayFilter = 'all' | 'method_kept' | 'method_removed' | 'mismatch';

function sortValue(m: MethodRow, key: SortKey): string | number | null {
  switch (key) {
    case 'name': return m.name;
    case 'group': return m.group_label_fa;
    case 'spearman': return m.spearman;
    case 'kendall': return m.kendall;
    case 'recall_at_k': return m.recall_at_k;
    case 'jaccard': return m.jaccard;
    case 'delta_nll': return m.delta_nll;
    case 'kl_remove': return m.kl_remove;
    case 'kept_count': return m.kept_count;
  }
}

export function BenchmarkPage({ initialRun }: { initialRun?: JobDetail | null }) {
  const { t, lang, a11y, palette, activeModelId, pushToast } = useApp();
  const isFa = lang === 'fa';
  const [datasets, setDatasets] = useState<DatasetList | null>(null);
  const [datasetsLoading, setDatasetsLoading] = useState(true);
  const [datasetsError, setDatasetsError] = useState<string | null>(null);
  const [catalog, setCatalog] = useState<MethodInfo[]>([]);
  const [config, setConfig] = useState<RunConfigState>(() =>
    initialRun ? { ...configFromJob(initialRun), task: 'methods' } : defaultRunConfig('methods'),
  );
  const [sortKey, setSortKey] = useState<SortKey>('spearman');
  const [sortDir, setSortDir] = useState<SortDir>('desc');
  const [search, setSearch] = useState('');
  const [family, setFamily] = useState('all');
  const [selectedName, setSelectedName] = useState<string | null>(null);
  const [overlayFilter, setOverlayFilter] = useState<OverlayFilter>('all');
  const { job, error, creating, start, cancel, loadExisting } = useRunJob();
  const prevStatus = useRef<string | null>(null);

  useEffect(() => {
    let live = true;
    api.datasets().then((d) => live && setDatasets(d)).catch((e) => live && setDatasetsError(e instanceof Error ? e.message : 'dataset error')).finally(() => live && setDatasetsLoading(false));
    api.methods().then((m) => live && setCatalog(m)).catch(() => undefined);
    return () => {
      live = false;
    };
  }, []);

  useEffect(() => {
    if (initialRun) {
      setConfig({ ...configFromJob(initialRun), task: 'methods' });
      loadExisting(initialRun);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialRun?.id]);

  useEffect(() => {
    if (!job) {
      prevStatus.current = null;
      return;
    }
    if (prevStatus.current !== job.status) {
      if (job.status === 'done') pushToast('success', t('toast_run_done'));
      else if (job.status === 'error') pushToast('error', `${t('toast_run_error')}: ${job.error || ''}`);
      else if (job.status === 'cancelled') pushToast('info', t('toast_cancelled'));
      prevStatus.current = job.status;
    }
  }, [job, pushToast, t]);

  const running = creating || job?.status === 'queued' || job?.status === 'running';
  const result = job?.result ?? null;
  const methods = result?.methods ?? [];

  // choose a default selectable method once results arrive
  useEffect(() => {
    if (!methods.length) return;
    if (selectedName && methods.some((m) => m.name === selectedName)) return;
    const ranked = [...methods].filter((m) => m.has_scores && m.spearman !== null).sort((a, b) => (b.spearman ?? -9) - (a.spearman ?? -9));
    setSelectedName((ranked[0] ?? methods[0]).name);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job?.id, methods.length]);

  const selectedMethod = methods.find((m) => m.name === selectedName) ?? null;
  const selectedInfo = catalog.find((m) => m.name === selectedName) ?? null;

  const families = useMemo(() => {
    const map = new Map<string, { id: string; label: string; color: string }>();
    for (const m of methods) {
      if (!map.has(m.group)) map.set(m.group, { id: m.group, label: isFa ? m.group_label_fa : m.group_label_en, color: m.group_color });
    }
    return [...map.values()];
  }, [methods, isFa]);

  const rows = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = methods.filter((m) => {
      if (family !== 'all' && m.group !== family) return false;
      if (q && !`${m.name} ${m.label_fa} ${m.group_label_en}`.toLowerCase().includes(q)) return false;
      return true;
    });
    const dir = sortDir === 'asc' ? 1 : -1;
    return [...filtered].sort((a, b) => {
      const va = sortValue(a, sortKey);
      const vb = sortValue(b, sortKey);
      if (va === null && vb === null) return 0;
      if (va === null) return 1;
      if (vb === null) return -1;
      if (typeof va === 'string' && typeof vb === 'string') return va.localeCompare(vb) * dir;
      return (Number(va) - Number(vb)) * dir;
    });
  }, [methods, search, family, sortKey, sortDir]);

  const scatterData = useMemo(
    () =>
      methods
        .filter((m) => m.spearman !== null && Number.isFinite(m.delta_nll))
        .map((m) => ({
          x: m.spearman as number,
          y: m.delta_nll,
          name: m.name,
          label: m.label_fa,
          group: isFa ? m.group_label_fa : m.group_label_en,
          color: m.group_color,
          hasScores: m.has_scores,
        })),
    [methods, isFa],
  );

  const overlayTokens: TokenRow[] = useMemo(() => {
    if (!result) return [];
    if (!selectedMethod) return result.tokens;
    switch (overlayFilter) {
      case 'method_kept':
        return result.tokens.filter((tok) => selectedMethod.keep[tok.i]);
      case 'method_removed':
        return result.tokens.filter((tok) => !selectedMethod.keep[tok.i]);
      case 'mismatch':
        return result.tokens.filter((tok) => selectedMethod.keep[tok.i] !== tok.kept_by_oracle);
      default:
        return result.tokens;
    }
  }, [result, selectedMethod, overlayFilter]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    else {
      setSortKey(key);
      setSortDir(key === 'name' || key === 'group' ? 'asc' : 'desc');
    }
  };

  const onRun = () => {
    const next = { ...config, task: 'methods' as const };
    setConfig(next);
    setSelectedName(null);
    void start(buildRunRequest(next, activeModelId));
  };

  const exportCsv = () => {
    if (!methods.length) return;
    const cols = ['name', 'group', 'spearman', 'kendall', 'recall_at_k', 'jaccard', 'delta_nll', 'kl_remove', 'kept_count', 'budget', 'has_scores'];
    const lines = [cols.join(',')];
    for (const m of rows) {
      lines.push(cols.map((c) => {
        const v = c === 'group' ? m.group : (m as unknown as Record<string, unknown>)[c];
        return typeof v === 'string' ? `"${v}"` : String(v);
      }).join(','));
    }
    downloadText(`futurekl_methods_${job?.id || 'run'}.csv`, lines.join('\n'), 'text/csv');
  };

  const bestRho = useMemo(() => {
    const candidates = methods.filter((m) => m.spearman !== null).sort((a, b) => (b.spearman ?? -9) - (a.spearman ?? -9));
    return candidates[0] ?? null;
  }, [methods]);
  const bestDamage = useMemo(() => {
    const candidates = methods.filter((m) => m.name !== 'full_kv' && m.has_scores).sort((a, b) => a.delta_nll - b.delta_nll);
    return candidates[0] ?? null;
  }, [methods]);

  const overlayFilters: { id: OverlayFilter; label: string }[] = [
    { id: 'all', label: t('filter_all') },
    { id: 'method_kept', label: isFa ? 'نگه‌داشتهٔ روش' : 'Method kept' },
    { id: 'method_removed', label: isFa ? 'حذف‌شدهٔ روش' : 'Method removed' },
    { id: 'mismatch', label: isFa ? 'اختلاف با داور' : 'Mismatch vs oracle' },
  ];

  const SortHead = ({ label, k, className }: { label: string; k: SortKey; className?: string }) => (
    <th className={cx('py-2 px-2 text-start font-semibold text-slate-400 whitespace-nowrap', className)}>
      <button type="button" onClick={() => toggleSort(k)} className="inline-flex items-center gap-1 hover:text-slate-100 cursor-pointer">
        {label}
        {sortKey === k ? (
          sortDir === 'asc' ? <ArrowUp className="w-3 h-3 text-indigo-300" /> : <ArrowDown className="w-3 h-3 text-indigo-300" />
        ) : (
          <ArrowUpDown className="w-3 h-3 opacity-40" />
        )}
      </button>
    </th>
  );

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[350px_minmax(0,1fr)] gap-5 items-start">
      <div className="xl:sticky xl:top-[132px]">
        <ConfigPanel
          config={config}
          setConfig={setConfig}
          datasets={datasets}
          datasetsLoading={datasetsLoading}
          datasetsError={datasetsError}
          running={running}
          job={job}
          error={error}
          onRun={onRun}
          onCancel={() => void cancel()}
          lockTask
          onReset={() => setConfig(defaultRunConfig('methods'))}
        />
      </div>

      <div className="space-y-5 min-w-0">
        <Card>
          <div className="flex items-start gap-3">
            <div className="w-10 h-10 rounded-xl bg-indigo-500/15 border border-indigo-500/30 flex items-center justify-center shrink-0">
              <BarChart3 className="w-5 h-5 text-indigo-300" />
            </div>
            <div className="min-w-0">
              <h1 className="text-base font-bold text-white">{t('benchmark_intro_title')}</h1>
              <p className="text-xs text-slate-400 leading-relaxed mt-1">{t('benchmark_intro_text')}</p>
            </div>
          </div>
        </Card>

        {job && (job.status === 'queued' || job.status === 'running') && (
          <Card title={t('running')} subtitle={stageLabel(t, job.stage)}>
            <Spinner label={stageLabel(t, job.stage) || t('stage_queued')} />
          </Card>
        )}
        {job?.status === 'error' && <ErrorBanner message={`${t('toast_run_error')}: ${job.error || t('unknown_error')}`} />}
        {job?.status === 'cancelled' && <InfoNote tone="warn">{t('toast_cancelled')}</InfoNote>}

        {!result && !running && job?.status !== 'error' && (
          <Card>
            <EmptyState
              icon={<BarChart3 className="w-10 h-10" />}
              title={t('no_result_yet')}
              text={isFa
                ? 'برای مقایسهٔ ۲۵ روش، یک مدل و پرسش انتخاب کنید و «اجرای داور و ۲۵ روش» را بزنید.'
                : 'Pick a model and prompt, then press “Run oracle + 25 methods”.'}
            />
          </Card>
        )}

        {result && !methods.length && (
          <InfoNote tone="warn">
            {isFa
              ? 'این اجرا فقط شامل داور است و روش‌ها را ندارد. با دکمهٔ اجرا در پنل کنار، یک اجرای کامل با ۲۵ روش بگیرید.'
              : 'This run only contains the oracle. Use the Run button in the side panel to compute all 25 methods.'}
          </InfoNote>
        )}

        {result && methods.length > 0 && (
          <>
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone="violet">{result.protocol.label}</Badge>
              <Badge tone="blue">{result.model.name} · {result.model.params}</Badge>
              {result.prompt.source.kind === 'dataset' ? (
                <Badge tone="amber">#{result.prompt.source.dataset_idx} · {categoryLabel(t, result.prompt.source.category || '')}</Badge>
              ) : (
                <Badge tone="slate">{t('source_custom')}</Badge>
              )}
              {job && <span className="text-[10px] text-slate-500 font-mono ltr-nums">{t('job_id')}: {job.id}</span>}
              <div className="ms-auto flex items-center gap-2">
                <Button size="sm" variant="outline" icon={<Download className="w-3.5 h-3.5" />} onClick={exportCsv}>
                  CSV
                </Button>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
              <StatCard label={t('methods_count')} value={methods.length} icon={<Layers className="w-3.5 h-3.5" />} accent={palette.accent} hint={`budget=${result.protocol.budget} · sink=${result.protocol.sink}`} />
              <StatCard
                label={isFa ? 'بهترین همبستگی' : 'Best agreement'}
                value={bestRho ? fmtNum(bestRho.spearman, 3) : '—'}
                hint={bestRho ? bestRho.name : undefined}
                icon={<Trophy className="w-3.5 h-3.5" />}
                accent={palette.good}
              />
              <StatCard
                label={isFa ? 'کم‌آسیب‌ترین (با نمره)' : 'Lowest damage (scored)'}
                value={bestDamage ? fmtNum(bestDamage.delta_nll, 3) : '—'}
                hint={bestDamage ? bestDamage.name : undefined}
                icon={<TrendingDown className="w-3.5 h-3.5" />}
                accent={palette.warn}
              />
              <StatCard
                label={isFa ? 'اعتبار معیار (X8)' : 'Criterion validity (X8)'}
                value={fmtNum(result.methods_meta?.criterion_rho_rho_vs_damage ?? null, 3)}
                hint={isFa ? 'ρ بین همبستگی روش و آسیب آن' : 'ρ of method agreement vs its damage'}
                icon={<Target className="w-3.5 h-3.5" />}
                accent={palette.accent2}
              />
              <StatCard label={t('runtime')} value={`${fmtNum(result.runtime_s, 1)} ${t('seconds')}`} icon={<Sparkles className="w-3.5 h-3.5" />} accent={palette.accent} hint={`m_eff=${result.protocol.m_eff}`} />
            </div>

            <InfoNote>
              <strong>{t('protocol_note_title')}: </strong>
              {t('protocol_note')} {isFa ? ' سهمیهٔ نگه‌داشت روش‌ها:' : ' Policy keep budget:'} {fmtPct(result.protocol.frac, 0)} ({result.protocol.budget}) · {isFa ? 'نگه‌داشتهٔ داور:' : 'oracle kept:'} {result.protocol.oracle_kept_count}
            </InfoNote>

            <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] gap-4">
              <Card title={t('scatter_title')} subtitle={t('scatter_note')}>
                <div className="h-[300px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart margin={{ top: 10, right: 12, bottom: 4, left: -14 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis
                        type="number"
                        dataKey="x"
                        name={t('scatter_x')}
                        domain={[-1, 1]}
                        tick={{ fill: '#64748b', fontSize: 10 }}
                        stroke="#334155"
                        label={{ value: 'ρ', position: 'insideBottomRight', fill: '#64748b', fontSize: 10 }}
                      />
                      <YAxis type="number" dataKey="y" name={t('scatter_y')} tick={{ fill: '#64748b', fontSize: 10 }} stroke="#334155" />
                      <ReferenceLine x={0} stroke="#475569" strokeDasharray="4 4" />
                      <Tooltip
                        cursor={{ strokeDasharray: '3 3', stroke: '#475569' }}
                        content={({ active, payload }) => {
                          if (!active || !payload || !payload.length) return null;
                          const p = payload[0].payload as { name: string; label: string; group: string; x: number; y: number; hasScores: boolean };
                          return (
                            <div className="rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-[11px] shadow-xl" dir={isFa ? 'rtl' : 'ltr'}>
                              <div className="font-bold text-slate-100 font-mono ltr-nums">{p.name}</div>
                              <div className="text-slate-400">{p.group}</div>
                              <div className="text-indigo-300 ltr-nums">ρ = {fmtNum(p.x, 4)}</div>
                              <div className="text-amber-300 ltr-nums">ΔNLL = {fmtNum(p.y, 4)}</div>
                              {!p.hasScores && <div className="text-slate-500">{t('no_score_badge')}</div>}
                            </div>
                          );
                        }}
                      />
                      <Scatter data={scatterData} isAnimationActive={!a11y.reducedMotion}>
                        {scatterData.map((d) => (
                          <Cell key={d.name} fill={d.color} stroke={d.name === selectedName ? '#ffffff' : d.color} strokeWidth={d.name === selectedName ? 2 : 1} className="cursor-pointer" onClick={() => setSelectedName(d.name)} />
                        ))}
                      </Scatter>
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 mt-1 text-[10px] text-slate-500">
                  {families.map((f) => (
                    <span key={f.id} className="inline-flex items-center gap-1">
                      <span className="w-2.5 h-2.5 rounded-full" style={{ background: f.color }} />
                      {f.label}
                    </span>
                  ))}
                </div>
              </Card>

              <Card
                title={t('method_detail')}
                subtitle={selectedMethod ? (isFa ? selectedMethod.label_fa : selectedMethod.name) : t('select_method_hint')}
              >
                {selectedMethod ? (
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-mono text-sm font-bold text-white ltr-nums">{selectedMethod.name}</span>
                      <Badge tone="slate" className="!text-slate-100">
                        <span className="w-2 h-2 rounded-full inline-block" style={{ background: selectedMethod.group_color }} />
                        {isFa ? selectedMethod.group_label_fa : selectedMethod.group_label_en}
                      </Badge>
                      {!selectedMethod.has_scores && <Badge tone="amber">{t('no_score_badge')}</Badge>}
                    </div>
                    <div className="grid grid-cols-3 gap-2 text-[11px]">
                      <div className="rounded-lg bg-slate-950/60 border border-slate-800 px-2.5 py-2">
                        <div className="text-slate-500 text-[10px]">ρ</div>
                        <div className="ltr-nums text-indigo-300 font-bold">{fmtNum(selectedMethod.spearman, 4)}</div>
                      </div>
                      <div className="rounded-lg bg-slate-950/60 border border-slate-800 px-2.5 py-2">
                        <div className="text-slate-500 text-[10px]">Recall@K</div>
                        <div className="ltr-nums text-emerald-300 font-bold">{fmtNum(selectedMethod.recall_at_k, 3)}</div>
                      </div>
                      <div className="rounded-lg bg-slate-950/60 border border-slate-800 px-2.5 py-2">
                        <div className="text-slate-500 text-[10px]">Jaccard</div>
                        <div className="ltr-nums text-cyan-300 font-bold">{fmtNum(selectedMethod.jaccard, 3)}</div>
                      </div>
                      <div className="rounded-lg bg-slate-950/60 border border-slate-800 px-2.5 py-2">
                        <div className="text-slate-500 text-[10px]">ΔNLL</div>
                        <div className="ltr-nums text-amber-300 font-bold">{fmtNum(selectedMethod.delta_nll, 4)}</div>
                      </div>
                      <div className="rounded-lg bg-slate-950/60 border border-slate-800 px-2.5 py-2">
                        <div className="text-slate-500 text-[10px]">KL</div>
                        <div className="ltr-nums text-amber-200 font-bold">{fmtNum(selectedMethod.kl_remove, 4)}</div>
                      </div>
                      <div className="rounded-lg bg-slate-950/60 border border-slate-800 px-2.5 py-2">
                        <div className="text-slate-500 text-[10px]">{t('col_kept')}</div>
                        <div className="ltr-nums text-slate-200 font-bold">{selectedMethod.kept_count} / {selectedMethod.budget}</div>
                      </div>
                    </div>
                    {selectedInfo && (
                      <div className="space-y-1.5 text-[11px] leading-relaxed">
                        <div>
                          <span className="text-slate-500">{t('method_description')}: </span>
                          <span className="text-slate-300">{selectedInfo.description}</span>
                        </div>
                        {selectedInfo.source && (
                          <div>
                            <span className="text-slate-500">{t('method_source')}: </span>
                            <span className="text-slate-300 font-mono text-[10px]">{selectedInfo.source}</span>
                          </div>
                        )}
                      </div>
                    )}
                    <div className="text-[10px] text-slate-500 border-t border-slate-800 pt-2">
                      {selectedMethod.note} · per-layer kept: {selectedMethod.per_layer_kept.slice(0, 8).join(', ')}{selectedMethod.per_layer_kept.length > 8 ? '…' : ''}
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-slate-500">{t('select_method_hint')}</p>
                )}
              </Card>
            </div>

            <Card
              title={t('method_table')}
              subtitle={t('sort_click')}
              actions={
                <div className="flex flex-wrap items-center gap-2">
                  <div className="relative">
                    <Search className="w-3.5 h-3.5 text-slate-500 absolute top-1/2 -translate-y-1/2 start-2" />
                    <input
                      value={search}
                      onChange={(e) => setSearch(e.target.value)}
                      placeholder={t('search_method')}
                      className="rounded-lg border border-slate-700 bg-slate-950/80 ps-8 pe-2 py-1.5 text-[11px] text-slate-200 w-40 focus:outline-none focus:border-indigo-500"
                    />
                  </div>
                  <select
                    value={family}
                    onChange={(e) => setFamily(e.target.value)}
                    aria-label={t('filter_family')}
                    className="rounded-lg border border-slate-700 bg-slate-950/80 px-2 py-1.5 text-[11px] text-slate-200"
                  >
                    <option value="all">{t('all_families')}</option>
                    {families.map((f) => (
                      <option key={f.id} value={f.id}>{f.label}</option>
                    ))}
                  </select>
                </div>
              }
            >
              <div className="overflow-x-auto rounded-xl border border-slate-800">
                <table className="w-full text-[11px]">
                  <thead className="bg-slate-950/70 border-b border-slate-800">
                    <tr>
                      <SortHead label={t('col_method')} k="name" />
                      <SortHead label={t('col_family')} k="group" />
                      <SortHead label={t('col_spearman')} k="spearman" />
                      <SortHead label={t('col_kendall')} k="kendall" />
                      <SortHead label={t('col_recall')} k="recall_at_k" />
                      <SortHead label={t('col_jaccard')} k="jaccard" />
                      <SortHead label={t('col_dnll')} k="delta_nll" />
                      <SortHead label={t('col_kl')} k="kl_remove" />
                      <SortHead label={t('col_kept')} k="kept_count" />
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((m) => {
                      const selected = m.name === selectedName;
                      return (
                        <tr
                          key={m.name}
                          onClick={() => setSelectedName(m.name)}
                          className={cx(
                            'border-b border-slate-800/60 cursor-pointer transition',
                            selected ? 'bg-indigo-950/40' : 'hover:bg-slate-800/40',
                          )}
                        >
                          <td className="py-2 px-2">
                            <div className="flex items-center gap-1.5">
                              <span className="font-mono text-slate-100 font-semibold ltr-nums">{m.name}</span>
                              {!m.has_scores && <span title={t('no_score_badge')}><Info className="w-3 h-3 text-amber-400" /></span>}
                            </div>
                            <div className="text-[10px] text-slate-500 truncate max-w-[220px]">{m.label_fa}</div>
                          </td>
                          <td className="py-2 px-2 whitespace-nowrap">
                            <span className="inline-flex items-center gap-1 text-[10px] text-slate-300">
                              <span className="w-2 h-2 rounded-full" style={{ background: m.group_color }} />
                              {isFa ? m.group_label_fa : m.group_label_en}
                            </span>
                          </td>
                          <td className="py-2 px-2 ltr-nums text-indigo-300 font-semibold">{fmtNum(m.spearman, 4)}</td>
                          <td className="py-2 px-2 ltr-nums text-slate-300">{fmtNum(m.kendall, 3)}</td>
                          <td className="py-2 px-2 ltr-nums text-emerald-300">{fmtNum(m.recall_at_k, 3)}</td>
                          <td className="py-2 px-2 ltr-nums text-cyan-300">{fmtNum(m.jaccard, 3)}</td>
                          <td className="py-2 px-2 ltr-nums text-amber-300 font-semibold">{fmtNum(m.delta_nll, 4)}</td>
                          <td className="py-2 px-2 ltr-nums text-amber-200">{fmtNum(m.kl_remove, 4)}</td>
                          <td className="py-2 px-2 ltr-nums text-slate-300">{m.kept_count}/{m.budget}</td>
                        </tr>
                      );
                    })}
                    {rows.length === 0 && (
                      <tr>
                        <td colSpan={9} className="py-8 text-center text-slate-500">
                          {isFa ? 'روشی با این فیلتر یافت نشد.' : 'No method matches this filter.'}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
              {result.methods_meta && (
                <p className="text-[10px] text-slate-500 mt-2 leading-relaxed">
                  {isFa ? 'تجمع نمرات:' : 'Aggregation:'} {result.methods_meta.aggregation} · {isFa ? 'آسیب:' : 'Damage:'} {result.methods_meta.damage_protocol}
                </p>
              )}
            </Card>

            <Card
              title={isFa ? 'نمرهٔ روش انتخاب‌شده روی توکن‌ها' : 'Selected method scores on tokens'}
              subtitle={t('method_overlay_note')}
              actions={
                <div className="flex flex-wrap items-center gap-1.5">
                  {overlayFilters.map((f) => (
                    <button
                      key={f.id}
                      onClick={() => setOverlayFilter(f.id)}
                      className={cx(
                        'px-2 py-1 rounded-lg text-[10px] font-semibold border transition cursor-pointer',
                        overlayFilter === f.id
                          ? 'bg-indigo-600/20 border-indigo-500/50 text-indigo-200'
                          : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:text-slate-200',
                      )}
                    >
                      {f.label}
                    </button>
                  ))}
                </div>
              }
            >
              {selectedMethod ? (
                <TokenView
                  tokens={overlayTokens}
                  lang={lang}
                  a11y={a11y}
                  palette={palette}
                  mode="method"
                  method={selectedMethod}
                  selectedIndex={null}
                />
              ) : (
                <p className="text-xs text-slate-500">{t('select_method_hint')}</p>
              )}
              {selectedMethod && overlayTokens.length === 0 && (
                <p className="text-xs text-slate-500 mt-2">{isFa ? 'این فیلتر توکنی ندارد.' : 'This filter is empty.'}</p>
              )}
            </Card>
          </>
        )}
      </div>
    </div>
  );
}
