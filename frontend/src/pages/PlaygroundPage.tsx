import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  ArrowLeft,
  BarChart3,
  Clock3,
  Download,
  Feather,
  FlaskConical,
  Hash,
  Layers,
  ListOrdered,
  Play,
  Sparkles,
  Target,
  Thermometer,
  X,
} from 'lucide-react';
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
  fmtInt,
  fmtNum,
  fmtPct,
} from '../components/ui';
import { useApp } from '../context/AppContext';
import { useRunJob } from '../hooks/useRunJob';
import { heatColor } from '../lib/a11y';
import { api } from '../lib/api';
import { categoryLabel, downloadText, stageLabel } from '../lib/format';
import type { DatasetList, JobDetail, MethodRow, TokenRow } from '../types';

type TokenFilter = 'all' | 'kept' | 'removed' | 'sink' | 'top';

export function PlaygroundPage({
  initialRun,
  onSendToBenchmark,
}: {
  initialRun?: JobDetail | null;
  onSendToBenchmark?: (job: JobDetail) => void;
}) {
  const { t, lang, a11y, palette, activeModelId, pushToast } = useApp();
  const isFa = lang === 'fa';
  const [datasets, setDatasets] = useState<DatasetList | null>(null);
  const [datasetsLoading, setDatasetsLoading] = useState(true);
  const [datasetsError, setDatasetsError] = useState<string | null>(null);
  const [config, setConfig] = useState<RunConfigState>(() =>
    initialRun ? configFromJob(initialRun) : defaultRunConfig('oracle'),
  );
  const [tokenFilter, setTokenFilter] = useState<TokenFilter>('all');
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [showAllHeatRows, setShowAllHeatRows] = useState(false);
  const { job, error, creating, start, cancel, loadExisting } = useRunJob();
  const prevStatus = useRef<string | null>(null);

  // load dataset catalog once
  useEffect(() => {
    let live = true;
    api
      .datasets()
      .then((d) => {
        if (live) setDatasets(d);
      })
      .catch((err) => {
        if (live) setDatasetsError(err instanceof Error ? err.message : 'failed to load datasets');
      })
      .finally(() => {
        if (live) setDatasetsLoading(false);
      });
    return () => {
      live = false;
    };
  }, []);

  // load a run passed from the history tab
  useEffect(() => {
    if (initialRun) {
      setConfig(configFromJob(initialRun));
      setSelectedIndex(null);
      loadExisting(initialRun);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialRun?.id]);

  // toast on job completion transitions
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

  const onRun = () => {
    setSelectedIndex(null);
    setTokenFilter('all');
    const req = buildRunRequest({ ...config, task: config.task }, activeModelId);
    void start(req);
  };

  const filteredTokens: TokenRow[] = useMemo(() => {
    if (!result) return [];
    switch (tokenFilter) {
      case 'kept':
        return result.tokens.filter((tok) => tok.kept_by_oracle);
      case 'removed':
        return result.tokens.filter((tok) => !tok.kept_by_oracle);
      case 'sink':
        return result.tokens.filter((tok) => tok.is_sink);
      case 'top':
        return result.tokens.filter((tok) => tok.rank <= 40 || tok.is_sink);
      default:
        return result.tokens;
    }
  }, [result, tokenFilter]);

  const chartData = useMemo(() => {
    if (!result) return [];
    return result.tokens.map((tok) => ({
      pos: tok.i,
      importance: tok.importance,
      normalized: tok.normalized,
      sink: tok.is_sink,
      kept: tok.kept_by_oracle,
      label: tok.text,
    }));
  }, [result]);

  const heatRows = useMemo<{ tokens: TokenRow[]; maxVal: number; mEff: number }>(() => {
    if (!result) return { tokens: [], maxVal: 1, mEff: 1 };
    const limit = showAllHeatRows ? result.tokens.length : 32;
    const sorted = [...result.tokens].sort((a, b) => b.importance - a.importance).slice(0, limit);
    const mEff = Math.max(1, result.protocol.m_eff);
    let maxVal = 0;
    for (const tok of sorted) {
      const row = result.oracle.diffs[tok.i] || [];
      for (let k = 0; k < mEff; k++) maxVal = Math.max(maxVal, row[k] ?? 0);
    }
    return { tokens: sorted, maxVal: maxVal || 1, mEff };
  }, [result, showAllHeatRows]);

  const selectedToken = result && selectedIndex !== null ? result.tokens[selectedIndex] : null;

  const topTokens = useMemo(() => {
    if (!result) return [];
    return [...result.tokens].sort((a, b) => a.rank - b.rank).slice(0, 10);
  }, [result]);

  const methodsPreview: MethodRow[] = result?.methods ? [...result.methods].sort((a, b) => (b.spearman ?? -9) - (a.spearman ?? -9)).slice(0, 6) : [];

  const exportJson = () => {
    if (!result || !job) return;
    downloadText(
      `futurekl_${job.id}_${result.model.name.replace(/[^a-zA-Z0-9_-]/g, '_')}.json`,
      JSON.stringify(result, null, 2),
    );
  };

  const tokenFilters: { id: TokenFilter; label: string }[] = [
    { id: 'all', label: t('filter_all') },
    { id: 'kept', label: t('filter_kept') },
    { id: 'removed', label: t('filter_removed') },
    { id: 'sink', label: t('filter_sink') },
    { id: 'top', label: isFa ? '۴۰ توکن مهم' : 'Top 40' },
  ];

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
          onReset={() => setConfig(defaultRunConfig('oracle'))}
        />
      </div>

      <div className="space-y-5 min-w-0">
        {/* queued / running (or result while refreshing) */}
        {job && (job.status === 'queued' || job.status === 'running') && (
          <Card
            title={
              <span className="flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-indigo-400 animate-pulse" />
                {t('running')}
              </span>
            }
            subtitle={stageLabel(t, job.stage)}
          >
            <div className="flex items-center gap-3 py-2">
              <Spinner label={stageLabel(t, job.stage) || t('stage_queued')} />
            </div>
          </Card>
        )}

        {job?.status === 'error' && (
          <ErrorBanner message={`${t('toast_run_error')}: ${job.error || t('unknown_error')}`} />
        )}
        {job?.status === 'cancelled' && <InfoNote tone="warn">{t('toast_cancelled')}</InfoNote>}
        {job?.result && job.reused === true && <InfoNote>{t('reused_notice')}</InfoNote>}

        {!result && !running && job?.status !== 'error' && (
          <Card>
            <EmptyState
              icon={<FlaskConical className="w-10 h-10" />}
              title={t('no_result_yet')}
              text={t('no_result_hint')}
            />
            <div className="grid sm:grid-cols-3 gap-3 mt-2">
              {[
                { icon: <Feather className="w-4 h-4" />, title: isFa ? '۱. ادامهٔ مرجع' : '1. Reference continuation', text: isFa ? 'مدل روی کل پرسش، ادامهٔ حریصانه Y را تولید می‌کند.' : 'The model greedily generates Y from the full prompt.' },
                { icon: <Layers className="w-4 h-4" />, title: isFa ? '۲. حذف تک‌توکن' : '2. Single-token removal', text: isFa ? 'هر توکن به‌طور فیزیکی حذف می‌شود و جایگاه‌های RoPE اصلی می‌مانند.' : 'Each token is physically deleted while original RoPE positions remain.' },
                { icon: <BarChart3 className="w-4 h-4" />, title: isFa ? '۳. KL کامل واژگان' : '3. Full-vocab KL', text: isFa ? 'در هر گام افق، KL میان توزیع مرجع و توزیع حذف‌شده جمع می‌شود.' : 'At each horizon step, KL(reference || removed) is summed.' },
              ].map((s) => (
                <div key={s.title} className="rounded-xl border border-slate-800 bg-slate-950/50 p-3">
                  <div className="flex items-center gap-2 text-indigo-300 text-xs font-bold mb-1">
                    {s.icon}
                    {s.title}
                  </div>
                  <p className="text-[11px] text-slate-400 leading-relaxed">{s.text}</p>
                </div>
              ))}
            </div>
          </Card>
        )}

        {result && (
          <>
            {/* header badges */}
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone="violet">{result.protocol.label}</Badge>
              <Badge tone="blue">{result.model.name} · {result.model.params}</Badge>
              <Badge tone="green">{result.model.dtype} on {result.model.device}</Badge>
              {result.prompt.source.kind === 'dataset' ? (
                <Badge tone="amber">
                  #{result.prompt.source.dataset_idx} · {categoryLabel(t, result.prompt.source.category || '')}
                </Badge>
              ) : (
                <Badge tone="slate">{t('source_custom')}</Badge>
              )}
              {result.prompt.truncated && <Badge tone="red">{t('max_tokens')} = {result.protocol.max_tokens}</Badge>}
              {job && (
                <span className="text-[10px] text-slate-500 font-mono ltr-nums">
                  {t('job_id')}: {job.id}
                </span>
              )}
              <div className="ms-auto flex items-center gap-2">
                {result.methods && job && onSendToBenchmark && (
                  <Button size="sm" variant="secondary" icon={<ArrowLeft className="w-3.5 h-3.5" />} onClick={() => onSendToBenchmark(job)}>
                    {isFa ? 'جدول کامل ۲۵ روش' : 'Full 25-method table'}
                  </Button>
                )}
                <Button size="sm" variant="outline" icon={<Download className="w-3.5 h-3.5" />} onClick={exportJson}>
                  {t('export_json')}
                </Button>
              </div>
            </div>

            {/* stats */}
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
              <StatCard label={t('tokens_count')} value={fmtInt(result.protocol.horizon_used ? result.tokens.length : result.tokens.length)} icon={<Hash className="w-3.5 h-3.5" />} accent={palette.accent} hint={result.prompt.truncated ? t('max_tokens') : undefined} />
              <StatCard label={t('m_eff')} value={`${result.protocol.m_eff} / ${result.protocol.horizon_used}`} icon={<Layers className="w-3.5 h-3.5" />} accent={palette.accent2} hint={`m = ${result.protocol.horizon_requested}`} />
              <StatCard label={t('kept_count')} value={`${result.protocol.oracle_kept_count} / ${result.protocol.budget}`} icon={<Target className="w-3.5 h-3.5" />} accent={palette.good} hint={`${t('budget_frac')}: ${fmtPct(result.protocol.frac, 0)} · sink=${result.protocol.sink}`} />
              <StatCard label={t('total_imp')} value={fmtNum(result.oracle.total, 3)} icon={<Thermometer className="w-3.5 h-3.5" />} accent={palette.warn} hint={`mean = ${fmtNum(result.oracle.mean, 4)}`} />
              <StatCard label={t('max_imp')} value={fmtNum(result.oracle.max, 3)} icon={<Sparkles className="w-3.5 h-3.5" />} accent={palette.warn} />
              <StatCard label={t('runtime')} value={`${fmtNum(result.runtime_s, 1)} ${t('seconds')}`} icon={<Clock3 className="w-3.5 h-3.5" />} accent={palette.accent} />
            </div>

            {/* reference continuation */}
            <Card
              title={t('reference_continuation')}
              subtitle={t('reference_note')}
              actions={<Badge tone="cyan">m_eff = {result.protocol.m_eff}</Badge>}
            >
              <div className="flex flex-wrap gap-1.5 mb-3" dir="auto">
                {result.continuation.tokens.map((ct) => (
                  <span
                    key={`${ct.step}-${ct.id}`}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950/70 px-2 py-1 text-xs text-slate-200"
                    title={`step ${ct.step} · id=${ct.id} · p_ref(${ct.step})=${ct.prob_ref}`}
                  >
                    <span className="ltr-nums text-[9px] text-slate-500">k={ct.step}</span>
                    <span className="truncate max-w-[220px]">{ct.text === '\n' ? '⏎' : ct.text}</span>
                    <span className="ltr-nums text-[9px] text-cyan-300/80">p={fmtNum(ct.prob_ref, 3)}</span>
                  </span>
                ))}
                {result.continuation.tokens.length === 0 && (
                  <span className="text-xs text-slate-500">{isFa ? 'ادامه‌ای تولید نشد.' : 'No continuation generated.'}</span>
                )}
              </div>
              <pre className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-[11px] text-slate-300 whitespace-pre-wrap break-words max-h-32 overflow-y-auto">
                {result.continuation.text || '—'}
              </pre>
            </Card>

            {/* tokens */}
            <Card
              title={
                <span className="flex items-center gap-2">
                  <ListOrdered className="w-4 h-4 text-indigo-400" />
                  {t('prompt_tokens')}
                </span>
              }
              subtitle={t('tokens_help')}
              actions={
                <div className="flex flex-wrap items-center gap-1.5">
                  {tokenFilters.map((f) => (
                    <button
                      key={f.id}
                      onClick={() => setTokenFilter(f.id)}
                      className={cx(
                        'px-2 py-1 rounded-lg text-[10px] font-semibold border transition cursor-pointer',
                        tokenFilter === f.id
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
              <TokenView
                tokens={filteredTokens}
                lang={lang}
                a11y={a11y}
                palette={palette}
                mode="oracle"
                selectedIndex={selectedIndex}
                onSelect={(i) => setSelectedIndex((prev) => (prev === i ? null : i))}
              />
              {filteredTokens.length === 0 && (
                <p className="text-xs text-slate-500 mt-2">{isFa ? 'فیلتر فعلی توکنی ندارد.' : 'This filter is empty.'}</p>
              )}

              {/* selected token detail */}
              <div className="mt-4 rounded-xl border border-slate-800 bg-slate-950/50 p-3">
                {selectedToken ? (
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-bold text-white">{t('selected_token')}</span>
                      <Badge tone="blue">#{selectedToken.i + 1}</Badge>
                      {selectedToken.is_sink && <Badge tone="cyan">★ {t('is_sink')}</Badge>}
                      <Badge tone={selectedToken.kept_by_oracle ? 'green' : 'slate'}>
                        {selectedToken.kept_by_oracle ? `✓ ${t('kept_by_oracle')}` : `✗ ${t('removed_by_oracle')}`}
                      </Badge>
                      <button onClick={() => setSelectedIndex(null)} className="ms-auto text-slate-500 hover:text-white cursor-pointer" aria-label={t('close')}>
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>
                    <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-[11px]">
                      <div className="rounded-lg bg-slate-900/70 px-2.5 py-2">
                        <div className="text-slate-500 text-[10px]">token</div>
                        <div className="text-slate-100 font-bold break-words" dir="auto">{selectedToken.text === '\n' ? '⏎' : selectedToken.text}</div>
                      </div>
                      <div className="rounded-lg bg-slate-900/70 px-2.5 py-2">
                        <div className="text-slate-500 text-[10px]">{t('token_id')}</div>
                        <div className="ltr-nums text-slate-100 font-bold">{selectedToken.id}</div>
                      </div>
                      <div className="rounded-lg bg-slate-900/70 px-2.5 py-2">
                        <div className="text-slate-500 text-[10px]">{t('token_importance')}</div>
                        <div className="ltr-nums text-amber-300 font-bold">{fmtNum(selectedToken.importance, 4)}</div>
                      </div>
                      <div className="rounded-lg bg-slate-900/70 px-2.5 py-2">
                        <div className="text-slate-500 text-[10px]">{t('token_norm')}</div>
                        <div className="ltr-nums text-indigo-300 font-bold">{fmtNum(selectedToken.normalized, 3)}</div>
                      </div>
                      <div className="rounded-lg bg-slate-900/70 px-2.5 py-2">
                        <div className="text-slate-500 text-[10px]">{t('token_rank')}</div>
                        <div className="ltr-nums text-emerald-300 font-bold">#{selectedToken.rank}</div>
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-slate-500 mb-1">{t('divergence_heatmap')} — KL[{selectedToken.i + 1}, k]</div>
                      <div className="flex items-end gap-1 h-16">
                        {(result.oracle.diffs[selectedToken.i] || []).slice(0, Math.max(1, result.protocol.m_eff)).map((v, k) => {
                          const rowMax = Math.max(1e-9, ...(result.oracle.diffs[selectedToken.i] || []).slice(0, result.protocol.m_eff));
                          return (
                            <div key={k} className="flex flex-col items-center gap-0.5" title={`k=${k}: ${v}`}>
                              <div
                                className="w-3 rounded-t"
                                style={{ height: `${Math.max(2, (v / rowMax) * 46)}px`, background: palette.accent }}
                              />
                              <span className="ltr-nums text-[8px] text-slate-500">{k}</span>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                ) : (
                  <p className="text-[11px] text-slate-500">{t('no_token_selected')}</p>
                )}
              </div>
            </Card>

            {/* charts */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <Card title={t('importance_curve')} subtitle={isFa ? 'ارتفاع میله = جمع KL؛ رنگ = توکن sink / نگه‌داشته / حذف‌شده' : 'Bar height = summed KL; colour = sink / kept / removed'}>
                <div className="h-[230px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="pos" tick={{ fill: '#64748b', fontSize: 10 }} stroke="#334155" />
                      <YAxis tick={{ fill: '#64748b', fontSize: 10 }} stroke="#334155" />
                      <Tooltip
                        contentStyle={{ background: '#0f172a', border: '1px solid #334155', borderRadius: 12, fontSize: 11 }}
                        labelStyle={{ color: '#cbd5e1' }}
                        formatter={(value) => [fmtNum(Number(value ?? 0), 4), t('chart_importance')]}
                        labelFormatter={(label) => `${t('chart_position')} ${Number(label) + 1}`}
                      />
                      <Bar dataKey="importance" isAnimationActive={!a11y.reducedMotion}>
                        {chartData.map((d) => (
                          <Cell key={d.pos} fill={d.sink ? palette.sink : d.kept ? palette.accent : palette.removed} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="flex items-center gap-4 text-[10px] text-slate-500 mt-1 flex-wrap">
                  <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: palette.sink }} /> sink</span>
                  <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: palette.accent }} /> {t('legend_kept')}</span>
                  <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: palette.removed }} /> {t('legend_removed')}</span>
                </div>
              </Card>

              <Card
                title={t('divergence_heatmap')}
                subtitle={t('heatmap_note')}
                actions={
                  <Button size="sm" variant="ghost" onClick={() => setShowAllHeatRows((v) => !v)}>
                    {showAllHeatRows ? (isFa ? 'فقط ۳۲ توکن مهم' : 'Top 32 only') : (isFa ? 'همهٔ توکن‌ها' : 'All tokens')}
                  </Button>
                }
              >
                <div className="overflow-auto max-h-[260px] rounded-xl border border-slate-800 bg-slate-950/60 p-2">
                  <div className="text-[10px] text-slate-500 mb-1.5 flex items-center gap-2">
                    <span>{t('chart_km')} →</span>
                    <span className="flex-1" />
                    <span>KL max = {fmtNum(heatRows.maxVal, 3)}</span>
                  </div>
                  <div className="space-y-1">
                    {heatRows.tokens.map((tok) => (
                      <div key={tok.i} className="flex items-center gap-1.5">
                        <span
                          className="w-28 shrink-0 truncate text-[10px] text-slate-400 text-end cursor-pointer hover:text-white"
                          title={`#${tok.i + 1} ${tok.text}`}
                          onClick={() => setSelectedIndex(tok.i)}
                          dir="auto"
                        >
                          {tok.text === '\n' ? '⏎' : tok.text}
                        </span>
                        <div className="flex gap-0.5">
                          {Array.from({ length: heatRows.mEff }).map((_, k) => {
                            const v = result.oracle.diffs[tok.i]?.[k] ?? 0;
                            return (
                              <span
                                key={k}
                                title={`#${tok.i + 1} · k=${k} · KL=${fmtNum(v, 4)}`}
                                className="w-3 h-3.5 rounded-[2px]"
                                style={{ background: heatColor(palette, v / heatRows.maxVal) }}
                              />
                            );
                          })}
                        </div>
                        <span className="ltr-nums text-[9px] text-slate-500">{fmtNum(tok.importance, 2)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </Card>
            </div>

            {/* top tokens + methods preview */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <Card title={t('top_tokens')}>
                <div className="overflow-x-auto">
                  <table className="w-full text-[11px]">
                    <thead>
                      <tr className="text-slate-500 text-start border-b border-slate-800">
                        <th className="py-1.5 pe-2 text-start">#</th>
                        <th className="py-1.5 pe-2 text-start">{isFa ? 'توکن' : 'Token'}</th>
                        <th className="py-1.5 pe-2 text-start">{t('chart_importance')}</th>
                        <th className="py-1.5 text-start">{t('token_status')}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {topTokens.map((tok) => (
                        <tr
                          key={tok.i}
                          onClick={() => setSelectedIndex(tok.i)}
                          className="border-b border-slate-800/50 hover:bg-slate-800/40 cursor-pointer"
                        >
                          <td className="py-1.5 pe-2 ltr-nums text-slate-500">{tok.rank}</td>
                          <td className="py-1.5 pe-2 max-w-[180px] truncate" dir="auto">{tok.text === '\n' ? '⏎' : tok.text}</td>
                          <td className="py-1.5 pe-2 ltr-nums text-amber-300 font-semibold">{fmtNum(tok.importance, 4)}</td>
                          <td className="py-1.5">
                            <Badge tone={tok.kept_by_oracle ? 'green' : 'slate'}>
                              {tok.kept_by_oracle ? '✓ ' + t('filter_kept') : '✗ ' + t('filter_removed')}
                            </Badge>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>

              <Card title={isFa ? 'پیش‌نمایش روش‌های KV' : 'KV methods preview'}>
                {result.methods ? (
                  <>
                    <div className="overflow-x-auto">
                      <table className="w-full text-[11px]">
                        <thead>
                          <tr className="text-slate-500 border-b border-slate-800">
                            <th className="py-1.5 pe-2 text-start">{t('col_method')}</th>
                            <th className="py-1.5 pe-2 text-start">{t('col_spearman')}</th>
                            <th className="py-1.5 text-start">{t('col_dnll')}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {methodsPreview.map((mth) => (
                            <tr key={mth.name} className="border-b border-slate-800/50">
                              <td className="py-1.5 pe-2">
                                <span className="font-mono text-slate-200">{mth.name}</span>
                              </td>
                              <td className="py-1.5 pe-2 ltr-nums text-indigo-300">{fmtNum(mth.spearman, 3)}</td>
                              <td className="py-1.5 ltr-nums text-amber-300">{fmtNum(mth.delta_nll, 3)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    <p className="text-[10px] text-slate-500 mt-2">{t('select_method_hint')}</p>
                  </>
                ) : (
                  <div className="flex flex-col items-start gap-2">
                    <p className="text-xs text-slate-400 leading-relaxed">
                      {isFa
                        ? 'برای مقایسهٔ این پرسش با ۲۵ سیاست حذف KV، نوع محاسبه را روی «داور + ۲۵ روش KV» بگذارید یا به تب مقایسه بروید.'
                        : 'To compare this prompt against all 25 KV eviction policies, choose “Oracle + 25 KV methods” or open the comparison tab.'}
                    </p>
                    <Button size="sm" variant="secondary" icon={<Play className="w-3.5 h-3.5" />} onClick={() => setConfig({ ...config, task: 'methods' })}>
                      {isFa ? 'فعال‌سازی حالت ۲۵ روش' : 'Enable 25-method mode'}
                    </Button>
                  </div>
                )}
              </Card>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
