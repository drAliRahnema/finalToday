import { useEffect, useMemo, useState } from 'react';
import { useVisibleData } from '../hooks/useVisibleData';
import {
  ChevronDown,
  Database,
  FileText,
  Play,
  RotateCcw,
  Settings2,
  Square,
  SlidersHorizontal,
  Zap,
} from 'lucide-react';
import { useApp } from '../context/AppContext';
import { api } from '../lib/api';
import { categoryLabel, stageLabel } from '../lib/format';
import type { ConfigInfo, DatasetItem, JobDetail, RunRequest } from '../types';
import {
  Badge,
  Button,
  Card,
  ErrorBanner,
  InfoNote,
  ProgressBar,
  RangeField,
  SelectField,
  Spinner,
  TextInput,
  Toggle,
  cx,
  fmtInt,
} from './ui';

export interface RunConfigState {
  task: 'oracle' | 'methods';
  datasetMode: boolean;
  datasetIdx: number | null;
  text: string;
  applyChatTemplate: boolean;
  m: number;
  fracPct: number;
  sink: number;
  maxTokens: number;
  batchUnits: number;
  obsWindow: number;
}

export function defaultRunConfig(task: 'oracle' | 'methods'): RunConfigState {
  return {
    task,
    datasetMode: true,
    datasetIdx: null,
    text: '',
    applyChatTemplate: true,
    m: 100,
    fracPct: 20,
    sink: 4,
    maxTokens: 384,
    batchUnits: 16,
    obsWindow: 32,
  };
}

export function configFromJob(job: JobDetail): RunConfigState {
  const c = job.config || {};
  const num = (key: string, fallback: number) => (typeof c[key] === 'number' ? (c[key] as number) : fallback);
  return {
    task: job.task === 'methods' ? 'methods' : 'oracle',
    datasetMode: !(job.result?.prompt.source.kind || job.prompt_kind || '').startsWith('custom'),
    datasetIdx: typeof c.dataset_idx === 'number' ? c.dataset_idx : null,
    text: job.result?.prompt.source.kind === 'custom' && !job.result.prompt.source.chat_template ? job.result.prompt.text : '',
    applyChatTemplate: c.apply_chat_template !== false,
    m: num('m', 100),
    fracPct: Math.round(num('frac', 0.2) * 100),
    sink: num('sink', 4),
    maxTokens: num('max_tokens', 384),
    batchUnits: num('batch_units', 16),
    obsWindow: num('observation_window', 32),
  };
}

export function buildRunRequest(state: RunConfigState, modelId: string): RunRequest {
  const req: RunRequest = {
    task: state.task,
    model_id: modelId,
    m: state.m,
    frac: state.fracPct / 100,
    sink: state.sink,
    max_tokens: state.maxTokens,
    batch_units: state.batchUnits,
    observation_window: state.obsWindow,
    apply_chat_template: state.applyChatTemplate,
  };
  if (state.datasetMode && state.datasetIdx !== null) {
    req.dataset_idx = state.datasetIdx;
  } else {
    req.text = state.text;
  }
  return req;
}

export function ConfigPanel({
  config,
  setConfig,
  running,
  job,
  error,
  onRun,
  onCancel,
  lockTask,
  onReset,
}: {
  config: RunConfigState;
  setConfig: (next: RunConfigState) => void;
  running: boolean;
  job: JobDetail | null;
  error: string | null;
  onRun: () => void;
  onCancel: () => void;
  lockTask?: boolean;
  onReset?: () => void;
}) {
  const { t, lang, activeModelId, models, modelsLoading, modelsError, refreshModels } = useApp();
  const isFa = lang === 'fa';
  const { data: datasets, loading: datasetsLoading, error: datasetsError, refresh } = useVisibleData(api.datasets);
  const [limits, setLimits] = useState<ConfigInfo['limits'] | null>(null);
  const [search, setSearch] = useState('');
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [itemDetail, setItemDetail] = useState<DatasetItem | null>(null);
  const [previewError, setPreviewError] = useState(false);
  const update = (patch: Partial<RunConfigState>) => setConfig({ ...config, ...patch });

  useEffect(() => {
    let live = true;
    api
      .config()
      .then((cfg) => {
        if (live) setLimits(cfg.limits);
      })
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, []);

  // pick a readable default dataset item once the list is available
  useEffect(() => {
    if (!datasets || config.datasetIdx !== null || !config.datasetMode) return;
    const items = datasets.items;
    const preferred =
      items.find((it) => it.prompt_chars >= 260 && it.prompt_chars <= 900) ||
      items.find((it) => it.prompt_chars >= 120) ||
      items[0];
    if (preferred) update({ datasetIdx: preferred.id });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasets, config.datasetIdx, config.datasetMode]);

  useEffect(() => {
    let live = true;
    setItemDetail(null);
    setPreviewError(false);
    if (config.datasetMode && config.datasetIdx !== null) {
      api
        .datasetItem(config.datasetIdx)
        .then((d) => {
          if (live) setItemDetail(d);
        })
        .catch(() => {
          if (live) setPreviewError(true);
        });
    } else {
      setItemDetail(null);
    }
    return () => {
      live = false;
    };
  }, [config.datasetMode, config.datasetIdx]);

  const filteredItems = useMemo(() => {
    if (!datasets) return [];
    const q = search.trim().toLowerCase();
    const list = q
      ? datasets.items.filter(
          (it) =>
            it.preview.toLowerCase().includes(q) ||
            it.category.toLowerCase().includes(q) ||
            String(it.id) === q,
        )
      : datasets.items;
    return list;
  }, [datasets, search]);

  const selectedModel = models.find((m) => m.id === activeModelId);
  const mMax = limits?.m?.[1] ?? 100;
  const fracMin = Math.round((limits?.frac?.[0] ?? 0.05) * 100);
  const fracMax = Math.round((limits?.frac?.[1] ?? 0.8) * 100);
  const tokenMin = limits?.max_tokens?.[0] ?? 32;
  const tokenMax = limits?.max_tokens?.[1] ?? 512;
  const sinkMax = limits?.sink?.[1] ?? 8;
  const matches = filteredItems.some(it => it.id === config.datasetIdx);
  const canRun = !running && !modelsLoading && !!selectedModel?.cached && (config.datasetMode ? matches && !datasetsError : !!config.text.trim());
  const jobRunning = job?.status === 'queued' || job?.status === 'running';

  return (
    <div className="space-y-4">
      <Card
        title={
          <span className="flex items-center gap-2">
            <SlidersHorizontal className="w-4 h-4 text-indigo-400" />
            {t('run_config')}
          </span>
        }
        actions={
          onReset ? (
            <Button size="sm" variant="ghost" icon={<RotateCcw className="w-3.5 h-3.5" />} onClick={onReset}>
              {t('reset')}
            </Button>
          ) : undefined
        }
      >
        <div className="space-y-4">
          {/* model */}
          {modelsLoading ? <Spinner label={t('loading')} /> : modelsError ? (
            <ErrorBanner message={`${t('api_error')}: ${modelsError}`} onRetry={refreshModels} retryLabel={t('retry')} />
          ) : !selectedModel ? (
            <ErrorBanner message={`${t('no_cached')}. ${t('local_hint')}`} onRetry={refreshModels} retryLabel={t('refresh')} />
          ) : (
            <div className="flex items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/50 px-3 py-2">
              <div className="min-w-0">
                <div className="text-[10px] text-slate-500">{t('model')}</div>
                <div className="text-xs font-bold text-amber-200 truncate" dir="ltr">
                  {selectedModel?.name ?? activeModelId}
                </div>
              </div>
              <Badge tone="green">{selectedModel.params} · {isFa ? 'محلی' : 'local'}</Badge>
            </div>
          )}
          {selectedModel && models.some(m => !m.cached) && <p className="text-xs text-slate-400">{t('local_hint')}</p>}
          {job?.result && job.result.model.id !== activeModelId && selectedModel && (
            <InfoNote tone="warn">{isFa ? 'مدل اجرای بعدی با مدل نتیجهٔ نمایش‌داده‌شده فرق دارد.' : 'The next run will use a different model than the displayed result.'}</InfoNote>
          )}

          {/* task */}
          {!lockTask && (
            <div>
              <div className="text-xs font-semibold text-slate-200 mb-1.5">{t('task')}</div>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  aria-pressed={config.task === 'oracle'}
                  onClick={() => update({ task: 'oracle' })}
                  className={cx(
                    'flex flex-col items-start gap-0.5 rounded-xl border px-2.5 py-2 text-start transition cursor-pointer',
                    config.task === 'oracle'
                      ? 'border-indigo-500 bg-indigo-950/50 text-white'
                      : 'border-slate-800 bg-slate-950/50 text-slate-400 hover:text-slate-200',
                  )}
                >
                  <span className="text-[11px] font-bold">{t('task_oracle')}</span>
                  <span className="text-[10px] opacity-70">{isFa ? 'سریع‌تر، فقط اهمیت' : 'Faster, importance only'}</span>
                </button>
                <button
                  type="button"
                  aria-pressed={config.task === 'methods'}
                  onClick={() => update({ task: 'methods' })}
                  className={cx(
                    'flex flex-col items-start gap-0.5 rounded-xl border px-2.5 py-2 text-start transition cursor-pointer',
                    config.task === 'methods'
                      ? 'border-indigo-500 bg-indigo-950/50 text-white'
                      : 'border-slate-800 bg-slate-950/50 text-slate-400 hover:text-slate-200',
                  )}
                >
                  <span className="text-[11px] font-bold">{t('task_methods')}</span>
                  <span className="text-[10px] opacity-70">{isFa ? '۲۵ سیاست + آسیب حذف' : '25 policies + damage'}</span>
                </button>
              </div>
            </div>
          )}

          {/* input */}
          <div>
            <div className="text-xs font-semibold text-slate-200 mb-1.5">{t('input_source')}</div>
            <div className="flex rounded-xl border border-slate-800 bg-slate-950/60 p-1 gap-1">
              <button
                type="button"
                aria-pressed={config.datasetMode}
                onClick={() => update({ datasetMode: true })}
                className={cx(
                  'flex-1 flex items-center justify-center gap-1.5 rounded-lg px-2 py-1.5 text-[11px] font-semibold transition cursor-pointer',
                  config.datasetMode ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200',
                )}
              >
                <Database className="w-3.5 h-3.5" />
                {t('source_dataset')}
              </button>
              <button
                type="button"
                aria-pressed={!config.datasetMode}
                onClick={() => update({ datasetMode: false })}
                className={cx(
                  'flex-1 flex items-center justify-center gap-1.5 rounded-lg px-2 py-1.5 text-[11px] font-semibold transition cursor-pointer',
                  !config.datasetMode ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200',
                )}
              >
                <FileText className="w-3.5 h-3.5" />
                {t('source_custom')}
              </button>
            </div>
          </div>

          {config.datasetMode ? (
            <div className="space-y-2">
              {datasetsLoading && <Spinner label={t('loading')} />}
              {datasetsError && <ErrorBanner message={`${t('api_error')}: ${datasetsError}`} onRetry={refresh} retryLabel={t('retry')} />}
              {datasets && (
                <>
                  <input
                    aria-label={t('search_dataset')}
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder={t('search_dataset')}
                    className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-2 text-xs text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-indigo-500"
                  />
                  <SelectField
                    label={t('dataset_item')}
                    value={matches ? config.datasetIdx ?? '' : ''}
                    onChange={(e) => update({ datasetIdx: Number(e.target.value) })}
                  >
                    {!matches && <option disabled value="">{filteredItems.length ? t('dataset_item') : isFa ? 'موردی یافت نشد' : 'No item found'}</option>}
                    {filteredItems.map((it) => (
                      <option key={it.id} value={it.id} className="bg-slate-900">
                        #{it.id} · {categoryLabel(t, it.category)} · {it.prompt_chars} {isFa ? 'کاراکتر' : 'chars'} · {it.preview.slice(0, 48)}
                      </option>
                    ))}
                  </SelectField>
                  {matches && previewError && <ErrorBanner message={isFa ? 'پیش‌نمایش پرسش در دسترس نیست.' : 'Prompt preview unavailable.'} />}
                  {matches && itemDetail && (
                    <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-2.5 space-y-1.5">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <Badge tone="blue">#{itemDetail.id}</Badge>
                        <Badge tone="violet">{categoryLabel(t, itemDetail.category)}</Badge>
                        <Badge tone={itemDetail.language === 'fa' ? 'amber' : 'slate'}>{itemDetail.language.toUpperCase()}</Badge>
                        <span className="text-[10px] text-slate-500">
                          {fmtInt(itemDetail.prompt_chars)} {isFa ? 'کاراکتر' : 'chars'}
                        </span>
                      </div>
                      <p className="text-[11px] text-slate-300 leading-relaxed max-h-24 overflow-y-auto whitespace-pre-wrap" dir="auto">
                        {itemDetail.prompt}
                      </p>
                      {itemDetail.gold && (
                        <p className="text-[10px] text-emerald-300/80 border-t border-slate-800 pt-1.5" dir="auto">
                          <span className="text-slate-500">{t('gold_preview')}: </span>
                          {itemDetail.gold.slice(0, 160)}
                        </p>
                      )}
                    </div>
                  )}
                </>
              )}
            </div>
          ) : (
            <div className="space-y-2">
              <textarea
                aria-label={t('source_custom')}
                maxLength={24000}
                value={config.text}
                onChange={(e) => update({ text: e.target.value })}
                rows={6}
                dir="auto"
                placeholder={t('custom_placeholder')}
                className="w-full rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-2 text-xs text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-indigo-500 leading-relaxed resize-y"
              />
              <div className="flex items-center justify-between text-[10px] text-slate-500">
                <span>{fmtInt(config.text.length)} {isFa ? 'کاراکتر' : 'chars'}</span>
                <span>{isFa ? `حداقل ${limits?.min_prompt_tokens ?? 8} توکن پس از توکن‌سازی` : `Min ${limits?.min_prompt_tokens ?? 8} tokens after tokenization`}</span>
              </div>
            </div>
          )}

          <Toggle
            checked={config.applyChatTemplate}
            onChange={(v) => update({ applyChatTemplate: v })}
            label={t('chat_template')}
            hint={isFa ? 'اگر توکنایزر قالب گفت‌وگو داشته باشد، پرسش در نقش user قرار می‌گیرد.' : 'Wraps the prompt as a user message when the tokenizer has a chat template.'}
          />

          <div className="border-t border-slate-800 pt-3 space-y-3.5">
            <RangeField
              label={t('horizon_m')}
              hint={t('horizon_hint')}
              value={config.m}
              min={1}
              max={Math.min(100, mMax)}
              onChange={(v) => update({ m: v })}
            />
            <RangeField
              label={t('budget_frac')}
              hint={t('budget_hint')}
              value={config.fracPct}
              min={fracMin}
              max={fracMax}
              step={1}
              onChange={(v) => update({ fracPct: v })}
              display={`${config.fracPct}%`}
            />
            <RangeField
              label={t('sink_tokens')}
              hint={t('sink_hint')}
              value={config.sink}
              min={0}
              max={sinkMax}
              onChange={(v) => update({ sink: v })}
            />
            <RangeField
              label={t('max_tokens')}
              hint={t('max_tokens_hint')}
              value={config.maxTokens}
              min={tokenMin}
              max={tokenMax}
              step={32}
              onChange={(v) => update({ maxTokens: v })}
            />
          </div>

          <div>
            <button
              type="button"
              aria-expanded={showAdvanced}
              onClick={() => setShowAdvanced((v) => !v)}
              className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-400 hover:text-slate-200 cursor-pointer"
            >
              <Settings2 className="w-3.5 h-3.5" />
              {t('advanced')}
              <ChevronDown className={cx('w-3.5 h-3.5 transition', showAdvanced && 'rotate-180')} />
            </button>
            {showAdvanced && (
              <div className="grid grid-cols-2 gap-2 mt-2.5">
                <TextInput
                  type="number"
                  min={1}
                  max={limits?.batch_units?.[1] ?? 32}
                  label={t('batch_units')}
                  value={config.batchUnits}
                  onChange={(e) => update({ batchUnits: Math.max(1, Math.min(32, Number(e.target.value) || 1)) })}
                />
                <TextInput
                  type="number"
                  min={4}
                  max={128}
                  label={t('observation_window')}
                  value={config.obsWindow}
                  onChange={(e) => update({ obsWindow: Math.max(4, Math.min(128, Number(e.target.value) || 32)) })}
                />
              </div>
            )}
          </div>

          {error && <ErrorBanner message={error} />}

          <div className="space-y-2">
            {jobRunning ? (
              <div className="space-y-2">
                <ProgressBar
                  value={job?.progress ?? 0}
                  label={stageLabel(t, job?.stage) || t('running')}
                  indeterminate={job?.status === 'queued' || job?.stage === 'queued'}
                />
                <Button variant="danger" size="md" className="w-full" icon={<Square className="w-3.5 h-3.5" />} onClick={onCancel}>
                  {t('cancel_run')}
                </Button>
              </div>
            ) : (
              <Button
                variant="primary"
                size="lg"
                className="w-full"
                disabled={!canRun}
                loading={running}
                icon={<Play className="w-4 h-4" />}
                onClick={onRun}
              >
                {config.task === 'methods' ? t('run_button_methods') : t('run_button')}
              </Button>
            )}
            {limits && (
              <p className="text-[10px] text-slate-500 text-center">
                {isFa
                  ? `محدوده‌ها: m تا ${mMax} · سهمیه ${fracMin}–${fracMax}% · سقف ${tokenMax} توکن`
                  : `Limits: m ≤ ${mMax} · frac ${fracMin}–${fracMax}% · cap ${tokenMax} tokens`}
              </p>
            )}
          </div>

          <InfoNote>
            <span className="flex items-start gap-1.5">
              <Zap className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-300" />
              {t('protocol_note')}
            </span>
          </InfoNote>
        </div>
      </Card>
    </div>
  );
}
