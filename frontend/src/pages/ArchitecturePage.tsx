import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Cpu,
  Database,
  HardDrive,
  Layers,
  MemoryStick,
  PowerOff,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import {
  Badge,
  Button,
  Card,
  ErrorBanner,
  RangeField,
  SelectField,
  StatCard,
  Toggle,
  cx,
  fmtInt,
  fmtNum,
} from '../components/ui';
import { useApp } from '../context/AppContext';
import { api } from '../lib/api';
import type { ModelInfo } from '../types';

const PRECISIONS: { id: string; label: string; bytes: number }[] = [
  { id: 'bf16', label: 'BF16 / FP16 (2 bytes)', bytes: 2 },
  { id: 'fp32', label: 'FP32 (4 bytes)', bytes: 4 },
  { id: 'fp8', label: 'FP8 / INT8 (1 byte)', bytes: 1 },
  { id: 'int4', label: 'INT4 (0.5 byte)', bytes: 0.5 },
];

function layerCap(layerType: string, seqLen: number, model: ModelInfo, considerSliding: boolean): number {
  if (layerType === 'linear_attention') return 0;
  if (considerSliding && layerType === 'sliding_attention' && model.sliding_window) {
    return Math.min(seqLen, model.sliding_window);
  }
  return seqLen;
}

function kvBytes(model: ModelInfo, seqLen: number, batch: number, bytesPerVal: number, considerSliding: boolean, keepFrac = 1): number {
  const producers = model.num_layers - (model.num_kv_shared_layers ?? 0);
  const values = model.layer_types.slice(0, producers).reduce((sum, lt) => {
    const dim = lt === 'full_attention' ? model.global_head_dim ?? model.head_dim : model.head_dim;
    return sum + layerCap(lt, seqLen, model, considerSliding) * dim;
  }, 0);
  return 2 * values * model.num_kv_heads * batch * bytesPerVal * keepFrac;
}

function fmtBytes(n: number): string {
  if (!Number.isFinite(n)) return '—';
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(2)} GiB`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(2)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${Math.round(n)} B`;
}

function fmtParams(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)}M`;
  return fmtInt(n);
}

function fmtRope(v: number | null): string {
  if (v === null) return '—';
  return v >= 1e6 ? `1e${Math.round(Math.log10(v))}` : `${v}`;
}

export function ArchitecturePage({ active }: { active: boolean }) {
  const { t, lang, palette, models, modelsLoading, modelsError, activeModelId, setActiveModelId, refreshModels, pushToast } = useApp();
  const isFa = lang === 'fa';
  const [seqLen, setSeqLen] = useState(1024);
  const [batch, setBatch] = useState(1);
  const [precision, setPrecision] = useState('bf16');
  const [keptPct, setKeptPct] = useState(20);
  const [considerSliding, setConsiderSliding] = useState(true);
  const [layer, setLayer] = useState(0);
  const [query, setQuery] = useState(0);
  const [unloading, setUnloading] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const model = models.find(m => m.id === activeModelId && m.cached);
  const bytesPerVal = PRECISIONS.find((p) => p.id === precision)?.bytes ?? 2;

  const fullBytes = model ? kvBytes(model, seqLen, batch, bytesPerVal, considerSliding, 1) : 0;
  const keptBytes = fullBytes * (keptPct / 100);

  const compareData = useMemo(() => {
    if (!model) return [];
    return models.map((m) => {
      const full = kvBytes(m, seqLen, batch, bytesPerVal, considerSliding, 1);
      return {
        name: m.name,
        full: Number((full / 1024 ** 2).toFixed(2)),
        kept: Number(((full * keptPct) / 100 / 1024 ** 2).toFixed(2)),
        active: m.id === activeModelId,
      };
    });
  }, [models, model, seqLen, batch, bytesPerVal, considerSliding, keptPct, activeModelId]);

  const unload = async () => {
    if (!model) return;
    setUnloading(true);
    setActionError(null);
    try {
      const res = await api.unloadModels(model.id);
      await refreshModels();
      pushToast('info', isFa ? `حافظهٔ مدل خالی شد (${res.unloaded.join(', ') || 'هیچ مدلی بارگذاری نبود'}).` : `Unloaded (${res.unloaded.join(', ') || 'nothing loaded'}).`);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'unload failed');
    } finally {
      setUnloading(false);
    }
  };

  if (modelsLoading && models.length === 0) {
    return <Card title={t('loading')}><div className="text-xs text-slate-500">{t('loading')}</div></Card>;
  }
  if (modelsError) {
    return <ErrorBanner message={modelsError} onRetry={() => void refreshModels()} retryLabel={t('retry')} />;
  }
  if (!model) {
    return <Card title={t('architecture_title')}>
      <ErrorBanner message={`${t('no_cached')}. ${t('local_hint')}`} onRetry={refreshModels} retryLabel={t('refresh')} />
      <ul className="flex flex-wrap gap-2 mt-4">{models.map(m => <li key={m.id}><Badge tone="amber">{m.name} · {t('not_cached')}</Badge></li>)}</ul>
    </Card>;
  }

  const fullLayers = model.layer_types.filter((x) => x === 'full_attention').length;
  const slidingLayers = model.layer_types.filter((x) => x === 'sliding_attention').length;
  const layerIndex = Math.min(layer, model.layer_types.length - 1);
  const queryIndex = Math.min(query, model.num_heads - 1);
  const shared = layerIndex >= model.num_layers - (model.num_kv_shared_layers ?? 0);
  const linear = model.layer_types[layerIndex] === 'linear_attention';
  const effectiveTokens = shared ? 0 : layerCap(model.layer_types[layerIndex], seqLen, model, considerSliding);
  const spec: { label: string; value: string; ltr?: boolean }[] = [
    { label: t('field_family'), value: isFa ? model.family_label_fa : model.family_label_en },
    { label: t('field_params'), value: `${model.params} · ${fmtParams(model.params_num)}` },
    { label: t('field_layers'), value: String(model.num_layers) },
    { label: t('field_hidden'), value: fmtInt(model.hidden_size) },
    { label: t('field_intermediate'), value: fmtInt(model.intermediate_size) },
    { label: t('field_heads'), value: String(model.num_heads) },
    { label: t('field_kv_heads'), value: String(model.num_kv_heads) },
    { label: t('field_group'), value: `${model.group_size}× (KV ratio ${fmtNum(model.kv_ratio, 3)})` },
    { label: t('field_head_dim'), value: String(model.head_dim) },
    { label: t('field_vocab'), value: fmtInt(model.vocab_size) },
    { label: t('field_context'), value: fmtInt(model.context_length) },
    { label: t('field_rope'), value: fmtRope(model.rope_base), ltr: true },
    { label: t('field_rope_local'), value: fmtRope(model.rope_local_base), ltr: true },
    { label: t('field_sliding'), value: model.sliding_window ? fmtInt(model.sliding_window) : '—' },
    { label: t('field_tie'), value: model.tie_embeddings ? t('yes') : t('no') },
    { label: t('field_norm'), value: model.norm },
    { label: t('field_activation'), value: model.activation },
  ];

  return (
    <div className="space-y-5">
      <Card
        title={
          <span className="flex items-center gap-2">
            <Cpu className="w-4 h-4 text-indigo-400" />
            {t('architecture_title')}
          </span>
        }
        subtitle={t('local_hint')}
        actions={
          <>
          <Button size="sm" loading={modelsLoading} onClick={refreshModels} icon={<RefreshCw size={14} />}>{t('refresh')}</Button>
          <Button
            size="sm"
            variant="outline"
            icon={<PowerOff className="w-3.5 h-3.5" />}
            loading={unloading}
            disabled={!model.loaded}
            onClick={() => void unload()}
          >
            {isFa ? 'خالی‌کردن حافظهٔ مدل' : 'Unload model'}
          </Button>
          </>
        }
      >
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-2">
          {models.map((m) => {
            const active = m.id === activeModelId;
            return (
              <button
                key={m.id}
                disabled={!m.cached}
                aria-pressed={active}
                onClick={() => setActiveModelId(m.id)}
                className={cx(
                  'text-start rounded-xl border p-3 transition cursor-pointer',
                  active
                    ? 'border-indigo-500 bg-indigo-950/40 text-white'
                    : 'border-slate-800 bg-slate-950/50 text-slate-300 hover:border-slate-700',
                )}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-bold ltr-nums">{m.name}</span>
                  <span className="flex items-center gap-1">
                    {m.loaded && <Badge tone="green">{isFa ? 'بارگذاری‌شده' : 'loaded'}</Badge>}
                    {!m.cached && <Badge tone="amber">{t('not_cached')}</Badge>}
                    <Badge tone={m.cached ? 'blue' : 'amber'}>{m.params}</Badge>
                  </span>
                </div>
                <div className="text-[10px] text-slate-500 mt-1">
                  {m.num_layers} {isFa ? 'لایه' : 'layers'} · {m.num_heads}/{m.num_kv_heads} {isFa ? 'سر' : 'heads'} · {m.head_dim}d
                </div>
                <div className="text-[10px] text-slate-400 mt-1 line-clamp-2" dir={isFa ? 'rtl' : 'ltr'}>
                  {isFa ? m.description_fa : m.description_en}
                </div>
              </button>
            );
          })}
        </div>
        {actionError && <div className="mt-3"><ErrorBanner message={actionError} /></div>}
      </Card>

      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,0.9fr)] gap-4">
        <Card title={t('spec_table')} subtitle={isFa ? model.description_fa : model.description_en}>
          <div className="grid sm:grid-cols-2 gap-x-4 gap-y-0">
            {spec.map((row) => (
              <div key={row.label} className="flex items-center justify-between gap-2 py-2 border-b border-slate-800/60 text-[11px]">
                <span className="text-slate-500">{row.label}</span>
                <span className={cx('font-semibold text-slate-200', row.ltr && 'font-mono text-[10px]')} dir={row.ltr ? 'ltr' : undefined}>
                  {row.value}
                </span>
              </div>
            ))}
          </div>
          <div className="flex flex-wrap gap-1.5 mt-3">
            {model.loaded && <Badge tone="green">● {isFa ? 'در حافظه' : 'in memory'}</Badge>}
            <Badge tone="blue">{isFa ? 'در کش محلی' : 'Local cache'}</Badge>
            <Badge tone="slate">{model.family}</Badge>
            <Badge tone="slate">{model.tie_embeddings ? 'tied LM head' : 'untied LM head'}</Badge>
          </div>
        </Card>

        <Card
          title={t('layer_map')}
          actions={
            <span className="text-[10px] text-slate-500">
              {fullLayers} {t('layer_full')} · {slidingLayers} {t('layer_sliding')}
            </span>
          }
          subtitle={`${model.name} · ${t('field_sliding')}: ${model.sliding_window ?? '—'}`}
        >
          <div className="grid grid-cols-6 sm:grid-cols-8 md:grid-cols-10 gap-1.5">
            {model.layer_types.map((lt, i) => {
              const sliding = lt === 'sliding_attention';
              return (
                <button
                  key={i}
                  aria-label={`L${i} · ${lt}`}
                  aria-pressed={i === layerIndex}
                  onClick={() => setLayer(i)}
                  title={`${i}: ${lt}`}
                  className="rounded-lg border px-1 py-2 text-center aria-pressed:ring-2 aria-pressed:ring-white"
                  style={{
                    borderColor: sliding ? palette.warn : palette.accent,
                    background: sliding ? `${palette.warn}22` : `${palette.accent}22`,
                  }}
                >
                  <div className="ltr-nums text-[10px] font-bold text-slate-100">{i}</div>
                  <div className="text-[8px] font-semibold" style={{ color: sliding ? palette.warn : palette.accent }}>
                    {sliding ? 'S' : lt === 'full_attention' ? 'F' : 'R'}
                  </div>
                </button>
              );
            })}
          </div>
          <div className="flex items-center gap-4 text-[10px] text-slate-500 mt-3">
            <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded" style={{ background: `${palette.accent}55`, border: `1px solid ${palette.accent}` }} /> F = {t('layer_full')}</span>
            <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded" style={{ background: `${palette.warn}55`, border: `1px solid ${palette.warn}` }} /> S = {t('layer_sliding')}</span>
          </div>
          <div className="mt-4 rounded-xl border border-slate-800 bg-slate-950/50 p-3 text-[11px] text-slate-400 leading-relaxed">
            {linear ? <p>{isFa ? 'R: حالت بازگشتی است و در برآورد حافظهٔ KV حساب نمی‌شود.' : 'R: recurrent state, excluded from the KV estimate.'}</p> : <SelectField label={isFa ? 'سر پرسش در لایهٔ انتخاب‌شده' : 'Query head in selected layer'} value={queryIndex} onChange={e => setQuery(Number(e.target.value))}>
              {Array.from({ length: model.num_heads }, (_, i) => <option key={i} value={i}>Q{i}</option>)}
            </SelectField>}
            <output className="block mt-3 space-y-1">
              {!linear && <span dir="ltr" className="block font-mono text-indigo-200">L{layerIndex} · {model.layer_types[layerIndex]} · Q{queryIndex} → KV{Math.floor(queryIndex / model.group_size)} {shared && '(shared)'}</span>}
              <span>{isFa ? 'طول مؤثر برای برآورد حافظهٔ این لایه' : 'Effective length for this layer estimate'}: {fmtInt(effectiveTokens)}</span>
            </output>
          </div>
        </Card>
      </div>

      <Card
        title={
          <span className="flex items-center gap-2">
            <MemoryStick className="w-4 h-4 text-amber-400" />
            {t('kv_calculator')}
          </span>
        }
        subtitle={t('kv_formula')}
      >
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-4">
          <RangeField label={t('kv_seq')} value={seqLen} min={64} max={8192} step={64} onChange={setSeqLen} display={fmtInt(seqLen)} />
          <RangeField label={t('kv_batch')} value={batch} min={1} max={8} step={1} onChange={setBatch} />
          <SelectField label={t('kv_precision')} value={precision} onChange={(e) => setPrecision(e.target.value)}>
            {PRECISIONS.map((p) => (
              <option key={p.id} value={p.id} className="bg-slate-900">{p.label}</option>
            ))}
          </SelectField>
          <RangeField label={t('kv_retained')} value={keptPct} min={5} max={100} step={5} onChange={setKeptPct} display={`${keptPct}%`} />
        </div>
        <div className="mb-4">
          <Toggle
            checked={considerSliding}
            onChange={setConsiderSliding}
            label={isFa ? 'احتساب پنجرهٔ لغزان برای لایه‌های sliding' : 'Account for sliding-window caps on sliding layers'}
            hint={isFa ? 'در این برآورد، طول مؤثر هر لایهٔ لغزان به اندازهٔ پنجرهٔ همان مدل محدود می‌شود.' : 'Cap each sliding layer at its own model’s window in this estimate.'}
          />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 mb-4">
          <StatCard label={t('kv_full_memory')} value={fmtBytes(fullBytes)} icon={<Database className="w-3.5 h-3.5" />} accent={palette.accent} hint={`${model.name} · ${fmtInt(seqLen)} tokens · batch ${batch}`} />
          <StatCard label={t('kv_kept_memory')} value={fmtBytes(keptBytes)} icon={<HardDrive className="w-3.5 h-3.5" />} accent={palette.good} hint={`${keptPct}% ${isFa ? 'نگه‌داشته' : 'kept'}`} />
          <StatCard label={t('kv_saved')} value={fmtBytes(fullBytes - keptBytes)} icon={<Sparkles className="w-3.5 h-3.5" />} accent={palette.warn} hint={`${100 - keptPct}% ${isFa ? 'آزادشده' : 'saved'}`} />
        </div>

        <div className="overflow-x-auto" dir="ltr">
          {active && <div className="h-[260px]" style={{ minWidth: 100 + compareData.length * 135 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={compareData} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
              <YAxis unit=" MiB" width={82} tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
              <Tooltip
                contentStyle={{ background: '#0f172a', border: '1px solid #334155', borderRadius: 12, fontSize: 11 }}
                formatter={(value, name) => [`${Number(value ?? 0).toFixed(2)} MiB`, String(name) === 'full' ? t('kv_full_memory') : t('kv_kept_memory')]}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} formatter={(value) => (value === 'full' ? t('kv_full_memory') : t('kv_kept_memory'))} />
              <Bar dataKey="full" fill={palette.removed} radius={[4, 4, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="kept" fill={palette.accent} radius={[4, 4, 0, 0]} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
          </div>}
        </div>
        <p className="text-[10px] text-slate-500 mt-2 leading-relaxed">
          {isFa
            ? 'این برآورد فقط حجم داده‌های K و V را نشان می‌دهد، نه مصرف واقعی حافظه یا مقدار حافظهٔ آزادشده. ظرفیت بافر از پیش تخصیص‌یافته، وزن‌ها و حافظهٔ موقت در آن حساب نشده‌اند.'
            : 'Estimated K/V payload only, not measured memory usage or savings. Excludes preallocated spare capacity, weights and temporary buffers.'}
        </p>
      </Card>

      <Card title={isFa ? 'مدل‌ها در همین تنظیمات' : 'Models at these settings'}>
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          {models.map((m) => {
            const full = kvBytes(m, seqLen, batch, bytesPerVal, considerSliding, 1);
            const kept = full * (keptPct / 100);
            return (
              <button
                key={m.id}
                disabled={!m.cached}
                aria-pressed={m.id === activeModelId}
                onClick={() => setActiveModelId(m.id)}
                className={cx(
                  'text-start rounded-xl border p-3 transition cursor-pointer',
                  m.id === activeModelId ? 'border-indigo-500 bg-indigo-950/30' : 'border-slate-800 bg-slate-950/50 hover:border-slate-700',
                )}
              >
                <div className="flex items-center gap-1.5 mb-1">
                  <Layers className="w-3.5 h-3.5 text-indigo-300" />
                  <span className="text-xs font-bold text-slate-100 ltr-nums">{m.name}</span>
                </div>
                {!m.cached && <Badge tone="amber">{t('not_cached')}</Badge>}
                <div className="ltr-nums text-[11px] text-slate-300">{fmtBytes(full)} → <span style={{ color: palette.good }}>{fmtBytes(kept)}</span></div>
                <div className="text-[10px] text-slate-500 mt-0.5">{m.num_layers}L · {m.num_kv_heads} KV heads · {m.head_dim}d</div>
              </button>
            );
          })}
        </div>
      </Card>
    </div>
  );
}
