import { useEffect, useMemo, useState } from 'react';
import {
  BookOpen,
  Calculator,
  Filter,
  Layers,
  Search,
  ShieldAlert,
  Sigma,
} from 'lucide-react';
import { Badge, Card } from '../components/ui';
import { useApp } from '../context/AppContext';
import { GLOSSARY } from '../data/glossary';
import { api } from '../lib/api';
import type { MethodInfo } from '../types';

export function GuidePage() {
  const { t, lang } = useApp();
  const isFa = lang === 'fa';
  const [methods, setMethods] = useState<MethodInfo[]>([]);
  const [glossarySearch, setGlossarySearch] = useState('');

  useEffect(() => {
    let live = true;
    api.methods().then((m) => live && setMethods(m)).catch(() => undefined);
    return () => {
      live = false;
    };
  }, []);

  const families = useMemo(() => {
    const map = new Map<string, { id: string; label_fa: string; label_en: string; color: string; methods: MethodInfo[] }>();
    for (const m of methods) {
      if (!map.has(m.group)) {
        map.set(m.group, { id: m.group, label_fa: m.group_label_fa, label_en: m.group_label_en, color: m.group_color, methods: [] });
      }
      map.get(m.group)!.methods.push(m);
    }
    return [...map.values()];
  }, [methods]);

  const glossary = useMemo(() => {
    const q = glossarySearch.trim().toLowerCase();
    if (!q) return GLOSSARY;
    return GLOSSARY.filter((g) =>
      `${g.term_fa} ${g.term_en} ${g.def_fa} ${g.def_en}`.toLowerCase().includes(q),
    );
  }, [glossarySearch]);

  const protocol = [t('guide_protocol_1'), t('guide_protocol_2'), t('guide_protocol_3'), t('guide_protocol_4'), t('guide_protocol_5')];
  const metrics = [
    { key: 'ρ', text: t('metric_rho') },
    { key: 'τ', text: t('metric_kendall') },
    { key: 'Recall@K', text: t('metric_recall') },
    { key: 'Jaccard', text: t('metric_jaccard') },
    { key: 'ΔNLL', text: t('metric_dnll') },
    { key: 'KL', text: t('metric_kl') },
  ];

  return (
    <div className="space-y-5">
      <Card>
        <div className="flex items-start gap-3">
          <div className="w-10 h-10 rounded-xl bg-violet-500/10 border border-violet-500/30 flex items-center justify-center shrink-0">
            <BookOpen className="w-5 h-5 text-violet-300" />
          </div>
          <div>
            <h1 className="text-base font-bold text-white">{t('guide_title')}</h1>
            <p className="text-xs text-slate-400 leading-relaxed mt-1 max-w-3xl">
              {isFa
                ? 'این آزمایشگاه بر سه ستون بنا شده است: داور علّی Future-KL با حذف فیزیکی توکن، مدل‌های از-صفر مطابق کدهای rasbt، و ۲۵ سیاست رسمی حذف KV که با توجه و Q/K واقعی همان مدل اجرا می‌شوند.'
                : 'The lab rests on three pillars: the Future-KL causal oracle with physical token removal, rasbt-style from-scratch models, and 25 official KV policies run on the model’s real attention and Q/K.'}
            </p>
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card
          title={
            <span className="flex items-center gap-2">
              <Sigma className="w-4 h-4 text-indigo-400" />
              {t('guide_formula_title')}
            </span>
          }
        >
          <p className="text-xs text-slate-300 leading-relaxed mb-3">{t('guide_formula')}</p>
          <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 overflow-x-auto">
            <code className="text-[11px] text-indigo-200 whitespace-pre">
{`P = [t_0 ... t_{N-1}]                  prompt tokens
Y = [y_0 ... y_{m-1}]                  greedy continuation of FULL prompt (EOS cuts at m_eff)
p_k   = p(. | P,      Y_{<k})          reference distribution
q_i,k = p(. | P\\{i}, Y_{<k})          after removing token i (original RoPE ids kept)

D[i, k]  = KL( p_k || q_i,k )          full vocabulary, float64 accumulation
imp(t_i) = sum_{k=0}^{m_eff-1} D[i,k]`}
            </code>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 mt-3">
            {[
              { label: isFa ? 'مداخله' : 'Intervention', value: 'remove_gap' },
              { label: isFa ? 'جهت واگرایی' : 'Divergence', value: 'KL(full ‖ removed)' },
              { label: isFa ? 'افق پیش‌فرض' : 'Default horizon', value: 'm = 12' },
              { label: isFa ? 'سهمیهٔ پیش‌فرض' : 'Default budget', value: 'frac = 20%' },
              { label: isFa ? 'Sink' : 'Sink', value: '4 tokens' },
              { label: isFa ? 'برش' : 'Truncation', value: 'left @ 384' },
            ].map((x) => (
              <div key={x.label} className="rounded-lg border border-slate-800 bg-slate-950/50 px-2.5 py-2">
                <div className="text-[10px] text-slate-500">{x.label}</div>
                <div className="ltr-nums text-[11px] font-bold text-slate-200 font-mono">{x.value}</div>
              </div>
            ))}
          </div>
        </Card>

        <Card
          title={
            <span className="flex items-center gap-2">
              <Filter className="w-4 h-4 text-emerald-400" />
              {t('guide_protocol_title')}
            </span>
          }
        >
          <ol className="space-y-2.5">
            {protocol.map((line, i) => (
              <li key={i} className="flex items-start gap-2.5 text-xs text-slate-300 leading-relaxed">
                <span className="mt-0.5 w-5 h-5 rounded-lg bg-indigo-500/15 border border-indigo-500/30 text-indigo-300 text-[10px] font-bold flex items-center justify-center shrink-0">
                  {i + 1}
                </span>
                <span>{line}</span>
              </li>
            ))}
          </ol>
        </Card>
      </div>

      <Card
        title={
          <span className="flex items-center gap-2">
            <Calculator className="w-4 h-4 text-amber-400" />
            {t('guide_metrics_title')}
          </span>
        }
      >
        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
          {metrics.map((m) => (
            <div key={m.key} className="rounded-xl border border-slate-800 bg-slate-950/50 p-3">
              <div className="ltr-nums text-xs font-bold text-indigo-300 font-mono mb-1">{m.key}</div>
              <p className="text-[11px] text-slate-400 leading-relaxed">{m.text}</p>
            </div>
          ))}
        </div>
      </Card>

      <Card
        title={
          <span className="flex items-center gap-2">
            <Layers className="w-4 h-4 text-violet-400" />
            {isFa ? 'خانواده‌های ۲۵ روش' : '25 method families'}
          </span>
        }
        subtitle={isFa ? 'گروه‌بندی مطابق فصل ۲ و جدول ۶٫۲ رساله؛ توضیح هر الگوریتم از سند رسمی خود روش خوانده می‌شود.' : 'Grouping follows the thesis chapter 2 / table 6.2; each algorithm description comes from its own catalog entry.'}
      >
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          {families.map((f) => (
            <div key={f.id} className="rounded-xl border border-slate-800 bg-slate-950/50 p-3">
              <div className="flex items-center gap-2 mb-2">
                <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ background: f.color }} />
                <span className="text-xs font-bold text-slate-100">{isFa ? f.label_fa : f.label_en}</span>
                <Badge tone="slate" className="ms-auto">{f.methods.length}</Badge>
              </div>
              <div className="flex flex-wrap gap-1">
                {f.methods.map((m) => (
                  <span
                    key={m.name}
                    title={m.description}
                    className="font-mono text-[10px] px-1.5 py-0.5 rounded-md border border-slate-800 bg-slate-900/70 text-slate-300 ltr-nums"
                  >
                    {m.name}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </Card>

      <Card
        title={
          <span className="flex items-center gap-2">
            <BookOpen className="w-4 h-4 text-cyan-400" />
            {t('glossary_title')}
          </span>
        }
        actions={
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute top-1/2 -translate-y-1/2 start-2" />
            <input
              value={glossarySearch}
              onChange={(e) => setGlossarySearch(e.target.value)}
              placeholder={isFa ? 'جست‌وجو در واژه‌نامه…' : 'Search glossary…'}
              className="rounded-lg border border-slate-700 bg-slate-950/80 ps-8 pe-2 py-1.5 text-[11px] text-slate-200 w-44 focus:outline-none focus:border-indigo-500"
            />
          </div>
        }
      >
        <div className="grid sm:grid-cols-2 gap-3">
          {glossary.map((g) => (
            <div key={g.id} className="rounded-xl border border-slate-800 bg-slate-950/50 p-3.5 space-y-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-bold text-slate-100">{isFa ? g.term_fa : g.term_en}</span>
                {isFa && <span className="text-[10px] text-slate-500 font-mono ltr-nums">{g.term_en}</span>}
                <Badge tone="slate" className="ms-auto">{g.tag}</Badge>
              </div>
              {g.formula && (
                <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-2 py-1.5 overflow-x-auto">
                  <code className="text-[10px] text-indigo-200 whitespace-nowrap">{g.formula}</code>
                </div>
              )}
              <p className="text-[11px] text-slate-400 leading-relaxed">{isFa ? g.def_fa : g.def_en}</p>
            </div>
          ))}
        </div>
        {glossary.length === 0 && (
          <p className="text-xs text-slate-500 text-center py-6">{isFa ? 'واژه‌ای با این جست‌وجو پیدا نشد.' : 'No glossary entry matches.'}</p>
        )}
      </Card>

      <Card
        title={
          <span className="flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-amber-400" />
            {t('limitations_title')}
          </span>
        }
      >
        <div className="rounded-xl border border-amber-500/25 bg-amber-950/20 p-3.5">
          <p className="text-xs text-amber-100/90 leading-relaxed">{t('limitations_text')}</p>
        </div>
        <div className="grid sm:grid-cols-3 gap-2.5 mt-3 text-[11px]">
          <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-3">
            <div className="font-bold text-slate-200 mb-1">{isFa ? 'مدل‌های پوشش‌داده‌شده' : 'Models covered'}</div>
            <p className="text-slate-400 leading-relaxed">
              Qwen3-0.6B · Qwen3-1.7B · Gemma3-270M · Gemma3-1B-pt
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-3">
            <div className="font-bold text-slate-200 mb-1">{isFa ? 'روش‌های پوشش‌داده‌شده' : 'Methods covered'}</div>
            <p className="text-slate-400 leading-relaxed">
              {methods.length} {isFa ? 'سیاست رسمی از رساله' : 'official thesis policies'}
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-3">
            <div className="font-bold text-slate-200 mb-1">{isFa ? 'گزارش کمّی' : 'Quantitative report'}</div>
            <p className="text-slate-400 leading-relaxed">
              {isFa ? 'نویز bf16، حساسیت جایگاه و غیرجمع‌پذیری اهمیت تک‌توکنی در تب یافته‌ها' : 'bf16 noise, position sensitivity, non-additivity of single-token importance in Findings'}
            </p>
          </div>
        </div>
      </Card>
    </div>
  );
}
