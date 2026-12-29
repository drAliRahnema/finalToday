import { FlaskConical, Info, Sparkles } from 'lucide-react';
import { useApp } from '../context/AppContext';
import { cx } from '../components/ui';
import { useStudio } from './StudioContext';
import type { StudioViewTab } from './StudioContext';

const LABELS: Record<StudioViewTab, { realFa: string; realEn: string; simFa: string; simEn: string; simHintFa: string; simHintEn: string }> = {
  playground: {
    realFa: 'اجرای واقعی (بک‌اند)',
    realEn: 'Real backend run',
    simFa: 'کاوش و تحلیل حساسیت (استودیو)',
    simEn: 'Exploration & sensitivity (Studio)',
    simHintFa: 'این نما با موتور شبیه‌سازی تحلیلی سمت مرورگر (کاتالوگ مدل‌های Rasbt و myTest) اجرا می‌شود و برای کاوش سریع و آموزش است. برای عدد و شاهد نهایی، از نمای «اجرای واقعی» استفاده کنید.',
    simHintEn: 'This view runs the client-side analytical simulator (Rasbt / myTest model catalog) for fast exploration and teaching. Use the real backend view for final measurements and evidence.',
  },
  benchmark: {
    realFa: 'نتایج واقعی (بک‌اند)',
    realEn: 'Real results (backend)',
    simFa: 'مقایسهٔ ۲۵ روش (استودیو)',
    simEn: '25-method comparison (Studio)',
    simHintFa: 'مقایسهٔ تعاملی ۲۵ سیاست حذف KV روی موتور شبیه‌سازی myTest. این اعداد از اجرای واقعی مدل روی سرور به دست نیامده‌اند.',
    simHintEn: 'Interactive comparison of 25 KV eviction policies using the myTest simulation engine. These numbers do not come from real server model runs.',
  },
  architecture: {
    realFa: 'مشخصات مدل واقعی',
    realEn: 'Real model specs',
    simFa: 'بازرس عمیق KV (استودیو)',
    simEn: 'Deep KV inspector (Studio)',
    simHintFa: 'بازرس تعاملی لایه‌ها، سرهای GQA، ماسک چهاربعدی، پنجرهٔ لغزان و کرنل‌های مقالات روی مدل‌های شبیه‌سازی. برای حافظهٔ واقعی مدل محلی به نمای «مشخصات مدل واقعی» برگردید.',
    simHintEn: 'Interactive inspector for layers, GQA heads, 4D masks, sliding windows and paper kernels on simulated models. Switch back to the real model spec view for local model memory.',
  },
  findings: {
    realFa: 'شواهد و گزارش واقعی',
    realEn: 'Real evidence & report',
    simFa: 'خودآزمون، ۳۰ آزمایش و ۱۶ مدل (استودیو)',
    simEn: 'Self-check, 30 experiments & 16 models (Studio)',
    simHintFa: 'این بخش شامل خودآزمون زنده، مرجع پروتکل v2، جدول ۱۶ مدل Rasbt و اجرای ۳۰ آزمایش شبیه‌سازی myTest است. شواهد نهایی رساله در نمای «شواهد و گزارش واقعی» قرار دارد.',
    simHintEn: 'This view contains live self-checks, protocol v2 reference, the 16-model Rasbt table and 30 simulated experiments from myTest. Final thesis evidence lives in the real evidence view.',
  },
};

export function StudioModeSwitch({ tab }: { tab: StudioViewTab }) {
  const { lang } = useApp();
  const { viewModes, setViewMode } = useStudio();
  const isFa = lang === 'fa';
  const mode = viewModes[tab];
  const labels = LABELS[tab];

  return (
    <div className="space-y-2.5">
      <div
        role="tablist"
        aria-label={isFa ? 'انتخاب نمای اندازه‌گیری یا شبیه‌سازی' : 'Choose measurement or simulation view'}
        className="inline-flex flex-wrap items-center gap-1 rounded-2xl border border-slate-800 bg-slate-900/70 p-1"
      >
        <button
          role="tab"
          aria-selected={mode === 'real'}
          onClick={() => setViewMode(tab, 'real')}
          className={cx(
            'inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-[11px] font-semibold transition cursor-pointer',
            mode === 'real' ? 'bg-indigo-600 text-white shadow-lg shadow-indigo-950/40' : 'text-slate-400 hover:text-slate-100',
          )}
        >
          <FlaskConical className="w-3.5 h-3.5" />
          {isFa ? labels.realFa : labels.realEn}
        </button>
        <button
          role="tab"
          aria-selected={mode === 'studio'}
          onClick={() => setViewMode(tab, 'studio')}
          className={cx(
            'inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-[11px] font-semibold transition cursor-pointer',
            mode === 'studio' ? 'bg-indigo-600 text-white shadow-lg shadow-indigo-950/40' : 'text-slate-400 hover:text-slate-100',
          )}
        >
          <Sparkles className="w-3.5 h-3.5" />
          {isFa ? labels.simFa : labels.simEn}
          <span className="rounded-md bg-white/15 px-1.5 py-0.5 text-[9px] font-bold">myTest</span>
        </button>
      </div>
      {mode === 'studio' && (
        <div className="flex items-start gap-2 rounded-xl border border-sky-500/25 bg-sky-950/25 px-3 py-2 text-[11px] leading-relaxed text-sky-100/90">
          <Info className="w-3.5 h-3.5 mt-0.5 shrink-0 text-sky-300" />
          <p className="flex-1">{isFa ? labels.simHintFa : labels.simHintEn}</p>
          <button
            onClick={() => setViewMode(tab, 'real')}
            className="shrink-0 text-[11px] font-semibold text-indigo-300 hover:text-indigo-200 underline cursor-pointer"
          >
            {isFa ? 'بازگشت به نمای واقعی' : 'Back to real view'}
          </button>
        </div>
      )}
    </div>
  );
}

export function StudioNotice({ kind }: { kind: 'generation' | 'stress' | 'insights' | 'imozuru' | 'proposal' }) {
  const { lang } = useApp();
  const isFa = lang === 'fa';
  const text: Record<typeof kind, { fa: string; en: string }> = {
    generation: {
      fa: 'ارزیابی کیفیت خروجی و تفاوت متن با موتور شبیه‌سازی myTest انجام می‌شود؛ برای اندازه‌گیری واقعی به «آزمایشگاه داور» یا «مقایسهٔ سیاست‌ها» بروید.',
      en: 'Output-quality and text-diff evaluation uses the myTest simulator; use Oracle Lab or Compare policies for real backend measurement.',
    },
    stress: {
      fa: 'آزمون‌های فشار حافظه و کوانتیزاسیون مبتنی بر برآوردهای تحلیلی موتور myTest هستند و مصرف واقعی VRAM را اندازه نمی‌گیرند.',
      en: 'Memory-stress and quantization tests are analytical estimates from the myTest engine and do not measure real VRAM usage.',
    },
    insights: {
      fa: 'شهودهای عمیق روی مدل‌های شبیه‌سازی و مرجع myTest محاسبه می‌شوند.',
      en: 'Deep insights are computed on myTest reference and simulated models.',
    },
    imozuru: {
      fa: 'آرشیو منابع اولیه، نقل‌قول‌های مستقیم و مفاهیم پژوهشی myTest.',
      en: 'Primary-source vault, verbatim quotes and research concepts from myTest.',
    },
    proposal: {
      fa: 'استودیوی پروپوزال و جمع‌بندی دفاع با متن‌های آمادهٔ myTest.',
      en: 'Proposal and defense-summary studio using myTest prepared texts.',
    },
  };
  return (
    <div className="flex items-start gap-2 rounded-xl border border-slate-700/70 bg-slate-900/60 px-3 py-2 text-[11px] leading-relaxed text-slate-300 mb-4">
      <Info className="w-3.5 h-3.5 mt-0.5 shrink-0 text-indigo-300" />
      <p>{isFa ? text[kind].fa : text[kind].en}</p>
    </div>
  );
}
