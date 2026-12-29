import { lazy, Suspense, useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Info, X } from 'lucide-react';
import { Header } from './components/Header';
import { cx } from './components/ui';
import { AppProvider, useApp } from './context/AppContext';
import { COLORBLIND_SVG_FILTERS } from './lib/a11y';
import { ArchitecturePage } from './pages/ArchitecturePage';
import { BenchmarkPage } from './pages/BenchmarkPage';
import { GuidePage } from './pages/GuidePage';
import { HistoryPage } from './pages/HistoryPage';
import { PlaygroundPage } from './pages/PlaygroundPage';
import type { JobDetail, TabId } from './types';

const FindingsPage = lazy(() => import('./pages/FindingsPage').then(m => ({ default: m.FindingsPage })));

function ToastStack() {
  const { t, toasts, dismissToast } = useApp();
  if (!toasts.length) return null;
  return (
    <div className="fixed bottom-5 start-5 z-[100] flex flex-col gap-2 w-[calc(100%-2.5rem)] max-w-sm">
      {toasts.map((toast) => (
        <div
          key={toast.id}
          role={toast.kind === 'error' ? 'alert' : 'status'}
          className={cx(
            'flex items-start gap-2.5 rounded-xl border px-3.5 py-2.5 shadow-2xl backdrop-blur-md text-xs leading-relaxed',
            toast.kind === 'success'
              ? 'border-emerald-500/35 bg-emerald-950/90 text-emerald-100'
              : toast.kind === 'error'
                ? 'border-rose-500/35 bg-rose-950/90 text-rose-100'
                : 'border-sky-500/35 bg-sky-950/90 text-sky-100',
          )}
        >
          {toast.kind === 'success' ? (
            <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5 text-emerald-400" />
          ) : toast.kind === 'error' ? (
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
          ) : (
            <Info className="w-4 h-4 shrink-0 mt-0.5 text-sky-400" />
          )}
          <span className="flex-1 break-words">{toast.message}</span>
          <button onClick={() => dismissToast(toast.id)} className="text-white/60 hover:text-white cursor-pointer" aria-label={t('close')}>
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      ))}
    </div>
  );
}

function Shell() {
  const { t, lang, a11y, health, palette } = useApp();
  const isFa = lang === 'fa';
  const [activeTab, setActiveTab] = useState<TabId>(() => {
    try {
      const saved = localStorage.getItem('fk_tab');
      return saved && ['playground', 'benchmark', 'architecture', 'findings', 'history', 'guide'].includes(saved) ? saved as TabId : 'playground';
    } catch {
      return 'playground';
    }
  });
  const [playgroundRun, setPlaygroundRun] = useState<JobDetail | null>(null);
  const [benchmarkRun, setBenchmarkRun] = useState<JobDetail | null>(null);

  useEffect(() => {
    document.title = `${t(`nav_${activeTab}`)} · ${t('app_name')}`;
  }, [activeTab, t]);

  useEffect(() => {
    window.scrollTo(0, 0);
    try {
      localStorage.setItem('fk_tab', activeTab);
    } catch {
      /* ignore */
    }
  }, [activeTab]);

  const filterMatrix = a11y.simulationFilter !== 'none' ? COLORBLIND_SVG_FILTERS[a11y.simulationFilter] : null;

  const openRun = (run: JobDetail) => {
    const tab: TabId = run.task === 'methods' ? 'benchmark' : 'playground';
    if (tab === 'benchmark') setBenchmarkRun(run);
    else setPlaygroundRun(run);
    setActiveTab(tab);
  };

  const pageClass = (tab: TabId) => cx(activeTab === tab ? 'block' : 'hidden', 'focus:outline-none');

  return (
    <div
      className="min-h-screen flex flex-col text-slate-100"
      style={{ filter: filterMatrix ? 'url(#fk-sim-filter)' : undefined }}
    >
      <a
        href="#fk-main"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:start-2 focus:z-[120] focus:rounded-lg focus:bg-indigo-600 focus:px-3 focus:py-2 focus:text-xs focus:text-white"
      >
        {isFa ? 'پرش به محتوای اصلی' : 'Skip to main content'}
      </a>
      <Header activeTab={activeTab} onTab={setActiveTab} />
      <main id="fk-main" className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-5 sm:py-6" tabIndex={-1}>
        <div className={pageClass('playground')}>
          <PlaygroundPage
            active={activeTab === 'playground'}
            initialRun={playgroundRun}
            onSendToBenchmark={openRun}
          />
        </div>
        <div className={pageClass('benchmark')}>
          <BenchmarkPage
            active={activeTab === 'benchmark'}
            initialRun={benchmarkRun}
          />
        </div>
        <div className={pageClass('architecture')}>
          <ArchitecturePage active={activeTab === 'architecture'} />
        </div>
        {activeTab === 'findings' && <Suspense fallback={<div role="status">{t('loading')}</div>}><FindingsPage /></Suspense>}
        {activeTab === 'history' && <HistoryPage onOpenRun={openRun} />}
        {activeTab === 'guide' && <GuidePage />}
      </main>

      <footer className="border-t border-slate-900 bg-slate-950/80 mt-8 py-5">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-2 text-[11px] text-slate-500">
          <div className="flex items-center gap-2 flex-wrap justify-center">
            <span className="w-2 h-2 rounded-full" style={{ background: health ? palette.good : palette.warn }} />
            <span className="font-semibold text-slate-400">{t('app_name')}</span>
            <span className="text-slate-700">|</span>
            <span>{t('footer_note')}</span>
          </div>
          <div className="flex items-center gap-3">
            {health && (
              <span className="ltr-nums text-slate-600">
                v{health.version} · {health.device}
              </span>
            )}
            <a href="/api/docs" target="_blank" rel="noreferrer" className="hover:text-indigo-300 underline">
              {t('footer_links')}
            </a>
          </div>
        </div>
      </footer>
      <ToastStack />
    </div>
  );
}

export default function App() {
  return (
    <AppProvider>
      <Shell />
    </AppProvider>
  );
}
