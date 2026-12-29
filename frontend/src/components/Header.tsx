import { useRef, useState } from 'react';
import {
  BookMarked,
  BrainCircuit,
  Check,
  Database,
  Eye,
  Globe2,
  Layers,
  Menu,
  Palette as PaletteIcon,
  Server,
  X,
} from 'lucide-react';
import { useApp } from '../context/AppContext';
import { PALETTES, COLORBLIND_SVG_FILTERS } from '../lib/a11y';
import { NAV_GROUPS } from '../lib/nav';
import { useStudio } from '../studio/StudioContext';
import type { PaletteMode, SimulationFilter, TabId } from '../types';
import { Badge, Button, cx } from './ui';

export function Header({
  activeTab,
  onTab,
}: {
  activeTab: TabId;
  onTab: (tab: TabId) => void;
}) {
  const { lang, setLang, t, a11y, setA11y, models, modelsLoading, health, healthError, activeModelId, setActiveModelId, palette } = useApp();
  const { openModelManager, openDatasetManager, openGlossary } = useStudio();
  const accessButton = useRef<HTMLButtonElement>(null);
  const menuButton = useRef<HTMLButtonElement>(null);
  const [showA11y, setShowA11y] = useState(false);
  const [showMobileNav, setShowMobileNav] = useState(false);
  const isFa = lang === 'fa';

  const activeModel = models.find((m) => m.id === activeModelId);
  const modelOptions = (
    <>
      {!activeModelId && <option value="" disabled>{modelsLoading ? t('loading') : t('no_cached')}</option>}
      {models.map(m => (
        <option key={m.id} value={m.id} disabled={!m.cached} className="bg-slate-900 text-slate-100">
          {m.name} · {m.params}{!m.cached ? ` · ${t('not_cached')}` : ''}
        </option>
      ))}
    </>
  );

  const simOptions: { id: SimulationFilter; label: string }[] = [
    { id: 'none', label: t('sim_none') },
    { id: 'deuteranopia', label: isFa ? 'شبیه‌سازی دوتِرانوبیا' : 'Deuteranopia' },
    { id: 'protanopia', label: isFa ? 'شبیه‌سازی پروتانوبیا' : 'Protanopia' },
    { id: 'tritanopia', label: isFa ? 'شبیه‌سازی تریتانوبیا' : 'Tritanopia' },
    { id: 'achromatopsia', label: isFa ? 'شبیه‌سازی آکروماتوپسی' : 'Achromatopsia' },
  ];

  const paletteOptions: { id: PaletteMode; label: string }[] = [
    { id: 'standard', label: t('palette_standard') },
    { id: 'deuteranopia', label: t('palette_deuteranopia') },
    { id: 'tritanopia', label: t('palette_tritanopia') },
    { id: 'monochrome', label: t('palette_monochrome') },
  ];

  const filterMatrix = a11y.simulationFilter !== 'none' ? COLORBLIND_SVG_FILTERS[a11y.simulationFilter] : null;

  return (
    <header className="sticky top-0 z-50 border-b border-slate-800/80 bg-slate-950/95 backdrop-blur-xl" onKeyDown={e => {
      if (e.key !== 'Escape') return;
      if (showA11y) {
        setShowA11y(false);
        accessButton.current?.focus();
      } else if (showMobileNav) {
        setShowMobileNav(false);
        menuButton.current?.focus();
      }
    }}>
      <span className="sr-only" id="model-hint">{t('local_hint')}</span>
      {filterMatrix && (
        <svg className="hidden" aria-hidden>
          <defs>
            <filter id="fk-sim-filter">
              <feColorMatrix type="matrix" values={filterMatrix} />
            </filter>
          </defs>
        </svg>
      )}
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between gap-3 h-16">
          {/* brand */}
          <div className="flex items-center gap-3 min-w-0">
            <div
              className="w-10 h-10 rounded-xl flex items-center justify-center text-white font-black text-lg shadow-lg shrink-0"
              style={{ background: `linear-gradient(135deg, ${palette.accent}, ${palette.accent2})` }}
            >
              Ψ
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="font-extrabold text-sm sm:text-base text-white tracking-tight truncate" dir="ltr">{t('app_name')}</span>
                <Badge tone="violet" className="hidden sm:inline-flex">{t('protocol_badge')}</Badge>
                <Badge tone="green" className="hidden md:inline-flex">{t('clean_badge')}</Badge>
              </div>
              <p className="text-[11px] text-slate-400 truncate hidden sm:block">{t('app_tagline')}</p>
            </div>
          </div>

          {/* tools */}
          <div className="flex items-center gap-1.5 sm:gap-2">
            {/* server status */}
            <span
              className={cx(
                'hidden lg:inline-flex items-center gap-1.5 rounded-lg border px-2 py-1.5 text-[10px] font-semibold',
                healthError
                  ? 'border-rose-500/30 bg-rose-950/40 text-rose-300'
                  : health
                    ? 'border-emerald-500/25 bg-emerald-950/30 text-emerald-300'
                    : 'border-slate-700 bg-slate-900 text-slate-400',
              )}
              title={health ? `${health.device} • ${health.version}` : t('status_checking')}
            >
              <span
                className={cx(
                  'w-1.5 h-1.5 rounded-full',
                  healthError ? 'bg-rose-400' : health ? 'bg-emerald-400' : 'bg-slate-500',
                )}
              />
              <Server className="w-3 h-3" />
              {healthError ? t('status_down') : health ? t('status_ok') : t('status_checking')}
            </span>

            {/* model selector */}
            <div className="hidden md:flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/80 px-2 py-1.5">
              <BrainCircuit className="w-3.5 h-3.5 text-amber-400" />
              <select
                aria-label={t('model')}
                aria-describedby="model-hint"
                title={t('local_hint')}
                value={activeModelId}
                onChange={(e) => setActiveModelId(e.target.value)}
                disabled={modelsLoading || models.length === 0}
                className="bg-transparent text-[11px] font-semibold text-amber-200 focus:outline-none max-w-[150px] cursor-pointer"
              >
                {modelOptions}
              </select>
              {activeModel?.loaded && (
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" title="model loaded" />
              )}
            </div>

            {/* studio quick actions */}
            <div className="hidden sm:flex items-center gap-1">
              <button
                type="button"
                onClick={openGlossary}
                title={t('studio_glossary')}
                aria-label={t('studio_glossary')}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900/80 px-2 py-1.5 text-xs font-semibold text-slate-300 transition hover:bg-slate-800 hover:text-white cursor-pointer"
              >
                <BookMarked className="w-3.5 h-3.5 text-indigo-300" />
                <span className="hidden xl:inline">{t('studio_glossary')}</span>
              </button>
              <button
                type="button"
                onClick={openModelManager}
                title={t('studio_models')}
                aria-label={t('studio_models')}
                className="hidden lg:inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900/80 px-2 py-1.5 text-xs font-semibold text-slate-300 transition hover:bg-slate-800 hover:text-white cursor-pointer"
              >
                <Layers className="w-3.5 h-3.5 text-indigo-300" />
              </button>
              <button
                type="button"
                onClick={openDatasetManager}
                title={t('studio_datasets')}
                aria-label={t('studio_datasets')}
                className="hidden lg:inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900/80 px-2 py-1.5 text-xs font-semibold text-slate-300 transition hover:bg-slate-800 hover:text-white cursor-pointer"
              >
                <Database className="w-3.5 h-3.5 text-indigo-300" />
              </button>
            </div>

            {/* accessibility menu */}
            <div className="relative">
              <button
                ref={accessButton}
                aria-label={t('accessibility')}
                onClick={() => setShowA11y((v) => !v)}
                className={cx(
                  'flex items-center gap-1.5 px-2 py-1.5 rounded-lg text-xs font-semibold border transition cursor-pointer',
                  a11y.palette !== 'standard' || a11y.highContrast || a11y.simulationFilter !== 'none'
                    ? 'bg-amber-500/15 text-amber-300 border-amber-500/40'
                    : 'bg-slate-900 hover:bg-slate-800 text-slate-300 border-slate-700',
                )}
                title={t('accessibility')}
                aria-expanded={showA11y}
              >
                <Eye className="w-3.5 h-3.5 text-amber-400" />
                <span className="hidden sm:inline">{t('accessibility')}</span>
              </button>
              {showA11y && (
                <>
                  <button tabIndex={-1} className="fixed inset-0 z-40 cursor-default" aria-label={t('close')} onClick={() => setShowA11y(false)} />
                  <div className="fixed top-14 end-3 w-96 max-w-[calc(100vw-1.5rem)] max-h-[75dvh] overflow-y-auto z-50 rounded-2xl border border-slate-700 bg-slate-900 p-4 shadow-2xl space-y-3">
                    <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                      <span className="font-bold text-xs text-white flex items-center gap-1.5">
                        <PaletteIcon className="w-3.5 h-3.5 text-amber-400" />
                        {t('accessibility')}
                      </span>
                      <button onClick={() => setShowA11y(false)} className="text-slate-400 hover:text-white cursor-pointer" aria-label={t('close')}>
                        <X className="w-4 h-4" />
                      </button>
                    </div>

                    <div>
                      <div className="text-[11px] font-semibold text-slate-300 mb-1.5">{t('palette')}</div>
                      <div className="grid grid-cols-2 gap-1.5">
                        {paletteOptions.map((opt) => {
                          const active = a11y.palette === opt.id;
                          const p = PALETTES[opt.id];
                          return (
                            <button
                              key={opt.id}
                              aria-pressed={active}
                              onClick={() => setA11y({ ...a11y, palette: opt.id })}
                              className={cx(
                                'flex items-center gap-2 rounded-lg border px-2 py-1.5 text-[11px] text-start transition cursor-pointer',
                                active
                                  ? 'border-indigo-500 bg-indigo-950/60 text-white'
                                  : 'border-slate-800 bg-slate-950/60 text-slate-400 hover:text-slate-200',
                              )}
                            >
                              <span className="flex -space-x-0.5 shrink-0">
                                <span className="w-3 h-3 rounded-full border border-slate-900" style={{ background: p.accent }} />
                                <span className="w-3 h-3 rounded-full border border-slate-900" style={{ background: p.accent2 }} />
                                <span className="w-3 h-3 rounded-full border border-slate-900" style={{ background: p.warn }} />
                              </span>
                              <span className="truncate flex-1">{opt.label}</span>
                              {active && <Check className="w-3 h-3 text-emerald-400 shrink-0" />}
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    <div className="space-y-2 pt-2 border-t border-slate-800">
                      <label className="flex items-center justify-between gap-2 text-[11px] text-slate-200">
                        <span>{t('symbols_toggle')}</span>
                        <input type="checkbox" checked={a11y.symbols} onChange={(e) => setA11y({ ...a11y, symbols: e.target.checked })} className="w-4 h-4 accent-indigo-500" />
                      </label>
                      <label className="flex items-center justify-between gap-2 text-[11px] text-slate-200">
                        <span>{t('high_contrast')}</span>
                        <input type="checkbox" checked={a11y.highContrast} onChange={(e) => setA11y({ ...a11y, highContrast: e.target.checked })} className="w-4 h-4 accent-indigo-500" />
                      </label>
                      <label className="flex items-center justify-between gap-2 text-[11px] text-slate-200">
                        <span>{t('reduced_motion')}</span>
                        <input type="checkbox" checked={a11y.reducedMotion} onChange={(e) => setA11y({ ...a11y, reducedMotion: e.target.checked })} className="w-4 h-4 accent-indigo-500" />
                      </label>
                    </div>

                    <div className="pt-2 border-t border-slate-800">
                      <div className="text-[11px] font-semibold text-slate-300 mb-1">{t('simulation_filter')}</div>
                      <select
                        aria-label={t('simulation_filter')}
                        value={a11y.simulationFilter}
                        onChange={(e) => setA11y({ ...a11y, simulationFilter: e.target.value as SimulationFilter })}
                        className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-[11px] text-slate-200"
                      >
                        {simOptions.map((o) => (
                          <option key={o.id} value={o.id}>{o.label}</option>
                        ))}
                      </select>
                    </div>
                  </div>
                </>
              )}
            </div>

            {/* language */}
            <button
              onClick={() => setLang(isFa ? 'en' : 'fa')}
              className="flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs font-semibold bg-slate-900 hover:bg-slate-800 text-slate-300 border border-slate-700 cursor-pointer"
              title={t('language')}
            >
              <Globe2 className="w-3.5 h-3.5" />
              <span>{isFa ? 'EN' : 'FA'}</span>
            </button>

            {/* mobile nav trigger */}
            <button
              ref={menuButton}
              onClick={() => setShowMobileNav((v) => !v)}
              className="lg:hidden p-2 rounded-lg bg-slate-900 border border-slate-700 text-slate-300 cursor-pointer"
              aria-expanded={showMobileNav}
              aria-label={isFa ? 'فهرست' : 'Menu'}
            >
              <Menu className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* mobile nav drawer */}
        {showMobileNav && (
          <div className="lg:hidden border-t border-slate-800/60 py-3 max-h-[72dvh] overflow-y-auto space-y-4">
            {NAV_GROUPS.map((group) => (
              <div key={group.id} className="space-y-1.5">
                <div className="px-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                  {t(group.labelKey)}
                </div>
                <nav className="grid grid-cols-2 gap-1.5" aria-label={t(group.labelKey)}>
                  {group.items.map((item) => {
                    const Icon = item.icon;
                    const active = activeTab === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        aria-current={active ? 'page' : undefined}
                        onClick={() => {
                          onTab(item.id);
                          setShowMobileNav(false);
                        }}
                        className={cx(
                          'flex items-center gap-2 px-3 py-2 rounded-xl text-xs font-semibold border',
                          active
                            ? 'bg-indigo-600/15 text-indigo-200 border-indigo-500/40'
                            : 'text-slate-400 bg-slate-900/60 border-slate-800',
                        )}
                      >
                        <Icon className="w-4 h-4 shrink-0" />
                        <span className="truncate">{t(item.labelKey)}</span>
                      </button>
                    );
                  })}
                </nav>
              </div>
            ))}

            <div className="space-y-1.5 pt-2 border-t border-slate-800/60">
              <div className="px-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                {t('studio_catalog')}
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setShowMobileNav(false);
                    openModelManager();
                  }}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/60 px-2 py-1.5 text-[11px] font-semibold text-slate-300"
                >
                  <Layers className="w-3.5 h-3.5" />
                  {t('studio_models')}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setShowMobileNav(false);
                    openDatasetManager();
                  }}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/60 px-2 py-1.5 text-[11px] font-semibold text-slate-300"
                >
                  <Database className="w-3.5 h-3.5" />
                  {t('studio_datasets')}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setShowMobileNav(false);
                    openGlossary();
                  }}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/60 px-2 py-1.5 text-[11px] font-semibold text-slate-300"
                >
                  <BookMarked className="w-3.5 h-3.5" />
                  {t('studio_glossary')}
                </button>
              </div>
            </div>

            <div className="flex items-center gap-2 pt-2 border-t border-slate-800/60">
              <span className="text-[11px] text-slate-400">{t('model')}:</span>
              <select
                aria-label={t('model')}
                aria-describedby="model-hint"
                disabled={modelsLoading || !models.length}
                value={activeModelId}
                onChange={(e) => setActiveModelId(e.target.value)}
                className="flex-1 min-w-0 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1.5 text-[11px] text-amber-200"
              >
                {modelOptions}
              </select>
            </div>
            <p className="text-xs text-slate-300">{t('local_hint')}</p>
          </div>
        )}
      </div>
      {filterMatrix && (
        <div className="bg-purple-950/70 border-b border-purple-600/30 px-4 py-1 text-[11px] text-purple-200 flex items-center justify-between">
          <span>
            {isFa ? 'شبیه‌ساز دید رنگی فعال است' : 'Color-vision simulator active'}: {a11y.simulationFilter}
          </span>
          <Button size="sm" variant="ghost" onClick={() => setA11y({ ...a11y, simulationFilter: 'none' })}>
            {t('close')}
          </Button>
        </div>
      )}
    </header>
  );
}
