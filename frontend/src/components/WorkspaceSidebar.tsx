import { BookMarked, Database, Layers } from 'lucide-react';
import { useApp } from '../context/AppContext';
import { NAV_GROUPS } from '../lib/nav';
import { useStudio } from '../studio/StudioContext';
import type { TabId } from '../types';
import { cx } from './ui';

export function WorkspaceSidebar({
  activeTab,
  onTab,
}: {
  activeTab: TabId;
  onTab: (tab: TabId) => void;
}) {
  const { t, lang } = useApp();
  const { activeModel, openModelManager, openDatasetManager, openGlossary } = useStudio();
  const isFa = lang === 'fa';

  return (
    <aside className="hidden lg:flex flex-col w-64 xl:w-72 shrink-0 border-e border-slate-800/70 bg-slate-950/35 sticky top-16 h-[calc(100dvh-4rem)] overflow-y-auto px-3 py-5">
      <div className="space-y-5 flex-1">
        {NAV_GROUPS.map((group) => (
          <div key={group.id} className="space-y-1.5">
            <div className="px-2.5 text-[10px] font-bold uppercase tracking-wider text-slate-500">
              {t(group.labelKey)}
            </div>
            <nav className="space-y-1" aria-label={t(group.labelKey)}>
              {group.items.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    aria-current={active ? 'page' : undefined}
                    onClick={() => onTab(item.id)}
                    className={cx(
                      'w-full flex items-start gap-2.5 rounded-xl border px-2.5 py-2 text-start transition cursor-pointer',
                      active
                        ? 'border-indigo-500/40 bg-indigo-600/15 text-white shadow-sm'
                        : 'border-transparent text-slate-400 hover:bg-slate-900/70 hover:text-slate-100',
                    )}
                  >
                    <Icon className={cx('mt-0.5 h-4 w-4 shrink-0', active ? 'text-indigo-300' : 'text-slate-500')} />
                    <span className="min-w-0 flex-1">
                      <span className="flex items-center justify-between gap-1.5">
                        <span className="truncate text-xs font-semibold leading-tight">{t(item.labelKey)}</span>
                        {item.badge && (
                          <span
                            className={cx(
                              'shrink-0 rounded-full px-1.5 py-0.5 text-[9px] font-bold leading-none',
                              active ? 'bg-indigo-500/25 text-indigo-200' : 'bg-slate-800 text-slate-400',
                            )}
                          >
                            {item.badge}
                          </span>
                        )}
                      </span>
                      <span className="mt-0.5 block truncate text-[10px] leading-tight text-slate-500">
                        {t(item.subKey)}
                      </span>
                    </span>
                  </button>
                );
              })}
            </nav>
          </div>
        ))}
      </div>

      <div className="mt-5 pt-4 border-t border-slate-800/70 space-y-2">
        <div className="px-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">
          {t('studio_catalog')}
        </div>
        <button
          type="button"
          onClick={openModelManager}
          className="w-full rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2.5 text-start transition hover:border-indigo-500/40 hover:bg-slate-900 cursor-pointer"
          title={t('studio_models_hint')}
        >
          <span className="flex items-center gap-1.5 text-[10px] text-slate-500">
            <Layers className="h-3 w-3" />
            {t('studio_active_model')}
          </span>
          <span className="mt-0.5 block truncate font-mono text-[11px] font-semibold text-slate-100" dir="ltr">
            {activeModel.name}
          </span>
          <span className="mt-0.5 block truncate text-[10px] text-slate-500">
            {activeModel.paramSize} · {activeModel.attentionType} · {isFa ? activeModel.descriptionFa : activeModel.descriptionEn}
          </span>
        </button>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={openModelManager}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/50 px-2 py-1.5 text-[10px] font-semibold text-slate-300 transition hover:border-indigo-500/40 hover:text-white cursor-pointer"
          >
            <Layers className="h-3 w-3" />
            {t('studio_models')}
          </button>
          <button
            type="button"
            onClick={openDatasetManager}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/50 px-2 py-1.5 text-[10px] font-semibold text-slate-300 transition hover:border-indigo-500/40 hover:text-white cursor-pointer"
          >
            <Database className="h-3 w-3" />
            {t('studio_datasets')}
          </button>
        </div>
        <button
          type="button"
          onClick={openGlossary}
          className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/50 px-2 py-1.5 text-[10px] font-semibold text-slate-300 transition hover:border-indigo-500/40 hover:text-white cursor-pointer"
        >
          <BookMarked className="h-3 w-3" />
          {t('studio_glossary')}
        </button>
      </div>
    </aside>
  );
}
