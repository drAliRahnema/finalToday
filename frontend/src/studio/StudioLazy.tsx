import { lazy, Suspense } from 'react';
import type { ComponentType } from 'react';
import { useApp } from '../context/AppContext';

const load = () => import('./StudioViews');

const VIEWS: Record<StudioViewName, ComponentType> = {
  playground: lazy(() => load().then((m) => ({ default: m.StudioPlaygroundView }))),
  benchmark: lazy(() => load().then((m) => ({ default: m.StudioBenchmarkView }))),
  architecture: lazy(() => load().then((m) => ({ default: m.StudioArchitectureView }))),
  findings: lazy(() => load().then((m) => ({ default: m.StudioFindingsView }))),
  generation: lazy(() => load().then((m) => ({ default: m.GenerationPage }))),
  stress: lazy(() => load().then((m) => ({ default: m.StressPage }))),
  insights: lazy(() => load().then((m) => ({ default: m.InsightsPage }))),
  imozuru: lazy(() => load().then((m) => ({ default: m.ImozuruPage }))),
  proposal: lazy(() => load().then((m) => ({ default: m.ProposalPage }))),
};

export type StudioViewName =
  | 'playground'
  | 'benchmark'
  | 'architecture'
  | 'findings'
  | 'generation'
  | 'stress'
  | 'insights'
  | 'imozuru'
  | 'proposal';

export function StudioLazyView({ name }: { name: StudioViewName }) {
  const { t } = useApp();
  const View = VIEWS[name];
  return (
    <Suspense
      fallback={
        <div role="status" className="rounded-2xl border border-slate-800 bg-slate-900/50 px-4 py-10 text-center text-xs text-slate-400">
          {t('loading')}
        </div>
      }
    >
      <View />
    </Suspense>
  );
}
