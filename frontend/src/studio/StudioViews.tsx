import { useMemo } from 'react';
import { PlaygroundTab } from './components/PlaygroundTab';
import { BenchmarkTab } from './components/BenchmarkTab';
import { GenerationImpactTab } from './components/GenerationImpactTab';
import { KVCacheArchitectureInspector } from './components/KVCacheArchitectureInspector';
import { StressTestingTab } from './components/StressTestingTab';
import { DeepInsightsTab } from './components/DeepInsightsTab';
import { ProposalStudioTab } from './components/ProposalStudioTab';
import { ImozuruDeepResearchTab } from './components/ImozuruDeepResearchTab';
import { FindingsTab } from './components/FindingsTab';
import { runFutureKlSimulation } from './utils/futureKlEngine';
import { useStudio } from './StudioContext';

export function StudioPlaygroundView() {
  const s = useStudio();
  return (
    <PlaygroundTab
      lang={s.lang}
      accessibility={s.accessibility}
      activeModel={s.activeModel}
      onOpenModelManager={s.openModelManager}
      selectedDatasetId={s.selectedDatasetId}
      setSelectedDatasetId={s.setSelectedDatasetId}
      isCustom={s.isCustom}
      setIsCustom={s.setIsCustom}
      customPromptText={s.customPromptText}
      setCustomPromptText={s.setCustomPromptText}
      customReferenceY={s.customReferenceY}
      setCustomReferenceY={s.setCustomReferenceY}
      customHasThinking={s.customHasThinking}
      setCustomHasThinking={s.setCustomHasThinking}
      customHasTools={s.customHasTools}
      setCustomHasTools={s.setCustomHasTools}
      mHorizon={s.mHorizon}
      setMHorizon={s.setMHorizon}
      budgetPercent={s.budgetPercent}
      setBudgetPercent={s.setBudgetPercent}
      intervention={s.intervention}
      setIntervention={s.setIntervention}
      metric={s.metric}
      setMetric={s.setMetric}
      normalization={s.normalization}
      setNormalization={s.setNormalization}
      temperature={s.temperature}
      setTemperature={s.setTemperature}
      sinkCount={s.sinkCount}
      setSinkCount={s.setSinkCount}
      onGoToComparativeBenchmark={s.goToBenchmarkSim}
      onGoToArchitecture={s.goToArchitectureSim}
      onGoToGeneration={s.goToGeneration}
      datasetList={s.datasetList}
      onOpenDatasetManager={s.openDatasetManager}
    />
  );
}

export function StudioBenchmarkView() {
  const s = useStudio();
  return (
    <BenchmarkTab
      lang={s.lang}
      accessibility={s.accessibility}
      activeModel={s.activeModel}
      modelsList={s.modelsList}
      onOpenModelManager={s.openModelManager}
      selectedDatasetId={s.selectedDatasetId}
      setSelectedDatasetId={s.setSelectedDatasetId}
      isCustom={s.isCustom}
      customPromptText={s.customPromptText}
      customReferenceY={s.customReferenceY}
      customHasThinking={s.customHasThinking}
      customHasTools={s.customHasTools}
      mHorizon={s.mHorizon}
      setMHorizon={s.setMHorizon}
      budgetPercent={s.budgetPercent}
      setBudgetPercent={s.setBudgetPercent}
      intervention={s.intervention}
      metric={s.metric}
      normalization={s.normalization}
      temperature={s.temperature}
      sinkCount={s.sinkCount}
      onGoToIdeaTab={s.goToPlaygroundSim}
      onGoToArchitecture={s.goToArchitectureSim}
      datasetList={s.datasetList}
      onOpenDatasetManager={s.openDatasetManager}
    />
  );
}

export function StudioArchitectureView() {
  const s = useStudio();
  const retainedTokenIndices = useMemo(() => {
    const simulation = runFutureKlSimulation(
      s.activePrompt,
      s.intervention,
      s.metric,
      s.normalization,
      s.mHorizon,
      s.budgetPercent,
      s.sinkCount,
      s.activeModel,
      s.temperature,
    );
    const set = new Set<number>();
    simulation.tokens.forEach((token) => {
      if (token.isRetainedByMethod.idea6_oracle) set.add(token.id);
    });
    return set;
  }, [s.activePrompt, s.intervention, s.metric, s.normalization, s.mHorizon, s.budgetPercent, s.sinkCount, s.activeModel, s.temperature]);
  return (
    <KVCacheArchitectureInspector
      lang={s.lang}
      accessibility={s.accessibility}
      activeModel={s.activeModel}
      activePrompt={s.activePrompt}
      retainedTokenIndices={retainedTokenIndices}
      budgetPercent={s.budgetPercent}
      onOpenModelManager={s.openModelManager}
      hasThinking={s.customHasThinking}
      setHasThinking={s.setCustomHasThinking}
      hasTools={s.customHasTools}
      setHasTools={s.setCustomHasTools}
    />
  );
}

export function StudioFindingsView() {
  const s = useStudio();
  return <FindingsTab lang={s.lang} />;
}

export function GenerationPage() {
  const s = useStudio();
  return (
    <GenerationImpactTab
      lang={s.lang}
      accessibility={s.accessibility}
      activeModel={s.activeModel}
      activePrompt={s.activePrompt}
      budgetPercent={s.budgetPercent}
      setBudgetPercent={s.setBudgetPercent}
      mHorizon={s.mHorizon}
      setMHorizon={s.setMHorizon}
      temperature={s.temperature}
      setTemperature={s.setTemperature}
      sinkCount={s.sinkCount}
      setSinkCount={s.setSinkCount}
      datasetList={s.datasetList}
      selectedDatasetId={s.selectedDatasetId}
      setSelectedDatasetId={s.setSelectedDatasetId}
      onOpenModelManager={s.openModelManager}
      onOpenDatasetManager={s.openDatasetManager}
    />
  );
}

export function StressPage() {
  const s = useStudio();
  return (
    <StressTestingTab
      lang={s.lang}
      accessibility={s.accessibility}
      activeModel={s.activeModel}
      activePrompt={s.activePrompt}
      budgetPercent={s.budgetPercent}
      mHorizon={s.mHorizon}
      onOpenModelManager={s.openModelManager}
      onOpenDatasetManager={s.openDatasetManager}
    />
  );
}

export function InsightsPage() {
  const s = useStudio();
  return <DeepInsightsTab lang={s.lang} />;
}

export function ImozuruPage() {
  const s = useStudio();
  return <ImozuruDeepResearchTab lang={s.lang} accessibility={s.accessibility} />;
}

export function ProposalPage() {
  const s = useStudio();
  return <ProposalStudioTab lang={s.lang} />;
}
