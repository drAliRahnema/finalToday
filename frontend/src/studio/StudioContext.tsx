import { Suspense, createContext, lazy, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import type { Dispatch, ReactNode, SetStateAction } from 'react';
import { useApp } from '../context/AppContext';
import type { TabId } from '../types';
import { BENCHMARK_DATASETS } from './data/datasets';
import { DEFAULT_HF_MODELS } from './data/hfModels';
import type {
  AccessibilitySettings,
  DivergenceMetric,
  HFModelConfig,
  InterventionScheme,
  NormalizationMethod,
  PromptSample,
} from './types';

export type StudioViewTab = 'playground' | 'benchmark' | 'architecture' | 'findings';
export type StudioViewMode = 'real' | 'studio';

const DEFAULT_VIEW_MODES: Record<StudioViewTab, StudioViewMode> = {
  playground: 'real',
  benchmark: 'real',
  architecture: 'real',
  findings: 'real',
};

const VIEW_MODES_KEY = 'fk_studio_view_modes';
const DATASETS_KEY = 'futurekl_datasets';

const HFModelManagerModal = lazy(() => import('./components/HFModelManagerModal').then((m) => ({ default: m.HFModelManagerModal })));
const HFDatasetManagerModal = lazy(() => import('./components/HFDatasetManagerModal').then((m) => ({ default: m.HFDatasetManagerModal })));
const GlobalGlossaryModal = lazy(() => import('./components/GlobalGlossaryModal').then((m) => ({ default: m.GlobalGlossaryModal })));

interface StudioContextValue {
  lang: 'fa' | 'en';
  accessibility: AccessibilitySettings;
  modelsList: HFModelConfig[];
  setModelsList: Dispatch<SetStateAction<HFModelConfig[]>>;
  activeModel: HFModelConfig;
  setActiveModel: (model: HFModelConfig) => void;
  datasetList: PromptSample[];
  setDatasetList: Dispatch<SetStateAction<PromptSample[]>>;
  selectedDatasetId: string;
  setSelectedDatasetId: (id: string) => void;
  isCustom: boolean;
  setIsCustom: (v: boolean) => void;
  customPromptText: string;
  setCustomPromptText: (t: string) => void;
  customReferenceY: string;
  setCustomReferenceY: (t: string) => void;
  customHasThinking: boolean;
  setCustomHasThinking: (v: boolean) => void;
  customHasTools: boolean;
  setCustomHasTools: (v: boolean) => void;
  activePrompt: PromptSample;
  mHorizon: number;
  setMHorizon: (m: number) => void;
  budgetPercent: number;
  setBudgetPercent: (b: number) => void;
  intervention: InterventionScheme;
  setIntervention: (i: InterventionScheme) => void;
  metric: DivergenceMetric;
  setMetric: (m: DivergenceMetric) => void;
  normalization: NormalizationMethod;
  setNormalization: (n: NormalizationMethod) => void;
  temperature: number;
  setTemperature: (t: number) => void;
  sinkCount: number;
  setSinkCount: (s: number) => void;
  viewModes: Record<StudioViewTab, StudioViewMode>;
  setViewMode: (tab: StudioViewTab, mode: StudioViewMode) => void;
  openModelManager: () => void;
  openDatasetManager: () => void;
  openGlossary: () => void;
  goToBenchmarkSim: () => void;
  goToArchitectureSim: () => void;
  goToGeneration: () => void;
  goToPlaygroundSim: () => void;
}

const StudioContext = createContext<StudioContextValue | null>(null);

function readStoredDatasets(): PromptSample[] {
  try {
    const saved = localStorage.getItem(DATASETS_KEY);
    if (saved) {
      const parsed: unknown = JSON.parse(saved);
      if (Array.isArray(parsed) && parsed.length > 0) return parsed as PromptSample[];
    }
  } catch {
    /* ignore */
  }
  return BENCHMARK_DATASETS;
}

function readStoredViewModes(): Record<StudioViewTab, StudioViewMode> {
  try {
    const saved = localStorage.getItem(VIEW_MODES_KEY);
    if (saved) {
      const parsed = JSON.parse(saved) as Partial<Record<StudioViewTab, StudioViewMode>>;
      return {
        playground: parsed.playground === 'studio' ? 'studio' : 'real',
        benchmark: parsed.benchmark === 'studio' ? 'studio' : 'real',
        architecture: parsed.architecture === 'studio' ? 'studio' : 'real',
        findings: parsed.findings === 'studio' ? 'studio' : 'real',
      };
    }
  } catch {
    /* ignore */
  }
  return DEFAULT_VIEW_MODES;
}

export function StudioProvider({
  children,
  onNavigate,
}: {
  children: ReactNode;
  onNavigate: (tab: TabId) => void;
}) {
  const { lang, a11y } = useApp();

  const [modelsList, setModelsList] = useState<HFModelConfig[]>(DEFAULT_HF_MODELS);
  const [activeModel, setActiveModelState] = useState<HFModelConfig>(DEFAULT_HF_MODELS[0]);
  const [datasetList, setDatasetList] = useState<PromptSample[]>(readStoredDatasets);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('math_thinking_chain');
  const [isCustom, setIsCustom] = useState<boolean>(false);
  const [customPromptText, setCustomPromptText] = useState<string>('');
  const [customReferenceY, setCustomReferenceY] = useState<string>('');
  const [customHasThinking, setCustomHasThinking] = useState<boolean>(true);
  const [customHasTools, setCustomHasTools] = useState<boolean>(false);
  const [mHorizon, setMHorizon] = useState<number>(100);
  const [budgetPercent, setBudgetPercent] = useState<number>(20);
  const [intervention, setIntervention] = useState<InterventionScheme>('evict');
  const [metric, setMetric] = useState<DivergenceMetric>('kl');
  const [normalization, setNormalization] = useState<NormalizationMethod>('max');
  const [temperature, setTemperature] = useState<number>(1.0);
  const [sinkCount, setSinkCount] = useState<number>(4);
  const [viewModes, setViewModes] = useState<Record<StudioViewTab, StudioViewMode>>(readStoredViewModes);
  const [showModelManager, setShowModelManager] = useState(false);
  const [showDatasetManager, setShowDatasetManager] = useState(false);
  const [showGlossary, setShowGlossary] = useState(false);

  const accessibility = useMemo<AccessibilitySettings>(
    () => ({
      mode: a11y.palette === 'monochrome' ? 'high_contrast' : a11y.palette,
      showSymbols: a11y.symbols,
      highContrastBorders: a11y.highContrast,
      simulationFilter: a11y.simulationFilter,
    }),
    [a11y],
  );

  useEffect(() => {
    try {
      localStorage.setItem(DATASETS_KEY, JSON.stringify(datasetList));
    } catch {
      /* ignore */
    }
  }, [datasetList]);

  useEffect(() => {
    try {
      localStorage.setItem(VIEW_MODES_KEY, JSON.stringify(viewModes));
    } catch {
      /* ignore */
    }
  }, [viewModes]);

  const setActiveModel = useCallback((model: HFModelConfig) => {
    setActiveModelState(model);
  }, []);

  const setViewMode = useCallback((tab: StudioViewTab, mode: StudioViewMode) => {
    setViewModes((prev) => (prev[tab] === mode ? prev : { ...prev, [tab]: mode }));
  }, []);

  const activePrompt: PromptSample = useMemo(() => {
    if (isCustom && customPromptText.trim()) {
      const isPersian = /[\u0600-\u06FF]/.test(customPromptText);
      return {
        id: 'custom_input',
        title: 'Custom Prompt',
        titleFa: 'Prompt سفارشی شما',
        category: 'custom',
        language: isPersian ? 'fa' : 'en',
        lengthType: customPromptText.length > 500 ? 'long' : customPromptText.length > 150 ? 'medium' : 'short',
        approxTokenCount: Math.round(customPromptText.split(/\s+/).length * (isPersian ? 1.8 : 1.2)),
        prompt: customPromptText,
        fixedContinuation:
          customReferenceY.trim() ||
          (lang === 'fa' ? 'پاسخ مرجع برای محاسبه Future-KL.' : 'Reference continuation for Future-KL.'),
        evidenceIndices: [0, 1, 2],
        needle: lang === 'fa' ? 'مهم' : 'key',
        hasThinking: customHasThinking,
        hasTools: customHasTools,
        description: 'Custom interactive input',
      };
    }
    const found = datasetList.find((p) => p.id === selectedDatasetId) || datasetList[0] || BENCHMARK_DATASETS[0];
    return {
      ...found,
      hasThinking: customHasThinking,
      hasTools: customHasTools,
    };
  }, [
    datasetList,
    selectedDatasetId,
    isCustom,
    customPromptText,
    customReferenceY,
    customHasThinking,
    customHasTools,
    lang,
  ]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      setShowModelManager(false);
      setShowDatasetManager(false);
      setShowGlossary(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const goToBenchmarkSim = useCallback(() => {
    setViewMode('benchmark', 'studio');
    onNavigate('benchmark');
  }, [onNavigate, setViewMode]);

  const goToArchitectureSim = useCallback(() => {
    setViewMode('architecture', 'studio');
    onNavigate('architecture');
  }, [onNavigate, setViewMode]);

  const goToGeneration = useCallback(() => {
    onNavigate('generation');
  }, [onNavigate]);

  const goToPlaygroundSim = useCallback(() => {
    setViewMode('playground', 'studio');
    onNavigate('playground');
  }, [onNavigate, setViewMode]);

  const openModelManager = useCallback(() => setShowModelManager(true), []);
  const openDatasetManager = useCallback(() => setShowDatasetManager(true), []);
  const openGlossary = useCallback(() => setShowGlossary(true), []);

  const value = useMemo<StudioContextValue>(
    () => ({
      lang,
      accessibility,
      modelsList,
      setModelsList,
      activeModel,
      setActiveModel,
      datasetList,
      setDatasetList,
      selectedDatasetId,
      setSelectedDatasetId,
      isCustom,
      setIsCustom,
      customPromptText,
      setCustomPromptText,
      customReferenceY,
      setCustomReferenceY,
      customHasThinking,
      setCustomHasThinking,
      customHasTools,
      setCustomHasTools,
      activePrompt,

      mHorizon,
      setMHorizon,
      budgetPercent,
      setBudgetPercent,
      intervention,
      setIntervention,
      metric,
      setMetric,
      normalization,
      setNormalization,
      temperature,
      setTemperature,
      sinkCount,
      setSinkCount,
      viewModes,
      setViewMode,
      openModelManager,
      openDatasetManager,
      openGlossary,
      goToBenchmarkSim,
      goToArchitectureSim,
      goToGeneration,
      goToPlaygroundSim,
    }),
    [
      lang,
      accessibility,
      modelsList,
      activeModel,
      setActiveModel,
      datasetList,
      selectedDatasetId,
      isCustom,
      customPromptText,
      customReferenceY,
      customHasThinking,
      customHasTools,
      activePrompt,
      mHorizon,
      budgetPercent,
      intervention,
      metric,
      normalization,
      temperature,
      sinkCount,
      viewModes,
      setViewMode,
      openModelManager,
      openDatasetManager,
      openGlossary,
      goToBenchmarkSim,
      goToArchitectureSim,
      goToGeneration,
      goToPlaygroundSim,
    ],
  );

  return (
    <StudioContext.Provider value={value}>
      {children}
      <Suspense fallback={null}>
        {showModelManager && (
          <HFModelManagerModal
            isOpen={showModelManager}
            onClose={() => setShowModelManager(false)}
            activeModel={activeModel}
            onSelectModel={(model) => {
              setActiveModel(model);
              setShowModelManager(false);
            }}
            modelsList={modelsList}
            setModelsList={setModelsList}
            lang={lang}
          />
        )}
        {showDatasetManager && (
          <HFDatasetManagerModal
            isOpen={showDatasetManager}
            onClose={() => setShowDatasetManager(false)}
            datasetList={datasetList}
            setDatasetList={setDatasetList}
            selectedDatasetId={selectedDatasetId}
            onSelectDataset={(id) => {
              setSelectedDatasetId(id);
              setIsCustom(false);
            }}
            lang={lang}
          />
        )}
        {showGlossary && (
          <GlobalGlossaryModal
            isOpen={showGlossary}
            onClose={() => setShowGlossary(false)}
            lang={lang}
          />
        )}
      </Suspense>
    </StudioContext.Provider>
  );
}

export function useStudio(): StudioContextValue {
  const ctx = useContext(StudioContext);
  if (!ctx) throw new Error('useStudio must be used inside StudioProvider');
  return ctx;
}
