import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { translate } from '../i18n';
import { DEFAULT_A11Y, PALETTES } from '../lib/a11y';
import { api } from '../lib/api';
import type { Palette } from '../lib/a11y';
import type { A11ySettings, HealthInfo, Lang, ModelInfo } from '../types';

export interface ToastItem {
  id: number;
  kind: 'info' | 'success' | 'error';
  message: string;
}

interface AppContextValue {
  lang: Lang;
  setLang: (lang: Lang) => void;
  t: (key: string) => string;
  dir: 'rtl' | 'ltr';
  a11y: A11ySettings;
  setA11y: (settings: A11ySettings) => void;
  palette: Palette;
  models: ModelInfo[];
  modelsLoading: boolean;
  modelsError: string | null;
  refreshModels: () => Promise<void>;
  health: HealthInfo | null;
  healthError: boolean;
  activeModelId: string;
  setActiveModelId: (id: string) => void;
  toasts: ToastItem[];
  pushToast: (kind: ToastItem['kind'], message: string) => void;
  dismissToast: (id: number) => void;
}

const AppContext = createContext<AppContextValue | null>(null);

function readStored<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return { ...fallback, ...(JSON.parse(raw) as object) } as T;
  } catch {
    return fallback;
  }
}

let toastSeq = 1;

export function AppProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(() => {
    try {
      const saved = localStorage.getItem('fk_lang');
      return saved === 'en' ? 'en' : 'fa';
    } catch {
      return 'fa';
    }
  });
  const [a11y, setA11yState] = useState<A11ySettings>(() => readStored<A11ySettings>('fk_a11y', DEFAULT_A11Y));
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [activeModelId, setActiveModelIdState] = useState<string>(() => {
    try {
      return localStorage.getItem('fk_model') || 'Qwen/Qwen3-0.6B';
    } catch {
      return 'Qwen/Qwen3-0.6B';
    }
  });
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const t = useCallback((key: string) => translate(lang, key), [lang]);
  const dir = lang === 'fa' ? 'rtl' : 'ltr';
  const palette = PALETTES[a11y.palette];

  useEffect(() => {
    document.documentElement.lang = lang;
    document.documentElement.dir = dir;
  }, [lang, dir]);

  useEffect(() => {
    document.documentElement.dataset.contrast = a11y.highContrast ? 'high' : 'normal';
    document.documentElement.dataset.reducedMotion = a11y.reducedMotion ? 'true' : 'false';
    document.documentElement.dataset.palette = a11y.palette;
  }, [a11y]);

  const setLang = useCallback((next: Lang) => {
    setLangState(next);
    try {
      localStorage.setItem('fk_lang', next);
    } catch {
      /* ignore */
    }
  }, []);

  const setA11y = useCallback((next: A11ySettings) => {
    setA11yState(next);
    try {
      localStorage.setItem('fk_a11y', JSON.stringify(next));
    } catch {
      /* ignore */
    }
  }, []);

  const setActiveModelId = useCallback((id: string) => {
    setActiveModelIdState(id);
    try {
      localStorage.setItem('fk_model', id);
    } catch {
      /* ignore */
    }
  }, []);

  const refreshModels = useCallback(async () => {
    setModelsLoading(true);
    try {
      const list = await api.models();
      setModels(list);
      setModelsError(null);
      setActiveModelIdState((prev) => {
        if (list.some((m) => m.id === prev)) return prev;
        const fallback = list.find((m) => m.cached)?.id || list[0]?.id || prev;
        return fallback;
      });
    } catch (err) {
      setModelsError(err instanceof Error ? err.message : 'failed to load models');
    } finally {
      setModelsLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshModels();
    let cancelled = false;
    const loadHealth = async () => {
      try {
        const h = await api.health();
        if (!cancelled) {
          setHealth(h);
          setHealthError(false);
        }
      } catch {
        if (!cancelled) setHealthError(true);
      }
    };
    void loadHealth();
    const timer = window.setInterval(loadHealth, 20000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [refreshModels]);

  const pushToast = useCallback((kind: ToastItem['kind'], message: string) => {
    const id = toastSeq++;
    setToasts((prev) => [...prev.slice(-3), { id, kind, message }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((x) => x.id !== id));
    }, 4500);
  }, []);

  const dismissToast = useCallback((id: number) => {
    setToasts((prev) => prev.filter((x) => x.id !== id));
  }, []);

  const value = useMemo<AppContextValue>(
    () => ({
      lang,
      setLang,
      t,
      dir,
      a11y,
      setA11y,
      palette,
      models,
      modelsLoading,
      modelsError,
      refreshModels,
      health,
      healthError,
      activeModelId,
      setActiveModelId,
      toasts,
      pushToast,
      dismissToast,
    }),
    [
      lang, setLang, t, dir, a11y, setA11y, palette, models, modelsLoading, modelsError,
      refreshModels, health, healthError, activeModelId, setActiveModelId, toasts, pushToast,
      dismissToast,
    ],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used inside AppProvider');
  return ctx;
}
