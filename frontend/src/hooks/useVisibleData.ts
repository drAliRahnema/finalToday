import { useCallback, useEffect, useState } from 'react';

/** Use a stable loader. Never overlap polls or apply a response after leaving the view. */
export function useVisibleData<T>(load: (signal: AbortSignal) => Promise<T>, interval?: number) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [revision, setRevision] = useState(0);
  const refresh = useCallback(() => setRevision(n => n + 1), []);

  useEffect(() => {
    let timer: number | undefined;
    let current: AbortController | undefined;
    const stop = () => {
      window.clearTimeout(timer);
      current?.abort();
    };
    const fetchData = async (silent = false) => {
      const controller = new AbortController();
      current = controller;
      if (!silent) setLoading(true);
      try {
        const next = await load(controller.signal);
        if (controller.signal.aborted) return;
        setData(next);
        setError(null);
      } catch (e) {
        if (!controller.signal.aborted) setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
          if (interval) timer = window.setTimeout(() => void fetchData(true), interval);
        }
      }
    };
    const sync = () => {
      stop();
      if (!document.hidden) void fetchData();
    };
    sync();
    document.addEventListener('visibilitychange', sync);
    return () => {
      stop();
      document.removeEventListener('visibilitychange', sync);
    };
  }, [load, interval, revision]);

  return { data, error, loading, refresh };
}