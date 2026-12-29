import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../lib/api';
import type { JobDetail, RunRequest, RunResult } from '../types';

function placeholderJob(id: string, task: string): JobDetail {
  return {
    id,
    task,
    status: 'queued',
    progress: 0,
    stage: 'queued',
    created_at: Date.now() / 1000,
    started_at: null,
    finished_at: null,
    error: null,
    model_id: null,
    prompt_preview: null,
    prompt_kind: null,
    config: {},
    runtime_s: null,
    result_available: false,
    result: null,
  };
}

export function useRunJob() {
  const [job, setJob] = useState<JobDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  const esRef = useRef<EventSource | null>(null);
  const pollRef = useRef<number | null>(null);
  const generation = useRef(0);

  const cleanup = useCallback(() => {
    generation.current++;
    if (esRef.current) {
      esRef.current.close();
      esRef.current = null;
    }
    if (pollRef.current !== null) {
      window.clearTimeout(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  useEffect(() => cleanup, [cleanup]);

  const startPolling = useCallback(
    (id: string, version: number) => {
      const tick = async () => {
        if (generation.current !== version) return;
        try {
          const detail = await api.getRun(id);
          if (generation.current !== version) return;
          setJob(detail);
          setError(null);
          if (['done', 'error', 'cancelled'].includes(detail.status)) return;
        } catch (err) {
          if (generation.current !== version) return;
          setError(err instanceof Error ? err.message : 'polling failed');
        }
        pollRef.current = window.setTimeout(tick, 1000);
      };
      void tick();
    },
    [],
  );

  const start = useCallback(
    async (req: RunRequest): Promise<RunResult | null> => {
      cleanup();
      const version = generation.current;
      setError(null);
      setCreating(true);
      try {
        const created = await api.createRun(req);
        if (generation.current !== version) return null;
        if (created.reused) {
          const full = await api.getRun(created.id);
          if (generation.current !== version) return null;
          const detail = { ...full, reused: true };
          setJob(detail);
          return detail.result;
        }
        setJob({ ...placeholderJob(created.id, req.task), reused: false });
        const es = new EventSource(api.eventsUrl(created.id));
        esRef.current = es;
        es.addEventListener('progress', (ev) => {
          if (esRef.current !== es) return;
          try {
            const data = JSON.parse((ev as MessageEvent).data) as Partial<JobDetail>;
            setJob((prev) => (prev ? { ...prev, ...data } : prev));
          } catch {
            /* ignore malformed event */
          }
        });
        const fetchDetail = () => {
          if (esRef.current !== es) return;
          es.close();
          esRef.current = null;
          startPolling(created.id, version);
        };
        es.addEventListener('final', fetchDetail);
        es.onerror = fetchDetail;
        return null;
      } catch (err) {
        if (generation.current !== version) return null;
        setError(err instanceof Error ? err.message : 'failed to start run');
        return null;
      } finally {
        if (generation.current === version) setCreating(false);
      }
    },
    [cleanup, startPolling],
  );

  const cancel = useCallback(async () => {
    if (!job) return;
    const version = generation.current;
    try {
      await api.cancelRun(job.id);
    } catch (err) {
      if (generation.current !== version) return;
      setError(err instanceof Error ? err.message : 'cancel failed');
    }
  }, [job]);

  const loadExisting = useCallback(
    (detail: JobDetail) => {
      cleanup();
      setError(null);
      setCreating(false);
      setJob(detail);
    },
    [cleanup],
  );

  const clear = useCallback(() => {
    cleanup();
    setCreating(false);
    setJob(null);
    setError(null);
  }, [cleanup]);

  return { job, error, creating, start, cancel, loadExisting, clear };
}
