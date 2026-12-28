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
  const activeRef = useRef(true);

  const cleanup = useCallback(() => {
    if (esRef.current) {
      esRef.current.close();
      esRef.current = null;
    }
    if (pollRef.current !== null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  useEffect(() => {
    activeRef.current = true;
    return () => {
      activeRef.current = false;
      cleanup();
    };
  }, [cleanup]);

  const applyDetail = useCallback((detail: JobDetail) => {
    if (!activeRef.current) return;
    setJob(detail);
  }, []);

  const startPolling = useCallback(
    (id: string) => {
      if (pollRef.current !== null) return;
      const tick = async () => {
        try {
          const detail = await api.getRun(id);
          applyDetail(detail);
          if (['done', 'error', 'cancelled'].includes(detail.status)) {
            if (pollRef.current !== null) {
              window.clearInterval(pollRef.current);
              pollRef.current = null;
            }
          }
        } catch (err) {
          setError(err instanceof Error ? err.message : 'polling failed');
        }
      };
      pollRef.current = window.setInterval(() => void tick(), 700);
      void tick();
    },
    [applyDetail],
  );

  const start = useCallback(
    async (req: RunRequest): Promise<RunResult | null> => {
      cleanup();
      setError(null);
      setCreating(true);
      try {
        const created = await api.createRun(req);
        if (created.reused) {
          const full = await api.getRun(created.id);
          const detail = { ...full, reused: true };
          applyDetail(detail);
          return detail.result;
        }
        setJob({ ...placeholderJob(created.id, req.task), reused: false });
        const es = new EventSource(api.eventsUrl(created.id));
        esRef.current = es;
        es.addEventListener('progress', (ev) => {
          try {
            const data = JSON.parse((ev as MessageEvent).data) as Partial<JobDetail>;
            setJob((prev) => (prev ? { ...prev, ...data } : prev));
          } catch {
            /* ignore malformed event */
          }
        });
        es.addEventListener('final', () => {
          es.close();
          esRef.current = null;
          void api
            .getRun(created.id)
            .then((full) => applyDetail(full))
            .catch(() => startPolling(created.id));
        });
        es.onerror = () => {
          // EventSource may fail behind proxies; fall back to polling.
          es.close();
          esRef.current = null;
          startPolling(created.id);
        };
        return null;
      } catch (err) {
        setError(err instanceof Error ? err.message : 'failed to start run');
        return null;
      } finally {
        setCreating(false);
      }
    },
    [applyDetail, cleanup, startPolling],
  );

  const cancel = useCallback(async () => {
    if (!job) return;
    try {
      await api.cancelRun(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'cancel failed');
    }
  }, [job]);

  const loadExisting = useCallback(
    (detail: JobDetail) => {
      cleanup();
      setError(null);
      applyDetail(detail);
    },
    [applyDetail, cleanup],
  );

  const clear = useCallback(() => {
    cleanup();
    setJob(null);
    setError(null);
  }, [cleanup]);

  return { job, error, creating, start, cancel, loadExisting, clear };
}
