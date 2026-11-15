import { useCallback, useEffect, useRef, useState } from "react";

import { api, ApiError } from "../services/api";
import type { Job } from "../types/api";

const TERMINAL: Job["status"][] = ["succeeded", "failed", "cancelled"];

interface UseJobOptions {
  /** Called once when the job reaches a terminal state. */
  onFinished?: (job: Job) => void;
  intervalMs?: number;
}

interface UseJobResult {
  job: Job | null;
  error: string | null;
  polling: boolean;
}

/**
 * Poll a background job until it finishes.
 *
 * Polling is a chained timeout rather than an interval so a slow local machine
 * never stacks overlapping requests, and every effect run is cancelled on
 * unmount or when a different job id is supplied.
 */
export function useJob(jobId: string | null, options: UseJobOptions = {}): UseJobResult {
  const { intervalMs = 700 } = options;
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [polling, setPolling] = useState(false);
  const finishedRef = useRef(options.onFinished);
  finishedRef.current = options.onFinished;
  const handledRef = useRef<string | null>(null);

  useEffect(() => {
    if (!jobId) {
      setJob(null);
      setPolling(false);
      setError(null);
      return;
    }

    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    setPolling(true);
    setError(null);

    const tick = async () => {
      try {
        const next = await api.getJob(jobId);
        if (cancelled) return;
        setJob(next);
        if (TERMINAL.includes(next.status)) {
          setPolling(false);
          if (handledRef.current !== next.id) {
            handledRef.current = next.id;
            finishedRef.current?.(next);
          }
          return;
        }
      } catch (caught) {
        if (cancelled) return;
        setError(
          caught instanceof ApiError
            ? caught.message
            : "Lost contact with the local server while checking job progress.",
        );
        setPolling(false);
        return;
      }
      timer = setTimeout(tick, intervalMs);
    };

    void tick();

    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [jobId, intervalMs]);

  return { job, error, polling };
}

interface AsyncState<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
}

/** Minimal data-loading hook with an explicit reload function. */
export function useAsync<T>(loader: () => Promise<T>, deps: unknown[] = []) {
  const [state, setState] = useState<AsyncState<T>>({
    data: null,
    error: null,
    loading: true,
  });
  const loaderRef = useRef(loader);
  loaderRef.current = loader;
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setState((current) => ({ ...current, loading: true, error: null }));
    loaderRef
      .current()
      .then((data) => {
        if (!cancelled) setState({ data, error: null, loading: false });
      })
      .catch((caught: unknown) => {
        if (cancelled) return;
        setState((current) => ({
          data: current.data,
          loading: false,
          error:
            caught instanceof ApiError
              ? caught.message
              : "Something went wrong while loading local data.",
        }));
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, nonce]);

  const reload = useCallback(() => setNonce((value) => value + 1), []);

  return { ...state, reload };
}
