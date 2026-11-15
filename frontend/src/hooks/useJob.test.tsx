import { renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { api } from "../services/api";
import type { Job } from "../types/api";
import { useJob } from "./useJob";

function job(overrides: Partial<Job> = {}): Job {
  return {
    id: "job_1",
    kind: "build",
    status: "running",
    progress: 0.4,
    stage: "Learning",
    error: null,
    result: null,
    profile_id: "prf_1",
    document_id: null,
    created_at: null,
    started_at: null,
    finished_at: null,
    ...overrides,
  };
}

describe("useJob", () => {
  it("polls until the job reaches a terminal state and reports it once", async () => {
    const getJob = vi
      .spyOn(api, "getJob")
      .mockResolvedValueOnce(job({ progress: 0.2 }))
      .mockResolvedValueOnce(job({ status: "succeeded", progress: 1, stage: "Completed" }));

    const onFinished = vi.fn();
    const { result } = renderHook(() =>
      useJob("job_1", { onFinished, intervalMs: 5 }),
    );

    await waitFor(() => expect(result.current.job?.status).toBe("succeeded"));
    expect(onFinished).toHaveBeenCalledTimes(1);
    expect(onFinished.mock.calls[0][0]).toMatchObject({ status: "succeeded" });
    expect(result.current.polling).toBe(false);
    expect(getJob).toHaveBeenCalledTimes(2);
  });

  it("stops polling and surfaces a readable error when the server is unreachable", async () => {
    vi.spyOn(api, "getJob").mockRejectedValue(new Error("offline"));

    const { result } = renderHook(() => useJob("job_2", { intervalMs: 5 }));

    await waitFor(() => expect(result.current.error).not.toBeNull());
    expect(result.current.polling).toBe(false);
    expect(result.current.error).toContain("Lost contact");
  });

  it("does nothing without a job id", () => {
    const getJob = vi.spyOn(api, "getJob");
    const { result } = renderHook(() => useJob(null));

    expect(result.current.job).toBeNull();
    expect(getJob).not.toHaveBeenCalled();
  });
});
