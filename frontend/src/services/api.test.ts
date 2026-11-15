import { afterEach, describe, expect, it, vi } from "vitest";

import { api, ApiError } from "./api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("api client", () => {
  it("parses a successful JSON response", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ status: "ok" }));
    vi.stubGlobal("fetch", fetchMock);

    const health = await api.health();

    expect(health.status).toBe("ok");
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/health",
      expect.objectContaining({ headers: expect.objectContaining({ Accept: "application/json" }) }),
    );
  });

  it("turns the error envelope into an ApiError", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        jsonResponse(
          {
            error: {
              code: "validation_error",
              message: "Some fields are invalid.",
              details: { fields: [{ loc: "name", message: "required" }] },
            },
          },
          422,
        ),
      ),
    );

    await expect(api.createProfile("")).rejects.toMatchObject({
      name: "ApiError",
      status: 422,
      code: "validation_error",
      message: "Some fields are invalid.",
    });
  });

  it("returns undefined for 204 responses", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 204 })));

    await expect(api.deleteProfile("prf_1")).resolves.toBeUndefined();
  });

  it("reports an unreachable server clearly", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("failed to fetch")));

    await expect(api.listProfiles()).rejects.toBeInstanceOf(ApiError);
    await expect(api.listProfiles()).rejects.toMatchObject({ code: "network_error", status: 0 });
  });

  it("uploads PDFs as multipart form data without a JSON content type", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ documents: [] }));
    vi.stubGlobal("fetch", fetchMock);
    const file = new File([new Uint8Array([1, 2, 3])], "scan.pdf", { type: "application/pdf" });

    await api.uploadDocuments("prf_1", [file]);

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(init.body).toBeInstanceOf(FormData);
    const headers = init.headers as Record<string, string>;
    expect(headers["Content-Type"]).toBeUndefined();
    expect(headers.Accept).toBe("application/json");
  });

  it("sends JSON bodies for POST requests", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ id: "prf_2" }, 201));
    vi.stubGlobal("fetch", fetchMock);

    await api.createProfile("Notes");

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual({ name: "Notes" });
    expect((init.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
  });
});
