/**
 * Typed client for the local InkClone API.
 *
 * All requests are same-origin: Vite proxies `/api` in development and the
 * FastAPI process serves the built bundle in production.
 */

import type {
  AppSettings,
  GeneratedDocument,
  Health,
  Job,
  PageDetail,
  ProfileDetail,
  ProfileSummary,
  SettingsPayload,
} from "../types/api";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: Record<string, unknown>;

  constructor(
    message: string,
    status: number,
    code = "request_failed",
    details: Record<string, unknown> = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

type RequestInitLite = Omit<RequestInit, "body"> & { body?: BodyInit | object | null };

async function request<T>(path: string, init: RequestInitLite = {}): Promise<T> {
  const { body, headers, ...rest } = init;
  const isForm = typeof FormData !== "undefined" && body instanceof FormData;
  const payload: BodyInit | undefined =
    body === undefined || body === null
      ? undefined
      : isForm
        ? (body as FormData)
        : JSON.stringify(body);

  let response: Response;
  try {
    response = await fetch(path, {
      ...rest,
      body: payload,
      headers: {
        Accept: "application/json",
        ...(payload && !isForm ? { "Content-Type": "application/json" } : {}),
        ...(headers as Record<string, string> | undefined),
      },
    });
  } catch {
    throw new ApiError(
      "Could not reach the local InkClone server. Make sure the backend is running.",
      0,
      "network_error",
    );
  }

  if (response.status === 204) {
    return undefined as T;
  }

  const contentType = response.headers.get("content-type") ?? "";
  const isJson = contentType.includes("application/json");
  const parsed: unknown = isJson ? await response.json().catch(() => null) : null;

  if (!response.ok) {
    const envelope = parsed as
      | { error?: { code?: string; message?: string; details?: Record<string, unknown> } }
      | null;
    throw new ApiError(
      envelope?.error?.message ?? `Request failed with status ${response.status}.`,
      response.status,
      envelope?.error?.code ?? "request_failed",
      envelope?.error?.details ?? {},
    );
  }

  return parsed as T;
}

export const api = {
  health: () => request<Health>("/api/health"),

  listProfiles: () => request<{ profiles: ProfileSummary[] }>("/api/profiles"),

  getProfile: (profileId: string) =>
    request<ProfileDetail>(`/api/profiles/${encodeURIComponent(profileId)}`),

  createProfile: (name: string) =>
    request<ProfileDetail>("/api/profiles", { method: "POST", body: { name } }),

  renameProfile: (profileId: string, name: string) =>
    request<ProfileDetail>(`/api/profiles/${encodeURIComponent(profileId)}`, {
      method: "PATCH",
      body: { name },
    }),

  deleteProfile: (profileId: string) =>
    request<void>(`/api/profiles/${encodeURIComponent(profileId)}`, { method: "DELETE" }),

  uploadDocuments: (profileId: string, files: File[]) => {
    const form = new FormData();
    for (const file of files) {
      form.append("files", file, file.name);
    }
    return request<{ documents: Array<{ id: string; original_filename: string }> }>(
      `/api/profiles/${encodeURIComponent(profileId)}/documents`,
      { method: "POST", body: form },
    );
  },

  deleteReferenceDocument: (profileId: string, documentId: string) =>
    request<void>(
      `/api/profiles/${encodeURIComponent(profileId)}/documents/${encodeURIComponent(documentId)}`,
      { method: "DELETE" },
    ),

  processProfile: (profileId: string, documentIds?: string[]) =>
    request<{ job: Job; profile: ProfileSummary }>(
      `/api/profiles/${encodeURIComponent(profileId)}/process`,
      {
        method: "POST",
        body: { document_ids: documentIds ?? null },
      },
    ),

  buildProfile: (profileId: string) =>
    request<{ job: Job; profile: ProfileSummary }>(
      `/api/profiles/${encodeURIComponent(profileId)}/build`,
      { method: "POST" },
    ),

  getPage: (profileId: string, pageId: string) =>
    request<PageDetail>(
      `/api/profiles/${encodeURIComponent(profileId)}/pages/${encodeURIComponent(pageId)}`,
    ),

  updatePage: (
    profileId: string,
    pageId: string,
    payload: { include?: boolean; line_texts?: Record<string, string> },
  ) =>
    request<PageDetail>(
      `/api/profiles/${encodeURIComponent(profileId)}/pages/${encodeURIComponent(pageId)}`,
      { method: "PATCH", body: payload },
    ),

  getJob: (jobId: string) => request<Job>(`/api/jobs/${encodeURIComponent(jobId)}`),

  listJobs: (params: { active?: boolean; profile_id?: string; limit?: number } = {}) => {
    const search = new URLSearchParams();
    if (params.active) search.set("active", "true");
    if (params.profile_id) search.set("profile_id", params.profile_id);
    if (params.limit) search.set("limit", String(params.limit));
    const query = search.toString();
    return request<{ jobs: Job[] }>(`/api/jobs${query ? `?${query}` : ""}`);
  },

  createDocument: (payload: {
    profile_id: string;
    name: string;
    text: string;
    settings?: Record<string, unknown>;
  }) =>
    request<{ document: GeneratedDocument; job: Job }>("/api/documents", {
      method: "POST",
      body: payload,
    }),

  listDocuments: () =>
    request<{ documents: GeneratedDocument[] }>("/api/documents"),

  getDocument: (documentId: string) =>
    request<GeneratedDocument>(`/api/documents/${encodeURIComponent(documentId)}`),

  deleteDocument: (documentId: string) =>
    request<void>(`/api/documents/${encodeURIComponent(documentId)}`, { method: "DELETE" }),

  getSettings: () => request<SettingsPayload>("/api/settings"),

  updateSettings: (values: Partial<AppSettings>) =>
    request<SettingsPayload>("/api/settings", { method: "PATCH", body: values }),

  clearGeneratedDocuments: () =>
    request<{ deleted: number }>("/api/settings/generated-documents", {
      method: "DELETE",
    }),

  purgeAllData: () =>
    request<{ deleted: boolean; message: string }>("/api/settings/all-data?confirm=DELETE", {
      method: "DELETE",
    }),
};

export function assetUrl(path: string | null | undefined): string | undefined {
  return path ?? undefined;
}
