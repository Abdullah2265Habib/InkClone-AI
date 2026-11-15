import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";

import { api } from "../services/api";
import type { GeneratedDocument, Health, ProfileDetail, ProfileSummary } from "../types/api";
import { DashboardPage } from "./DashboardPage";

const health: Health = {
  status: "ok",
  version: "1.0.0",
  storage: { writable: true, total_bytes: 2048, free_bytes: 1024 * 1024 },
  ocr: { engine: "trocr", available: true, detail: "Runs locally." },
  limits: {
    max_upload_mb: 40,
    max_pages_per_document: 40,
    max_profile_pages: 120,
    max_documents_per_profile: 25,
    max_document_chars: 12000,
    max_document_pages: 30,
    render_dpi: 220,
    ocr_max_lines_per_job: 260,
    generation_timeout_seconds: 180,
  },
  disclosure: "Disclose synthetic documents when required.",
};

const profile: ProfileSummary = {
  id: "prf_1",
  name: "Lecture notes",
  status: "ready",
  model_status: "baseline",
  page_count: 4,
  sample_count: 523,
  char_sample_count: 446,
  word_sample_count: 77,
  coverage_percent: 58,
  style: null,
  warnings: [],
  error: null,
  ocr_engine: "trocr",
  created_at: null,
  updated_at: null,
};

const document: GeneratedDocument = {
  id: "gdoc_1",
  profile_id: "prf_1",
  profile_name: "Lecture notes",
  name: "Essay draft",
  status: "ready",
  page_count: 1,
  settings: {},
  seed: 1,
  warnings: [],
  stats: null,
  validation: null,
  error: null,
  created_at: null,
  updated_at: null,
  text_preview: "The quick brown fox…",
  preview_urls: ["/api/documents/gdoc_1/preview/1"],
  svg_url: "/api/documents/gdoc_1/svg",
  pdf_url: "/api/documents/gdoc_1/pdf",
  zip_url: null,
};

function mockOverview(overrides: Partial<{ profiles: ProfileSummary[]; documents: GeneratedDocument[] }> = {}) {
  vi.spyOn(api, "health").mockResolvedValue(health);
  vi.spyOn(api, "listProfiles").mockResolvedValue({
    profiles: overrides.profiles ?? [profile],
  });
  vi.spyOn(api, "listDocuments").mockResolvedValue({
    documents: overrides.documents ?? [document],
  });
  vi.spyOn(api, "listJobs").mockResolvedValue({ jobs: [] });
}

describe("DashboardPage", () => {
  it("summarises profiles, coverage and recent documents", async () => {
    mockOverview();
    render(
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>,
    );

    expect(await screen.findByRole("heading", { name: "Lecture notes" })).toBeInTheDocument();
    expect(screen.getAllByText("58%").length).toBeGreaterThan(0);
    expect(screen.getByRole("heading", { name: "Essay draft" })).toBeInTheDocument();
    expect(screen.getByText(/Handwriting OCR is available locally/i)).toBeInTheDocument();
  });

  it("creates a profile from the inline form", async () => {
    mockOverview({ profiles: [], documents: [] });
    const create = vi
      .spyOn(api, "createProfile")
      .mockResolvedValue(profile as unknown as ProfileDetail);
    const user = userEvent.setup();

    render(
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>,
    );

    await screen.findByText(/No handwriting profiles yet/i);
    await user.click(screen.getByRole("button", { name: "Create your first profile" }));
    await user.type(screen.getByLabelText("Profile name"), "Lecture notes");
    await user.click(screen.getByRole("button", { name: "Create profile" }));

    await waitFor(() => expect(create).toHaveBeenCalledWith("Lecture notes"));
  });

  it("explains how to start the backend when it is unreachable", async () => {
    vi.spyOn(api, "health").mockRejectedValue(new Error("down"));
    vi.spyOn(api, "listProfiles").mockRejectedValue(new Error("down"));
    vi.spyOn(api, "listDocuments").mockRejectedValue(new Error("down"));
    vi.spyOn(api, "listJobs").mockRejectedValue(new Error("down"));

    render(
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>,
    );

    expect(
      await screen.findByText(/Something went wrong while loading local data/i),
    ).toBeInTheDocument();
  });
});
