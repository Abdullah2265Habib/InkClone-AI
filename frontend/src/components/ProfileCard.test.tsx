import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";

import type { ProfileSummary } from "../types/api";
import { ProfileCard } from "./ProfileCard";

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
  style: { ink_color: "#1f3a6e" },
  warnings: [],
  error: null,
  ocr_engine: "trocr",
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-02T00:00:00Z",
};

describe("ProfileCard", () => {
  it("shows coverage, sample counts and a link to write", () => {
    render(
      <MemoryRouter>
        <ProfileCard profile={profile} />
      </MemoryRouter>,
    );

    expect(screen.getByRole("heading", { name: "Lecture notes" })).toBeInTheDocument();
    expect(screen.getByText("58%")).toBeInTheDocument();
    expect(screen.getByText("446")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Write" })).toHaveAttribute(
      "href",
      "/generate?profile=prf_1",
    );
  });

  it("asks unfinished profiles to continue setup instead of writing", () => {
    render(
      <MemoryRouter>
        <ProfileCard profile={{ ...profile, status: "review", coverage_percent: 0 }} />
      </MemoryRouter>,
    );

    expect(screen.getByRole("link", { name: "Continue setup" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Write" })).not.toBeInTheDocument();
  });
});
