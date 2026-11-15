import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ConfirmDialog, ProgressBar, StatusBadge } from "./ui";

describe("StatusBadge", () => {
  it.each([
    ["ready", "ok"],
    ["succeeded", "ok"],
    ["review", "warn"],
    ["queued", "busy"],
    ["failed", "bad"],
    ["draft", "neutral"],
  ])("maps %s to the %s tone", (status, tone) => {
    const { container } = render(<StatusBadge status={status} />);
    expect(container.querySelector(".badge")).toHaveAttribute("data-tone", tone);
  });

  it("accepts a human label without changing the tone", () => {
    render(<StatusBadge status="ocr" tone="warn" label="OCR 82%" />);
    const badge = screen.getByText("OCR 82%");
    expect(badge).toHaveAttribute("data-tone", "warn");
  });
});

describe("ProgressBar", () => {
  it("exposes a clamped percentage to assistive tech", () => {
    const { rerender } = render(<ProgressBar value={0.42} label="Coverage" stage="42%" />);
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "42");
    expect(screen.getByText("42%")).toBeInTheDocument();

    rerender(<ProgressBar value={4} label="Coverage" />);
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "100");

    rerender(<ProgressBar value={-1} label="Coverage" />);
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "0");
  });
});

describe("ConfirmDialog", () => {
  it("renders nothing when closed", () => {
    const { container } = render(
      <ConfirmDialog open={false} title="Delete" onConfirm={vi.fn()} onCancel={vi.fn()} />,
    );
    expect(container).toBeEmptyDOMElement();
  });

  it("wires confirm and cancel actions", async () => {
    const onConfirm = vi.fn();
    const onCancel = vi.fn();
    const user = userEvent.setup();
    render(
      <ConfirmDialog
        open
        title="Delete profile"
        description="This cannot be undone."
        confirmLabel="Delete"
        danger
        onConfirm={onConfirm}
        onCancel={onCancel}
      />,
    );

    expect(screen.getByRole("dialog", { name: "Delete profile" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(onCancel).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: "Delete" }));
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });
});
