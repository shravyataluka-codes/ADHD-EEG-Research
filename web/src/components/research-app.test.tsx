import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ResearchApp } from "@/components/research-app";

vi.mock("@/components/persistent-workspace", () => ({
  PersistentWorkspace: ({ tab }: { tab: string }) => <div data-testid="workspace">{tab}</div>,
}));
vi.mock("@/components/site-header", () => ({ SiteHeader: () => <header>Drishti Detect</header> }));

describe("ResearchApp navigation", () => {
  it("keeps the Research Guide in permanent navigation without view switching", () => {
    render(<ResearchApp />);

    expect(screen.queryByRole("button", { name: "Quick analysis" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Explainability" })).not.toBeInTheDocument();
    expect(screen.queryByText(/Beginner View|Research View/)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Research Guide" })).toBeInTheDocument();
    expect(screen.getByTestId("workspace")).toHaveTextContent("Overview");
  });
});
