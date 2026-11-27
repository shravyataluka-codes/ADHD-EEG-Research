import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import Home from "./page";

const mocks = vi.hoisted(() => ({
  replace: vi.fn(),
  auth: { isAuthenticated: false, isLoading: false },
}));
vi.mock("next/navigation", () => ({ useRouter: () => ({ replace: mocks.replace }) }));
vi.mock("@/lib/auth-context", () => ({ useAuth: () => mocks.auth }));
vi.mock("@/components/research-app", () => ({ ResearchApp: () => <div>Protected workspace content</div> }));

describe("dashboard access guard", () => {
  it("redirects an unauthenticated visitor to login", async () => {
    mocks.replace.mockReset();
    mocks.auth.isAuthenticated = false;
    mocks.auth.isLoading = false;
    render(<Home />);
    expect(screen.getByRole("status")).toHaveTextContent("Redirecting to sign in");
    await waitFor(() => expect(mocks.replace).toHaveBeenCalledWith("/login"));
    expect(screen.queryByText("Protected workspace content")).not.toBeInTheDocument();
  });

  it("shows the dashboard only after identity verification", () => {
    mocks.auth.isAuthenticated = true;
    mocks.auth.isLoading = false;
    render(<Home />);
    expect(screen.getByText("Protected workspace content")).toBeInTheDocument();
  });
});
