import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import RegisterPage from "./page";

const mocks = vi.hoisted(() => ({ register: vi.fn(), replace: vi.fn() }));
vi.mock("@/lib/auth-context", () => ({
  useAuth: () => ({ register: mocks.register, isLoading: false, authError: null }),
}));
vi.mock("next/navigation", () => ({ useRouter: () => ({ replace: mocks.replace }) }));

describe("RegisterPage", () => {
  it("validates matching password fields before creating an account", async () => {
    mocks.register.mockReset();
    const user = userEvent.setup();
    render(<RegisterPage />);
    await user.type(screen.getByLabelText("Full name"), "Research User");
    await user.type(screen.getByLabelText("Email address"), "person@example.org");
    await user.type(screen.getByLabelText("Password"), "password1");
    await user.type(screen.getByLabelText("Confirm password"), "password2");
    await user.click(screen.getByRole("button", { name: "Create account" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The passwords do not match.");
    expect(mocks.register).not.toHaveBeenCalled();
  });

  it("creates an account and redirects", async () => {
    mocks.register.mockReset().mockResolvedValue(undefined);
    mocks.replace.mockReset();
    const user = userEvent.setup();
    render(<RegisterPage />);
    await user.type(screen.getByLabelText("Full name"), "Research User");
    await user.type(screen.getByLabelText("Email address"), "person@example.org");
    await user.type(screen.getByLabelText("Password"), "password1");
    await user.type(screen.getByLabelText("Confirm password"), "password1");
    await user.click(screen.getByRole("button", { name: "Create account" }));
    expect(mocks.register).toHaveBeenCalledWith("Research User", "person@example.org", "password1");
    expect(mocks.replace).toHaveBeenCalledWith("/");
  });
});
