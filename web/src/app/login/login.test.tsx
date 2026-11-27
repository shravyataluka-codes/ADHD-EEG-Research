import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import LoginPage from "./page";

const mocks = vi.hoisted(() => ({ login: vi.fn(), replace: vi.fn() }));
vi.mock("@/lib/auth-context", () => ({
  useAuth: () => ({ login: mocks.login, isAuthenticated: false, isLoading: false, authError: null }),
}));
vi.mock("next/navigation", () => ({ useRouter: () => ({ replace: mocks.replace }) }));

describe("LoginPage", () => {
  it("shows branded sign-in and create-account links", () => {
    render(<LoginPage />);
    expect(screen.getByRole("heading", { name: "Sign in to Drishti Detect" })).toBeInTheDocument();
    expect(screen.getByLabelText("Email address")).toHaveAttribute("type", "email");
    expect(screen.getByLabelText("Password")).toHaveAttribute("type", "password");
    expect(screen.getByRole("link", { name: "Forgot password?" })).toHaveAttribute("href", "/forgot-password");
    expect(screen.getByRole("link", { name: "Create an account" })).toHaveAttribute("href", "/register");
  });

  it("submits credentials and redirects after authentication", async () => {
    mocks.login.mockReset().mockResolvedValue(undefined);
    mocks.replace.mockReset();
    const user = userEvent.setup();
    render(<LoginPage />);
    await user.type(screen.getByLabelText("Email address"), "person@example.org");
    await user.type(screen.getByLabelText("Password"), "test-password");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    await waitFor(() => expect(mocks.login).toHaveBeenCalledWith("person@example.org", "test-password"));
    expect(mocks.replace).toHaveBeenCalledWith("/");
  });

  it("shows authentication failures and toggles password visibility", async () => {
    mocks.login.mockReset().mockRejectedValue(new Error("Email or password is incorrect."));
    const user = userEvent.setup();
    render(<LoginPage />);
    const password = screen.getByLabelText("Password");
    await user.type(screen.getByLabelText("Email address"), "person@example.org");
    await user.type(password, "wrong-password");
    await user.click(screen.getByRole("button", { name: "Show password" }));
    expect(password).toHaveAttribute("type", "text");
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("Email or password is incorrect."));
  });
});
