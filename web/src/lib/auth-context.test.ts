import { afterEach, describe, expect, it, vi } from "vitest";
import { firebaseErrorMessage, verifyWithBackend } from "@/lib/auth-context";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

describe("Firebase authentication errors", () => {
  it("shows actionable categories and the actual SDK code in development", () => {
    vi.stubEnv("NODE_ENV", "development");
    expect(firebaseErrorMessage(Object.assign(new Error("EMAIL_EXISTS"), { code: "auth/email-already-in-use" })))
      .toContain("An account already exists for this email");
    expect(firebaseErrorMessage(Object.assign(new Error("API key not valid"), { code: "auth/api-key-not-valid" })))
      .toContain("auth/api-key-not-valid: API key not valid");
  });

  it("redacts API keys and JWTs from development details", () => {
    vi.stubEnv("NODE_ENV", "development");
    const error = Object.assign(new Error("AIza12345678901234567890123456789012 eyJhbGci.eyJ1c2Vy.c2ln"), { code: "auth/internal-error" });
    const message = firebaseErrorMessage(error);
    expect(message).toContain("[redacted API key]");
    expect(message).toContain("[redacted token]");
    expect(message).not.toContain("AIza123");
    expect(message).not.toContain("eyJhbGci");
  });

  it("keeps production messages friendly and does not expose SDK details", () => {
    vi.stubEnv("NODE_ENV", "production");
    expect(firebaseErrorMessage(Object.assign(new Error("EMAIL_EXISTS"), { code: "auth/email-already-in-use" })))
      .toBe("An account already exists for this email. Sign in instead.");
  });

  it("retries /auth/me once with a freshly retrieved Firebase token after 401", async () => {
    const getIdToken = vi.fn().mockResolvedValueOnce("old-token").mockResolvedValueOnce("fresh-token");
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({ status: 401, ok: false })
      .mockResolvedValueOnce({
        status: 200,
        ok: true,
        json: async () => ({ firebase_uid: "firebase-7", user_id: "mongo-42", email: "r@example.test" }),
      });
    vi.stubGlobal("fetch", fetchMock);

    await expect(verifyWithBackend({
      getIdToken,
      displayName: "Researcher",
      email: "r@example.test",
    } as never)).resolves.toMatchObject({ id: "mongo-42", email: "r@example.test" });

    expect(getIdToken).toHaveBeenNthCalledWith(1);
    expect(getIdToken).toHaveBeenNthCalledWith(2, true);
    expect(fetchMock.mock.calls[0][1].headers).toEqual({ Authorization: "Bearer old-token" });
    expect(fetchMock.mock.calls[1][1].headers).toEqual({ Authorization: "Bearer fresh-token" });
  });
});
