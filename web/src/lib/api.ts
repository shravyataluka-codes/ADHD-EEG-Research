import type { AnalysisResponse } from "@/lib/types";
import { signOut } from "firebase/auth";
import { getFirebaseAuth } from "@/lib/firebase";

const LOCAL_API_BASE_URL = "http://localhost:8000";

function getApiBaseUrl(): string {
  return (
    process.env.NEXT_PUBLIC_API_BASE_URL?.trim().replace(/\/+$/, "") ||
    LOCAL_API_BASE_URL
  );
}

function errorMessageFromPayload(payload: unknown, status: number): string {
  if (
    payload &&
    typeof payload === "object" &&
    "detail" in payload &&
    typeof payload.detail === "string"
  ) {
    const detail = payload.detail.trim();
    const looksLikeStackTrace =
      /traceback|stack trace|file ["'].*line \d+|^\s*at\s.+:\d+/im.test(detail);
    if (detail && !looksLikeStackTrace) {
      return detail;
    }
  }

  if (status === 413) {
    return "The recording file is too large to analyze. Choose a smaller file.";
  }
  if (status === 429) {
    return "The analysis service is busy. Please wait a moment and try again.";
  }
  return `Analysis could not be completed (HTTP ${status}). Please try again.`;
}

/** Add the current Firebase ID token to API calls and refresh it after 401. */
export async function authenticatedFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const auth = getFirebaseAuth();
  const currentUser = auth.currentUser;
  if (!currentUser) throw new Error("Your session has ended. Sign in to continue.");
  let firstToken: string;
  try {
    firstToken = await currentUser.getIdToken();
  } catch {
    throw new Error("Could not retrieve your Firebase session token. Check your connection and sign in again.");
  }
  const withToken = (token: string): RequestInit => {
    const headers = new Headers(init.headers);
    headers.set("Authorization", `Bearer ${token}`);
    return { ...init, headers };
  };
  try {
    let response = await fetch(`${getApiBaseUrl()}${path}`, withToken(firstToken));
    if (response.status === 401) {
      let refreshedToken: string;
      try {
        refreshedToken = await currentUser.getIdToken(true);
      } catch {
        await signOut(auth);
        throw new Error("Your session expired. Sign in again to continue.");
      }
      response = await fetch(`${getApiBaseUrl()}${path}`, withToken(refreshedToken));
      if (response.status === 401) {
        await signOut(auth);
        throw new Error("Your session expired. Sign in again to continue.");
      }
    }
    return response;
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    if (error instanceof Error && error.message.startsWith("Your session")) throw error;
    throw new Error("The browser could not complete the API request. Check the configured API address, CORS settings, and network connection.");
  }
}

export async function analyzeRecording(
  file: File,
  samplingRateHz: number,
  signal?: AbortSignal,
): Promise<AnalysisResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("sampling_rate", String(samplingRateHz));

  const response = await authenticatedFetch("/api/v1/analyze", {
    method: "POST",
    body: formData,
    signal,
    cache: "no-store",
  });

  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    throw new Error(errorMessageFromPayload(payload, response.status));
  }

  if (!payload || typeof payload !== "object" || !("status" in payload)) {
    throw new Error("The analysis service returned an unexpected response.");
  }

  return payload as AnalysisResponse;
}
