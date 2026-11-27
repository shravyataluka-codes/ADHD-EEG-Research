"use client";

import { getFirebaseAuth, getFirebaseConfigDiagnostic } from "@/lib/firebase";

export interface AuthDiagnostics {
  firebase: {
    configured: boolean;
    initialized: boolean;
    projectId: string | null;
    authDomainMatchesProject: boolean;
    emailPasswordProvider: "unknown";
  };
  backend: {
    reachable: boolean;
    healthStatus: number | null;
    authenticatedEndpointStatus: number | null;
    authenticatedEndpoint: "not checked" | "ok" | "token rejected" | "unavailable";
  };
}

function apiBaseUrl() {
  return process.env.NEXT_PUBLIC_API_BASE_URL?.trim().replace(/\/+$/, "") || "http://localhost:8000";
}

/** Safe, opt-in diagnostics. Never returns Firebase keys, credentials, or tokens. */
export async function runAuthDiagnostics(): Promise<AuthDiagnostics> {
  const config = getFirebaseConfigDiagnostic();
  let auth: ReturnType<typeof getFirebaseAuth> | null = null;
  try { auth = getFirebaseAuth(); } catch { /* config summary explains the failure */ }

  let healthStatus: number | null = null;
  let reachable = false;
  try {
    const response = await fetch(`${apiBaseUrl()}/health`, { cache: "no-store" });
    healthStatus = response.status;
    reachable = true;
  } catch { /* report reachability without exposing request details */ }

  let authenticatedEndpointStatus: number | null = null;
  let authenticatedEndpoint: AuthDiagnostics["backend"]["authenticatedEndpoint"] = "not checked";
  if (auth?.currentUser) {
    try {
      const token = await auth.currentUser.getIdToken();
      const response = await fetch(`${apiBaseUrl()}/api/v2/auth/me`, {
        headers: { Authorization: `Bearer ${token}` }, cache: "no-store",
      });
      authenticatedEndpointStatus = response.status;
      authenticatedEndpoint = response.ok ? "ok" : response.status === 401 ? "token rejected" : "unavailable";
    } catch { authenticatedEndpoint = "unavailable"; }
  }

  return {
    firebase: {
      ...config,
      initialized: auth !== null,
      projectId: auth?.app.options.projectId || config.projectId,
      // Firebase does not expose a safe, credential-free check for provider enablement.
      // The concrete auth/* SDK error from sign-in/registration is authoritative.
      emailPasswordProvider: "unknown",
    },
    backend: { reachable, healthStatus, authenticatedEndpointStatus, authenticatedEndpoint },
  };
}

declare global {
  interface Window {
    runDrishtiAuthDiagnostics?: typeof runAuthDiagnostics;
  }
}

if (typeof window !== "undefined" && process.env.NODE_ENV !== "production") {
  window.runDrishtiAuthDiagnostics = runAuthDiagnostics;
}
