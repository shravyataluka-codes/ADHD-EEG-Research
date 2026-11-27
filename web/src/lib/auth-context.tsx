"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import {
  createUserWithEmailAndPassword,
  onAuthStateChanged,
  sendPasswordResetEmail,
  signInWithEmailAndPassword,
  signOut,
  updateProfile,
  type User as FirebaseUser,
} from "firebase/auth";
import { getFirebaseAuth, enableSecurePersistence } from "@/lib/firebase";
import "@/lib/auth-diagnostics";

export interface User {
  id: string;
  name: string;
  email: string;
}

interface AuthContextType {
  user: User | null;
  isAuthenticated: boolean;
  isLoading: boolean;
  authError: string | null;
  login: (email: string, password: string) => Promise<void>;
  register: (name: string, email: string, password: string) => Promise<void>;
  resetPassword: (email: string) => Promise<void>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextType | null>(null);

function apiBaseUrl() {
  return process.env.NEXT_PUBLIC_API_BASE_URL?.trim().replace(/\/+$/, "") || "http://localhost:8000";
}

class AuthFlowError extends Error {
  constructor(message: string, readonly clearSession = false) { super(message); }
}

export async function verifyWithBackend(firebaseUser: FirebaseUser): Promise<User> {
  let token = await firebaseUser.getIdToken();
  let response: Response;
  try {
    response = await fetch(`${apiBaseUrl()}/api/v2/auth/me`, {
      headers: { Authorization: `Bearer ${token}` },
      cache: "no-store",
    });
    if (response.status === 401) {
      // The Firebase SDK refreshes expired tokens automatically, but a forced
      // refresh also recovers from clock skew or a token rejected during startup.
      token = await firebaseUser.getIdToken(true);
      response = await fetch(`${apiBaseUrl()}/api/v2/auth/me`, {
        headers: { Authorization: `Bearer ${token}` },
        cache: "no-store",
      });
    }
  } catch {
    throw new AuthFlowError("Firebase signed you in, but the backend authentication service could not be reached. Check that FastAPI is running, then sign in again.");
  }
  if (!response.ok) {
    if (response.status === 401) {
      if (process.env.NODE_ENV !== "production") console.warn("Backend rejected Firebase ID token after forced refresh (HTTP 401).");
      throw new AuthFlowError("Firebase signed you in, but FastAPI could not verify the ID token. Sign in again.", true);
    }
    if (response.status === 503) {
      let detail = "";
      try { detail = String((await response.clone().json()).detail || ""); } catch { /* no JSON detail */ }
      if (detail.toLowerCase().includes("synchronization")) {
        throw new AuthFlowError("Firebase signed you in, but MongoDB user synchronization is unavailable. Check MongoDB configuration and connectivity, then sign in again.");
      }
      throw new AuthFlowError("Firebase signed you in, but the backend authentication provider is unavailable. Check FastAPI and Firebase Admin configuration.");
    }
    throw new AuthFlowError(`Firebase signed you in, but backend identity verification failed (HTTP ${response.status}).`);
  }
  const identity: unknown = await response.json();
  if (!identity || typeof identity !== "object" || !("firebase_uid" in identity) || !("user_id" in identity) || typeof identity.user_id !== "string") {
    throw new AuthFlowError("Firebase signed you in, but the backend returned an unexpected identity response.");
  }
  const data = identity as { firebase_uid: string; user_id: string; email?: string | null };
  return {
    id: data.user_id,
    name: firebaseUser.displayName?.trim() || data.email?.split("@")[0] || "Researcher",
    email: data.email || firebaseUser.email || "",
  };
}

export function firebaseErrorMessage(error: unknown) {
  const code = error && typeof error === "object" && "code" in error ? String(error.code) : "";
  const message = error instanceof Error ? error.message : "";
  const messages: Record<string, string> = {
    "auth/invalid-credential": "Email or password is incorrect.",
    "auth/user-not-found": "No account exists for that email. Create an account first.",
    "auth/invalid-email": "Enter a valid email address.",
    "auth/user-disabled": "This account is disabled. Contact your research platform administrator.",
    "auth/email-already-in-use": "An account already exists for this email. Sign in instead.",
    "auth/weak-password": "Use a password with at least 6 characters.",
    "auth/too-many-requests": "Too many attempts. Wait a little and try again.",
    "auth/network-request-failed": "Could not reach Firebase Authentication. Check your connection.",
    "auth/operation-not-allowed": "Email and password authentication is not enabled for this Firebase project.",
    "auth/invalid-api-key": "Firebase configuration is invalid. Check the API key in web/.env.local.",
    "auth/api-key-not-valid": "Firebase configuration is invalid. Check the API key in web/.env.local.",
    "auth/unauthorized-domain": "This frontend domain is not authorized in Firebase Authentication settings.",
    "auth/invalid-password": "Password does not meet this Firebase project's password policy.",
    "auth/password-does-not-meet-requirements": "Password does not meet this Firebase project's password policy.",
  };
  if (error instanceof AuthFlowError) return error.message;
  const friendly = messages[code] || "Firebase Authentication rejected the request.";
  const safeMessage = message
    .replace(/AIza[0-9A-Za-z_-]{20,}/g, "[redacted API key]")
    .replace(/eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+/g, "[redacted token]");
  if (process.env.NODE_ENV !== "production" && (code || safeMessage)) {
    return `${friendly} (Firebase ${code || "error"}${safeMessage ? `: ${safeMessage}` : ""})`;
  }
  return friendly;
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [authError, setAuthError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    let unsubscribe = () => {};
    let auth: ReturnType<typeof getFirebaseAuth>;
    try {
      auth = getFirebaseAuth();
    } catch (error) {
      void Promise.resolve().then(() => {
        if (!active) return;
        setAuthError(error instanceof Error ? error.message : "Firebase Authentication is not configured.");
        setIsLoading(false);
      });
      return;
    }
    enableSecurePersistence()
      .then(() => {
        if (!active) return;
        unsubscribe = onAuthStateChanged(auth, async (firebaseUser) => {
          setIsLoading(true);
          setAuthError(null);
          if (!firebaseUser) {
            setUser(null);
            setIsLoading(false);
            return;
          }
          try {
            const verified = await verifyWithBackend(firebaseUser);
            if (active) setUser(verified);
          } catch (error) {
            if (active) {
              setUser(null);
              setAuthError(firebaseErrorMessage(error));
            }
            if (error instanceof AuthFlowError && error.clearSession) await signOut(auth);
          } finally {
            if (active) setIsLoading(false);
          }
        });
      })
      .catch((error: unknown) => {
        if (!active) return;
        setAuthError(firebaseErrorMessage(error));
        setIsLoading(false);
      });
    return () => { active = false; unsubscribe(); };
  }, []);

  const login = useCallback(async (email: string, password: string) => {
    try {
      const auth = getFirebaseAuth();
      await enableSecurePersistence();
      const credential = await signInWithEmailAndPassword(auth, email.trim(), password);
      await verifyWithBackend(credential.user);
    } catch (error) {
      if (error instanceof AuthFlowError && error.clearSession) await signOut(getFirebaseAuth());
      throw new Error(firebaseErrorMessage(error));
    }
  }, []);

  const register = useCallback(async (name: string, email: string, password: string) => {
    try {
      const auth = getFirebaseAuth();
      await enableSecurePersistence();
      const credential = await createUserWithEmailAndPassword(auth, email.trim(), password);
      try {
        await updateProfile(credential.user, { displayName: name.trim() });
        await verifyWithBackend(credential.user);
      } catch (error) {
        if (error instanceof AuthFlowError) {
          throw new AuthFlowError(`Your Firebase account was created, but backend sign-in did not complete. ${error.message} You can sign in again; do not register again.`, error.clearSession);
        }
        throw new AuthFlowError(`Your Firebase account was created, but profile setup failed. ${firebaseErrorMessage(error)} Sign in again; do not register again.`);
      }
    } catch (error) {
      if (error instanceof AuthFlowError) throw error;
      throw new Error(firebaseErrorMessage(error));
    }
  }, []);

  const resetPassword = useCallback(async (email: string) => {
    try {
      await sendPasswordResetEmail(getFirebaseAuth(), email.trim());
    } catch (error) {
      throw new Error(firebaseErrorMessage(error));
    }
  }, []);

  const logout = useCallback(async () => {
    await signOut(getFirebaseAuth());
    setUser(null);
  }, []);

  const value = useMemo(() => ({
    user,
    isAuthenticated: Boolean(user),
    isLoading,
    authError,
    login,
    register,
    resetPassword,
    logout,
  }), [user, isLoading, authError, login, register, resetPassword, logout]);

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) throw new Error("useAuth must be used inside AuthProvider.");
  return context;
}
