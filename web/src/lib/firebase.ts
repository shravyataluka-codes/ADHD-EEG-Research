"use client";

import { getApp, getApps, initializeApp } from "firebase/app";
import { getAuth, indexedDBLocalPersistence, setPersistence } from "firebase/auth";

const requiredConfig = {
  apiKey: process.env.NEXT_PUBLIC_FIREBASE_API_KEY,
  authDomain: process.env.NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN,
  projectId: process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID,
  appId: process.env.NEXT_PUBLIC_FIREBASE_APP_ID,
};

export function getFirebaseAuth() {
  if (Object.values(requiredConfig).some((value) => !value)) {
    throw new Error("Firebase Authentication is not configured. Set the public Firebase environment variables and restart the frontend.");
  }
  const app = getApps().length ? getApp() : initializeApp(requiredConfig);
  if (app.options.projectId !== requiredConfig.projectId) {
    throw new Error("The initialized Firebase app does not match NEXT_PUBLIC_FIREBASE_PROJECT_ID.");
  }
  return getAuth(app);
}

/** Safe configuration summary for diagnostics; never returns the API key. */
export function getFirebaseConfigDiagnostic() {
  return {
    configured: Object.values(requiredConfig).every((value) => Boolean(value?.trim())),
    projectId: requiredConfig.projectId || null,
    authDomainMatchesProject: Boolean(
      requiredConfig.projectId && requiredConfig.authDomain === `${requiredConfig.projectId}.firebaseapp.com`,
    ),
  };
}

let persistencePromise: Promise<void> | undefined;
export function enableSecurePersistence() {
  const auth = getFirebaseAuth();
  persistencePromise ??= setPersistence(auth, indexedDBLocalPersistence);
  return persistencePromise;
}
