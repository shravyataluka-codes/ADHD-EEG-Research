"use client";

import { useState, type FormEvent } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import { Activity, Eye, EyeOff, KeyRound, Mail } from "lucide-react";
import { useAuth } from "@/lib/auth-context";

export default function LoginPage() {
  const router = useRouter();
  const { login, isAuthenticated, isLoading, authError } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);
    setBusy(true);
    try {
      await login(email, password);
      router.replace("/");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Authentication failed. Check your details and try again.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="grid min-h-screen bg-[#f7f9fc] lg:grid-cols-[1fr_0.9fr]">
      <section className="flex flex-col justify-between bg-[#243b64] px-6 py-7 text-white sm:px-10 lg:px-14 lg:py-10">
        <Link href="/login" className="flex w-fit items-center gap-3 rounded-lg" aria-label="Drishti Detect sign in">
          <span className="grid size-11 place-items-center rounded-xl bg-white/10"><Activity size={23} aria-hidden="true" /></span>
          <span><span className="block text-base font-bold tracking-tight">Drishti Detect</span><span className="text-[10px] font-semibold uppercase tracking-[0.18em] text-blue-100">EEG research platform</span></span>
        </Link>
        <div className="my-12 max-w-xl lg:my-0">
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-teal-200">Research workspace</p>
          <h1 className="mt-5 text-4xl font-semibold leading-tight tracking-tight sm:text-5xl">Explore signals.<br />Understand model outputs.</h1>
          <p className="mt-6 max-w-lg text-base leading-7 text-blue-100">An EEG-based research platform for signal exploration, machine-learning analysis, and model explainability.</p>
          <div className="mt-10 hidden items-center gap-3 text-sm text-blue-100 sm:flex" aria-label="Research workflow">
            <span>EEG upload</span><span aria-hidden="true">→</span><span>Signal inspection</span><span aria-hidden="true">→</span><span>Research analysis</span>
          </div>
        </div>
        <p className="text-xs leading-5 text-blue-100">Research use only. Model outputs are not medical diagnoses.</p>
      </section>

      <section className="flex items-center justify-center px-5 py-12 sm:px-8">
        <div className="w-full max-w-md rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-9">
          <div>
            <p className="text-sm font-semibold text-teal-700">Welcome back</p>
            <h2 className="mt-2 text-2xl font-bold tracking-tight text-[#172033]">Sign in to Drishti Detect</h2>
            <p className="mt-2 text-sm leading-6 text-slate-600">Use your research account to continue to your workspace.</p>
          </div>
          {isAuthenticated && !isLoading && <p role="status" className="mt-5 rounded-lg bg-teal-50 p-3 text-sm text-teal-900">You are signed in. <Link className="font-semibold underline" href="/">Open your workspace</Link></p>}
          {(error || authError) && <p role="alert" className="mt-5 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm leading-5 text-rose-900">{error || authError}</p>}
          <form className="mt-6 space-y-5" onSubmit={handleSubmit}>
            <div>
              <label htmlFor="login-email" className="block text-sm font-medium text-slate-800">Email address</label>
              <div className="relative mt-1.5"><Mail size={17} className="pointer-events-none absolute left-3 top-3 text-slate-400" aria-hidden="true" /><input id="login-email" name="email" type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} className="min-h-11 w-full rounded-lg border border-slate-300 bg-white pl-10 pr-3 text-sm text-slate-900 focus:border-teal-700 focus:ring-2 focus:ring-teal-700/20" /></div>
            </div>
            <div>
              <div className="flex items-center justify-between gap-3"><label htmlFor="login-password" className="block text-sm font-medium text-slate-800">Password</label><Link href="/forgot-password" className="text-sm font-medium text-[#243b64] underline underline-offset-2">Forgot password?</Link></div>
              <div className="relative mt-1.5"><KeyRound size={17} className="pointer-events-none absolute left-3 top-3 text-slate-400" aria-hidden="true" /><input id="login-password" name="password" type={showPassword ? "text" : "password"} autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} className="min-h-11 w-full rounded-lg border border-slate-300 bg-white pl-10 pr-12 text-sm text-slate-900 focus:border-teal-700 focus:ring-2 focus:ring-teal-700/20" /><button type="button" onClick={() => setShowPassword((visible) => !visible)} className="absolute right-2 top-1.5 grid size-8 place-items-center rounded text-slate-600 hover:bg-slate-100" aria-label={showPassword ? "Hide password" : "Show password"}>{showPassword ? <EyeOff size={17} /> : <Eye size={17} />}</button></div>
            </div>
            <button type="submit" disabled={busy || isLoading} className="min-h-11 w-full rounded-lg bg-[#243b64] px-4 text-sm font-semibold text-white hover:bg-[#1b2f52] disabled:cursor-wait disabled:opacity-60">{busy ? "Verifying your account…" : "Sign in"}</button>
          </form>
          <p className="mt-6 text-center text-sm text-slate-600">New to Drishti Detect? <Link href="/register" className="font-semibold text-[#243b64] underline underline-offset-2">Create an account</Link></p>
          <p className="mt-6 border-t border-slate-100 pt-5 text-xs leading-5 text-slate-500">Your Firebase session is stored by the Firebase SDK in browser IndexedDB. The API verifies the ID token before admitting you to the workspace.</p>
        </div>
      </section>
    </main>
  );
}
