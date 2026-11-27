"use client";

import { useState, type FormEvent } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import { Activity, Eye, EyeOff } from "lucide-react";
import { useAuth } from "@/lib/auth-context";

export default function RegisterPage() {
  const router = useRouter();
  const { register, isLoading, authError } = useAuth();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);
    if (name.trim().length < 2) return setError("Enter your full name (at least 2 characters).");
    if (password.length < 6) return setError("Password must be at least 6 characters.");
    if (password !== confirmPassword) return setError("The passwords do not match.");
    setBusy(true);
    try {
      await register(name, email, password);
      router.replace("/");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Account creation failed. Check your details and try again.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="grid min-h-screen bg-[#f7f9fc] lg:grid-cols-[1fr_0.9fr]">
      <section className="flex flex-col justify-between bg-[#243b64] px-6 py-7 text-white sm:px-10 lg:px-14 lg:py-10">
        <Link href="/register" className="flex w-fit items-center gap-3 rounded-lg" aria-label="Drishti Detect account creation"><span className="grid size-11 place-items-center rounded-xl bg-white/10"><Activity size={23} aria-hidden="true" /></span><span><span className="block text-base font-bold">Drishti Detect</span><span className="text-[10px] font-semibold uppercase tracking-[0.18em] text-blue-100">EEG research platform</span></span></Link>
        <div className="my-12 max-w-xl lg:my-0"><p className="text-xs font-semibold uppercase tracking-[0.18em] text-teal-200">Research workspace</p><h1 className="mt-5 text-4xl font-semibold leading-tight tracking-tight sm:text-5xl">A clearer view of EEG research.</h1><p className="mt-6 max-w-lg text-base leading-7 text-blue-100">Explore signal data, model analysis, and explainability in one research platform.</p></div>
        <p className="text-xs leading-5 text-blue-100">Research use only. Model outputs are not medical diagnoses.</p>
      </section>
      <section className="flex items-center justify-center px-5 py-12 sm:px-8"><div className="w-full max-w-md rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-9">
        <p className="text-sm font-semibold text-teal-700">Create your research account</p><h2 className="mt-2 text-2xl font-bold tracking-tight text-[#172033]">Get started</h2><p className="mt-2 text-sm leading-6 text-slate-600">Your account is managed by Firebase Authentication.</p>
        {(error || authError) && <p role="alert" className="mt-5 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm leading-5 text-rose-900">{error || authError}</p>}
        <form onSubmit={handleSubmit} className="mt-6 space-y-4">
          <div><label htmlFor="register-name" className="block text-sm font-medium text-slate-800">Full name</label><input id="register-name" name="name" autoComplete="name" required minLength={2} value={name} onChange={(e) => setName(e.target.value)} className="mt-1.5 min-h-11 w-full rounded-lg border border-slate-300 px-3 text-sm focus:border-teal-700 focus:ring-2 focus:ring-teal-700/20" /></div>
          <div><label htmlFor="register-email" className="block text-sm font-medium text-slate-800">Email address</label><input id="register-email" name="email" type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} className="mt-1.5 min-h-11 w-full rounded-lg border border-slate-300 px-3 text-sm focus:border-teal-700 focus:ring-2 focus:ring-teal-700/20" /></div>
          <div><label htmlFor="register-password" className="block text-sm font-medium text-slate-800">Password</label><div className="relative mt-1.5"><input id="register-password" name="password" type={showPassword ? "text" : "password"} autoComplete="new-password" required minLength={6} value={password} onChange={(e) => setPassword(e.target.value)} className="min-h-11 w-full rounded-lg border border-slate-300 px-3 pr-12 text-sm focus:border-teal-700 focus:ring-2 focus:ring-teal-700/20" /><button type="button" onClick={() => setShowPassword((visible) => !visible)} className="absolute right-2 top-1.5 grid size-8 place-items-center rounded text-slate-600 hover:bg-slate-100" aria-label={showPassword ? "Hide password" : "Show password"}>{showPassword ? <EyeOff size={17} /> : <Eye size={17} />}</button></div><p className="mt-1.5 text-xs text-slate-500">Use at least 6 characters.</p></div>
          <div><label htmlFor="register-confirm" className="block text-sm font-medium text-slate-800">Confirm password</label><input id="register-confirm" name="confirmPassword" type="password" autoComplete="new-password" required minLength={6} value={confirmPassword} onChange={(e) => setConfirmPassword(e.target.value)} className="mt-1.5 min-h-11 w-full rounded-lg border border-slate-300 px-3 text-sm focus:border-teal-700 focus:ring-2 focus:ring-teal-700/20" /></div>
          <button type="submit" disabled={busy || isLoading} className="min-h-11 w-full rounded-lg bg-[#243b64] px-4 text-sm font-semibold text-white hover:bg-[#1b2f52] disabled:cursor-wait disabled:opacity-60">{busy ? "Creating account…" : "Create account"}</button>
        </form>
        <p className="mt-6 text-center text-sm text-slate-600">Already have an account? <Link href="/login" className="font-semibold text-[#243b64] underline underline-offset-2">Sign in</Link></p>
      </div></section>
    </main>
  );
}
