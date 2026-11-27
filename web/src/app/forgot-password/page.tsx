"use client";

import { useState, type FormEvent } from "react";
import Link from "next/link";
import { useAuth } from "@/lib/auth-context";

export default function ForgotPasswordPage() {
  const { resetPassword } = useAuth();
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setBusy(true); setMessage(""); setError("");
    try { await resetPassword(email); setMessage("If an account exists for that email, Firebase has sent a password reset link."); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Could not request a password reset."); }
    finally { setBusy(false); }
  }
  return <main className="grid min-h-screen place-items-center bg-[#f7f9fc] px-5 py-12"><section className="w-full max-w-md rounded-2xl border border-slate-200 bg-white p-7 shadow-sm sm:p-9"><p className="text-sm font-semibold text-teal-700">Drishti Detect</p><h1 className="mt-2 text-2xl font-bold text-[#172033]">Reset your password</h1><p className="mt-2 text-sm leading-6 text-slate-600">Enter the email address for your account. Firebase will send a reset link if an account matches.</p>{message && <p role="status" className="mt-5 rounded-lg bg-teal-50 p-3 text-sm text-teal-900">{message}</p>}{error && <p role="alert" className="mt-5 rounded-lg bg-rose-50 p-3 text-sm text-rose-900">{error}</p>}<form onSubmit={submit} className="mt-6 space-y-4"><div><label htmlFor="reset-email" className="block text-sm font-medium">Email address</label><input id="reset-email" type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} className="mt-1.5 min-h-11 w-full rounded-lg border border-slate-300 px-3 text-sm focus:border-teal-700 focus:ring-2 focus:ring-teal-700/20" /></div><button disabled={busy} className="min-h-11 w-full rounded-lg bg-[#243b64] text-sm font-semibold text-white disabled:opacity-60">{busy ? "Sending…" : "Send reset link"}</button></form><p className="mt-6 text-center text-sm"><Link className="font-semibold text-[#243b64] underline" href="/login">Back to sign in</Link></p></section></main>;
}
