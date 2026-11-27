"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";
import { ResearchApp } from "@/components/research-app";
import { useAuth } from "@/lib/auth-context";

export default function Home() {
  const { isAuthenticated, isLoading } = useAuth();
  const router = useRouter();
  useEffect(() => {
    if (!isLoading && !isAuthenticated) router.replace("/login");
  }, [isLoading, isAuthenticated, router]);
  if (isLoading || !isAuthenticated) {
    return <main className="grid min-h-screen place-items-center bg-[#f7f9fc] px-5"><p role="status" className="text-sm text-slate-600">{isLoading ? "Verifying your research account…" : "Redirecting to sign in…"}</p></main>;
  }
  return <ResearchApp />;
}
