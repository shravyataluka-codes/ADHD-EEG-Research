"use client";

import { useState } from "react";
import { PersistentWorkspace, type WorkspaceTab } from "@/components/persistent-workspace";
import { SiteHeader } from "@/components/site-header";

const tabs: WorkspaceTab[] = ["Overview", "Recordings", "Signal inspection", "Analysis", "History", "Reports", "Research Guide"];

export function ResearchApp() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("Overview");

  return <div className="min-h-screen">
    <SiteHeader />
    <nav aria-label="Research workspace" className="sticky top-0 z-10 border-b border-slate-200 bg-white/95 px-4 shadow-sm backdrop-blur sm:px-8">
      <div className="mx-auto flex max-w-7xl items-center gap-1 overflow-x-auto py-2">
        {tabs.map((tab) => <button key={tab} type="button" aria-current={activeTab === tab ? "page" : undefined} onClick={() => setActiveTab(tab)} className={`min-h-10 shrink-0 rounded-lg px-3 text-xs font-semibold transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700 sm:text-sm ${activeTab === tab ? "bg-[#243b64] text-white" : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"}`}>
          {tab}
        </button>)}
      </div>
    </nav>
    <PersistentWorkspace tab={activeTab} onNavigate={setActiveTab} />
    <footer className="border-t border-slate-200 bg-white/70">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-5 py-5 sm:px-8">
        <p className="text-xs leading-5 text-slate-500">Drishti Detect · Exploratory EEG research interface</p>
      </div>
    </footer>
  </div>;
}
