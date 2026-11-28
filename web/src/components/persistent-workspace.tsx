"use client";

import { useEffect, useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, Tooltip, XAxis, YAxis } from "recharts";
import { ResponsiveChartContainer } from "@/components/charts/responsive-chart-container";
import { channelDisplayName, channelMappingSource, datasetGroup } from "@/lib/signal-metadata";
import { ResearchGuide } from "@/components/research-guide";
import {
  analyzePersistentRecording,
  downloadAnalysisReport,
  downloadRecording,
  getAnalysis,
  getReportAvailability,
  getWaveform,
  inspectMat,
  listAnalyses,
  listRecordings,
  loadRecording,
  removeRecording,
  uploadRecording,
  type PersistentAnalysis,
  type PersistentRecording,
  type MatInspection,
  type WaveformData,
} from "@/lib/workspace-api";

export type WorkspaceTab = "Overview" | "Recordings" | "Signal inspection" | "Analysis" | "History" | "Reports" | "Research Guide";

const dateLabel = (value?: string) => value ? new Date(value).toLocaleString() : "Timestamp not provided";

export function PersistentWorkspace({ tab, onNavigate }: { tab: WorkspaceTab; onNavigate: (tab: WorkspaceTab) => void }) {
  const [recordings, setRecordings] = useState<PersistentRecording[]>([]);
  const [analyses, setAnalyses] = useState<PersistentAnalysis[]>([]);
  const [recordingsLoading, setRecordingsLoading] = useState(true);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [recordingError, setRecordingError] = useState("");
  const [historyError, setHistoryError] = useState("");
  const [selectedRecording, setSelectedRecording] = useState("");
  const [selectedAnalysis, setSelectedAnalysis] = useState<PersistentAnalysis | null>(null);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [inspectingMat, setInspectingMat] = useState(false);
  const [inspectedMatFile, setInspectedMatFile] = useState<File | null>(null);
  const [matInspection, setMatInspection] = useState<MatInspection | null>(null);
  const [variableName, setVariableName] = useState("");
  const [uploadNotice, setUploadNotice] = useState("");
  const [samplingRate, setSamplingRate] = useState("");
  const [taskIndex, setTaskIndex] = useState("");
  const [storageSlot, setStorageSlot] = useState("");
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState("");
  const [waveform, setWaveform] = useState<WaveformData | null>(null);
  const [waveformError, setWaveformError] = useState("");
  const [trialIndex, setTrialIndex] = useState("0");
  const [startSeconds, setStartSeconds] = useState("");
  const [endSeconds, setEndSeconds] = useState("");
  const [selectedReportId, setSelectedReportId] = useState("");
  const [reportAvailability, setReportAvailability] = useState<{ analysis_id: string; recording_available: boolean; explanation_available: boolean; prediction_available: boolean } | null>(null);
  const [reportLoading, setReportLoading] = useState(false);
  const [reportError, setReportError] = useState("");

  async function refreshRecordings() {
    setRecordingsLoading(true); setRecordingError("");
    try {
      const result = await listRecordings();
      setRecordings(result.recordings);
      setSelectedRecording((current) => current || result.recordings[0]?.recording_id || "");
    } catch (error) { setRecordingError(error instanceof Error ? error.message : "Could not load recordings."); }
    finally { setRecordingsLoading(false); }
  }
  async function refreshHistory() {
    setHistoryLoading(true); setHistoryError("");
    try {
      const saved = (await listAnalyses()).analyses;
      setAnalyses(saved);
      setSelectedReportId((current) => saved.some((analysis) => analysis.analysis_id === current) ? current : saved[0]?.analysis_id || "");
    }
    catch (error) { setHistoryError(error instanceof Error ? error.message : "Could not load analysis history."); }
    finally { setHistoryLoading(false); }
  }
  useEffect(() => {
    void Promise.resolve().then(() => { void refreshRecordings(); void refreshHistory(); });
  }, []);
  useEffect(() => {
    if (tab !== "Reports" || !selectedReportId) return;
    let cancelled = false;
    void getReportAvailability(selectedReportId)
      .then((availability) => { if (!cancelled) setReportAvailability(availability); })
      .catch((error) => { if (!cancelled) { setReportAvailability(null); setReportError(error instanceof Error ? error.message : "Report availability could not be checked."); } });
    return () => { cancelled = true; };
  }, [tab, selectedReportId]);

  async function inspectSelectedMat() {
    if (!uploadFile || !uploadFile.name.toLowerCase().endsWith(".mat")) return setActionError("Choose a MATLAB .mat file to inspect.");
    setInspectingMat(true);
    setBusy(true); setActionError(""); setUploadNotice("");
    try {
      const result = await inspectMat(uploadFile);
      const preferred = result.task_cell_candidates.length === 1
        ? result.task_cell_candidates[0]
        : result.numeric_candidates.length === 1 ? result.numeric_candidates[0] : "";
      setMatInspection(result); setInspectedMatFile(uploadFile); setVariableName(preferred);
    } catch (error) { setMatInspection(null); setInspectedMatFile(null); setActionError(error instanceof Error ? error.message : "MAT structure inspection failed."); }
    finally { setBusy(false); setInspectingMat(false); }
  }

  async function submitUpload(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!uploadFile || !uploadFile.name.toLowerCase().endsWith(".mat")) return setActionError("Choose a MATLAB .mat EEG file first.");
    if (inspectedMatFile !== uploadFile) return setActionError("Inspect this MATLAB file before uploading it.");
    const rate = samplingRate.trim() ? Number(samplingRate) : undefined;
    if (samplingRate.trim() && (!Number.isFinite(rate) || (rate ?? 0) <= 0)) return setActionError("Sampling rate must be a positive number.");
    const task = taskIndex.trim() ? Number(taskIndex) : undefined;
    const slot = storageSlot.trim() ? Number(storageSlot) : undefined;
    if (taskIndex.trim() && (!Number.isInteger(task) || (task ?? 0) < 1 || (task ?? 12) > 11)) return setActionError("MAT task index must be an integer from 1 to 11.");
    if (storageSlot.trim() && (!Number.isInteger(slot) || (slot ?? 0) < 1)) return setActionError("Storage slot must be a positive whole number.");
    const needsTaskSelection = Boolean(variableName && matInspection?.task_cell_candidates.includes(variableName));
    if (needsTaskSelection && (!task || !slot)) return setActionError("Select both a task index and a storage slot for this MATLAB task-cell variable.");
    setBusy(true); setActionError(""); setUploadNotice("");
    try {
      const created = await uploadRecording(uploadFile, rate, task, slot, variableName || undefined);
      const warnings = created.validation?.warnings ?? [];
      setUploadNotice(`Upload confirmed · ID ${created.recording_id}${warnings.length ? ` · ${warnings.join(" ")}` : " · validation passed"}`);
      setUploadFile(null); setInspectedMatFile(null); setMatInspection(null); setVariableName(""); setSamplingRate(""); setTaskIndex(""); setStorageSlot(""); setSelectedRecording(created.recording_id); await refreshRecordings();
    } catch (error) { setActionError(error instanceof Error ? error.message : "Upload failed."); }
    finally { setBusy(false); }
  }

  async function deleteRecording(recording: PersistentRecording) {
    if (!window.confirm(`Delete “${recording.original_filename}”, its stored file, and all saved analyses and explanations linked to this recording?`)) return;
    setBusy(true); setActionError("");
    try {
      await removeRecording(recording.recording_id);
      if (selectedRecording === recording.recording_id) { setSelectedRecording(""); setWaveform(null); }
      if (selectedAnalysis?.recording_id === recording.recording_id) setSelectedAnalysis(null);
      await refreshRecordings(); await refreshHistory();
    }
    catch (error) { setActionError(error instanceof Error ? error.message : "Delete failed."); await refreshHistory(); }
    finally { setBusy(false); }
  }

  async function download(recording: PersistentRecording) {
    setBusy(true); setActionError("");
    try {
      const blob = await downloadRecording(recording.recording_id);
      const url = URL.createObjectURL(blob); const link = document.createElement("a");
      link.href = url; link.download = recording.original_filename; link.click(); URL.revokeObjectURL(url);
    } catch (error) { setActionError(error instanceof Error ? error.message : "Download failed."); }
    finally { setBusy(false); }
  }

  async function loadWaveform() {
    if (!selectedRecording) return setWaveformError("Choose a recording to inspect its signal.");
    setBusy(true); setWaveformError("");
    const start = startSeconds.trim() ? Number(startSeconds) : undefined;
    const end = endSeconds.trim() ? Number(endSeconds) : undefined;
    if ((start !== undefined && (!Number.isFinite(start) || start < 0)) || (end !== undefined && (!Number.isFinite(end) || end <= 0)) || (start !== undefined && end !== undefined && end <= start)) {
      setBusy(false); return setWaveformError("Enter a valid time range with end time after start time.");
    }
    try {
      const loaded = await loadRecording(selectedRecording);
      if (!loaded.loaded || loaded.recording_id !== selectedRecording) throw new Error("The stored recording was not loaded successfully.");
      const result = await getWaveform(selectedRecording, Number(trialIndex), start, end);
      if (result.recording_id !== selectedRecording || result.channels.length === 0) {
        throw new Error("The backend returned no waveform samples for this recording.");
      }
      const validChannels = result.channels.filter((channel) =>
        channel.time_values.length > 0 &&
        channel.time_values.length === channel.amplitude_values.length &&
        channel.time_values.every(Number.isFinite) &&
        channel.amplitude_values.every(Number.isFinite),
      );
      if (validChannels.length === 0) {
        throw new Error("Waveform data is missing, mismatched, or contains non-finite values and cannot be plotted.");
      }
      setWaveform(result);
    }
    catch (error) { setWaveform(null); setWaveformError(error instanceof Error ? error.message : "Signal data is unavailable."); }
    finally { setBusy(false); }
  }

  async function runAnalysis() {
    if (!selectedRecording) return setActionError("Choose a recording before starting analysis.");
    setBusy(true); setActionError("");
    try {
      const result = await analyzePersistentRecording(selectedRecording);
      setSelectedAnalysis(result); await refreshHistory();
    } catch (error) { setActionError(error instanceof Error ? error.message : "Analysis could not be completed."); }
    finally { setBusy(false); }
  }

  async function openHistoricalAnalysis(id: string) {
    setBusy(true); setActionError("");
    try { setSelectedAnalysis(await getAnalysis(id)); }
    catch (error) { setActionError(error instanceof Error ? error.message : "Could not open the saved analysis."); }
    finally { setBusy(false); }
  }

  async function downloadAnalysisPdf(id: string) {
    setReportLoading(true); setReportError("");
    try {
      const blob = await downloadAnalysisReport(id);
      const url = URL.createObjectURL(blob); const link = document.createElement("a");
      link.href = url; link.download = `drushti-detect-report-${id.replace(/[^A-Za-z0-9_-]/g, "") || "analysis"}.pdf`;
      document.body.appendChild(link); link.click(); link.remove(); URL.revokeObjectURL(url);
    } catch (error) { setReportError(error instanceof Error ? error.message : "Report download failed."); }
    finally { setReportLoading(false); }
  }

  const activeRecording = recordings.find((recording) => recording.recording_id === selectedRecording);
  const displayChannels = useMemo(() => (waveform?.channels ?? []).slice(0, 2).filter((channel) =>
    channel.time_values.length > 0 && channel.time_values.length === channel.amplitude_values.length &&
    channel.time_values.every(Number.isFinite) && channel.amplitude_values.every(Number.isFinite)
  ), [waveform]);

  return <div className="mx-auto max-w-7xl px-5 pb-10 pt-7 sm:px-8">
    {actionError && <p className="mb-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-900" role="alert">{actionError}</p>}

    {tab === "Overview" && <section>
      <p className="text-xs font-semibold uppercase tracking-[0.16em] text-teal-700">Research workspace</p>
      <h1 className="mt-2 text-3xl font-bold tracking-tight text-[#172033]">Welcome to Drishti Detect</h1>
      <p className="mt-3 max-w-3xl text-sm leading-6 text-slate-600">An EEG research workspace for inspecting recordings and exploring model results. Outputs are for research and are not a medical diagnosis.</p>
      <div className="mt-7 grid gap-4 sm:grid-cols-2"><CountCard title="Your recordings" count={recordingsLoading || recordingError ? null : recordings.length} statusMessage={recordingError ? "Recordings are currently unavailable. Open Recordings for details." : undefined} /><CountCard title="Saved analyses" count={historyLoading || historyError ? null : analyses.length} statusMessage={historyError ? "History is currently unavailable. Open History for details." : undefined} /></div>
      <section className="mt-7 rounded-2xl border border-slate-200 bg-white p-5"><h2 className="font-semibold text-slate-900">Research workflow</h2><ol className="mt-4 grid gap-3 text-sm text-slate-700 sm:grid-cols-4">{["Upload a MATLAB recording", "Inspect the EEG signal", "Run model analysis", "Review and save results"].map((step, index) => <li key={step} className="rounded-xl bg-slate-50 p-3"><span className="block text-xs font-bold text-teal-700">0{index + 1}</span><span className="mt-1 block font-medium">{step}</span></li>)}</ol></section>
      <div className="mt-7 rounded-xl border border-slate-200 bg-white p-4 text-sm text-slate-600"><strong className="text-slate-900">Recent activity</strong><p className="mt-2">{historyLoading ? "Loading saved analyses…" : historyError ? "Saved analysis history is currently unavailable." : analyses[0] ? `${analyses[0].predicted_class ?? "No recording-level class"} · ${dateLabel(analyses[0].created_at)}` : "No saved analyses yet."}</p></div>
    </section>}

    {tab === "Recordings" && <section>
      <Header title="EEG recordings" detail="Inspect, upload, and manage persistent MATLAB EEG recordings." />
      {uploadNotice && <p role="status" className="mt-4 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-950">{uploadNotice}</p>}
      <form onSubmit={submitUpload} className="mt-5 grid gap-4 rounded-2xl border border-slate-200 bg-white p-5 sm:grid-cols-[1.4fr_0.8fr_auto] sm:items-end">
        <div><label htmlFor="mat-recording-upload" className="block text-sm font-medium text-slate-800">MATLAB EEG file (.mat)</label><input id="mat-recording-upload" type="file" accept=".mat" onChange={(event) => { const file = event.target.files?.[0] ?? null; setUploadFile(file); setInspectedMatFile(null); setMatInspection(null); setVariableName(""); setSamplingRate(""); setTaskIndex(""); setStorageSlot(""); setUploadNotice(""); setActionError(""); }} className="mt-2 block w-full text-sm text-slate-600 file:mr-3 file:rounded-lg file:border-0 file:bg-slate-100 file:px-3 file:py-2 file:text-sm file:font-medium" /></div>
        {uploadFile?.name.toLowerCase().endsWith(".mat") && <div className="sm:col-span-3"><button type="button" className={secondaryButton} disabled={busy} onClick={() => void inspectSelectedMat()}>{inspectingMat ? "Inspecting…" : inspectedMatFile === uploadFile ? "Inspect MAT structure again" : "Inspect MAT structure"}</button>{matInspection && <div className="mt-3 rounded-lg bg-slate-50 p-3 text-sm"><p>Detected {matInspection.format}. Variables: {matInspection.variables.map((item) => `${item.name} (${item.type}${item.shape ? `, ${item.shape.join(" × ")}` : ""})`).join("; ") || "none"}.</p><label htmlFor="mat-variable" className="mt-3 block text-sm font-medium">MAT variable</label><select id="mat-variable" value={variableName} onChange={(event) => setVariableName(event.target.value)} className="mt-1 min-h-10 w-full rounded-lg border border-slate-300 bg-white px-3 text-sm"><option value="">Let the backend select if unambiguous</option>{matInspection.variables.map((item) => <option key={item.name} value={item.name}>{item.name}{matInspection.task_cell_candidates.includes(item.name) ? " · 11 task cells" : ""}</option>)}</select>{variableName && matInspection.task_cell_candidates.includes(variableName) && <p className="mt-2 text-xs text-slate-600">Task cell and storage slot are one-based selections. The selected recording contains Channel Slot 1 and Channel Slot 2. A storage slot is a source-array slot, not a verified participant identity.</p>}</div>}</div>}
        <div><label htmlFor="sampling-rate" className="block text-sm font-medium text-slate-800">Sampling rate (Hz), if known</label><input id="sampling-rate" type="number" min="0.001" step="any" value={samplingRate} onChange={(event) => setSamplingRate(event.target.value)} className="mt-2 min-h-10 w-full rounded-lg border border-slate-300 px-3 text-sm" /></div>
        {uploadFile?.name.toLowerCase().endsWith(".mat") && variableName && matInspection?.task_cell_candidates.includes(variableName) && <><div><label htmlFor="mat-task-index" className="block text-sm font-medium text-slate-800">MAT task index (1–11)</label><input id="mat-task-index" type="number" min="1" max="11" step="1" value={taskIndex} onChange={(event) => setTaskIndex(event.target.value)} className="mt-2 min-h-10 w-full rounded-lg border border-slate-300 px-3 text-sm" /></div><div><label htmlFor="mat-storage-slot" className="block text-sm font-medium text-slate-800">MAT storage slot (one-based)</label><input id="mat-storage-slot" type="number" min="1" step="1" value={storageSlot} onChange={(event) => setStorageSlot(event.target.value)} className="mt-2 min-h-10 w-full rounded-lg border border-slate-300 px-3 text-sm" /></div></>}
        <button className={primaryButton} disabled={busy}>{busy ? "Uploading…" : "Upload recording"}</button>
      </form>
      <div className="mt-6 overflow-hidden rounded-2xl border border-slate-200 bg-white"><div className="border-b border-slate-200 px-5 py-4"><h2 className="font-semibold">Your recordings</h2><p className="mt-1 text-xs text-slate-500">Metadata is shown only when returned by the backend.</p></div>
        {recordingError ? <p className="p-5 text-sm text-rose-800" role="alert">Could not load recordings: {recordingError}</p> : recordingsLoading ? <p className="p-5 text-sm text-slate-500" role="status">Loading recordings…</p> : recordings.length === 0 ? <Empty message="No recordings have been uploaded to this account." /> : <ul className="divide-y divide-slate-100">{recordings.map((recording) => <li key={recording.recording_id} className="flex flex-col gap-3 p-5 lg:flex-row lg:items-center lg:justify-between"><div className="min-w-0"><p className="break-all font-medium text-slate-900">{recording.original_filename}</p><p className="mt-1 text-xs leading-5 text-slate-500">{recording.file_format?.toUpperCase() ?? "Format unavailable"} · {recording.n_channels ?? "?"} channels · {recording.n_samples ?? "?"} samples · {recording.sampling_rate_hz ? `${recording.sampling_rate_hz} Hz` : "Sampling rate unavailable"}</p><p className="text-xs text-slate-500">{recording.dimensions ? `Dimensions: ${recording.dimensions.join(" × ")}` : "Dimensions unavailable"} · {recording.import_status ?? "Status unavailable"}</p>{matSelectionLabel(recording) && <p className="text-xs text-slate-500">{matSelectionLabel(recording)}</p>}<p className="mt-1 break-all text-[11px] text-slate-400">ID: {recording.recording_id}</p></div><div className="flex flex-wrap gap-2"><button className={smallButton} onClick={() => { setSelectedRecording(recording.recording_id); onNavigate("Signal inspection"); }}>Inspect signal</button><button className={smallButton} onClick={() => { setSelectedRecording(recording.recording_id); onNavigate("Analysis"); }}>Analyze</button><button className={smallButton} disabled={busy} onClick={() => void download(recording)}>Download</button><button className={smallButton} disabled={busy} onClick={() => void deleteRecording(recording)}>Delete</button></div></li>)}</ul>}
      </div>
    </section>}

    {tab === "Signal inspection" && <section>
      <Header title="Signal inspection" detail="Waveforms use raw samples retrieved from your stored recording. The documented Cz/F4 mapping is shown only for approved Cell 1 Mendeley recordings." />
      <div className="mt-5 flex flex-wrap items-end gap-3 rounded-2xl border border-slate-200 bg-white p-5"><div className="min-w-60 flex-1"><label htmlFor="signal-recording" className="block text-sm font-medium">Recording</label><select id="signal-recording" value={selectedRecording} onChange={(event) => { setSelectedRecording(event.target.value); setWaveform(null); setTrialIndex("0"); }} className="mt-2 min-h-10 w-full rounded-lg border border-slate-300 bg-white px-3 text-sm"><option value="">Choose a recording</option>{recordings.map((recording) => <option key={recording.recording_id} value={recording.recording_id}>{recording.original_filename}</option>)}</select></div><div><label htmlFor="signal-start" className="block text-xs font-medium">Start (s)</label><input id="signal-start" type="number" min="0" step="any" placeholder="Full recording" value={startSeconds} onChange={(event) => setStartSeconds(event.target.value)} className="mt-2 min-h-10 w-32 rounded-lg border border-slate-300 px-2 text-sm" /></div><div><label htmlFor="signal-end" className="block text-xs font-medium">End (s)</label><input id="signal-end" type="number" min="0" step="any" placeholder="Full recording" value={endSeconds} onChange={(event) => setEndSeconds(event.target.value)} className="mt-2 min-h-10 w-32 rounded-lg border border-slate-300 px-2 text-sm" /></div>{activeRecording?.n_trials && activeRecording.n_trials > 1 && <div><label htmlFor="signal-trial" className="block text-xs font-medium">Trial</label><select id="signal-trial" value={trialIndex} onChange={(event) => setTrialIndex(event.target.value)} className="mt-2 min-h-10 rounded-lg border border-slate-300 px-2 text-sm">{Array.from({ length: activeRecording.n_trials }, (_, index) => <option value={index} key={index}>{index + 1}</option>)}</select></div>}<button className={primaryButton} disabled={busy || !selectedRecording} onClick={() => void loadWaveform()}>{busy ? "Loading signal…" : "Load signal"}</button></div>
      {activeRecording && <dl className="mt-4 grid grid-cols-2 gap-x-5 gap-y-3 rounded-xl border border-slate-200 bg-white p-4 text-sm sm:grid-cols-3 lg:grid-cols-4">
        <MetaItem label="Source MATLAB filename" value={activeRecording.file_format?.toLowerCase() === "mat" ? activeRecording.original_filename : "Not a MATLAB file"} />
        <MetaItem label="Dataset source group" value={datasetGroup(activeRecording) ?? "Not identified from this filename"} />
        <MetaItem label="Selected task / cell" value={typeof activeRecording.provenance?.source_metadata?.task_index === "number" ? `Cell ${activeRecording.provenance.source_metadata.task_index}` : "Not provided"} />
        <MetaItem label="Storage slot" value={typeof activeRecording.provenance?.source_metadata?.storage_slot === "number" ? `${activeRecording.provenance.source_metadata.storage_slot} (array slot; not a verified participant ID)` : "Not provided"} />
        <MetaItem label="Number of channels" value={activeRecording.n_channels?.toString() ?? "Unavailable"} />
        <MetaItem label="Original samples / trial" value={activeRecording.n_samples?.toLocaleString() ?? "Unavailable"} />
        <MetaItem label="Sampling frequency" value={activeRecording.sampling_rate_hz ? `${activeRecording.sampling_rate_hz} Hz` : "Unknown"} />
        <MetaItem label="Duration" value={activeRecording.duration_seconds != null ? `${activeRecording.duration_seconds.toFixed(2)} s` : "Unavailable"} />
        <div className="col-span-2 sm:col-span-3 lg:col-span-4"><MetaItem label="Channel mapping source" value={channelMappingSource(activeRecording)} /></div>
        <p className="col-span-2 text-xs text-slate-600 sm:col-span-3 lg:col-span-4">Dataset source group is metadata from the source filename, not a model prediction. Physical amplitude units are unspecified; the vertical axis is labeled with neutral amplitude units.</p>
      </dl>}
      {waveformError && <p role="alert" className="mt-4 rounded-lg bg-rose-50 p-3 text-sm text-rose-900">{waveformError}</p>}
      {waveform && displayChannels.length > 0 && <>
        <div className="mt-5 flex flex-wrap items-center justify-between gap-2"><h2 className="text-lg font-semibold text-slate-900">Raw uploaded signal</h2><span className="rounded-full bg-amber-50 px-3 py-1 text-xs font-medium text-amber-900">Not filtered</span></div>
        <p className="mt-1 text-xs leading-5 text-slate-600">{waveform.time_axis_note} {waveform.downsampling_note} Display samples are for visualization only; model analysis uses its own research preprocessing path.</p>
        <div className="mt-3 grid gap-4">{displayChannels.map((channel) => <ChannelWaveform key={channel.channel_index} channel={channel} recording={activeRecording!} samplingRate={waveform.sampling_rate_hz} duration={activeRecording?.duration_seconds ?? null} timeUnit={waveform.time_axis_unit} />)}</div>
        {waveform.channels.length < 2 && <p className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-950">Only one channel was returned; Channel Slot 2 is unavailable in this recording.</p>}
        {(activeRecording?.n_channels ?? 0) > 2 && <p className="mt-3 text-xs text-slate-500">Showing channel indices 0 and 1 in the two application slots; recording metadata reports {activeRecording?.n_channels} available channels. Anatomical locations are not inferred.</p>}
        {displayChannels.length !== Math.min(2, waveform.channels.length) && <p role="alert" className="mt-3 rounded-lg bg-rose-50 p-3 text-sm text-rose-900">Waveform data was empty, mismatched, or contained non-finite values and could not be plotted safely.</p>}
      </>}
      {waveform && displayChannels.length === 0 && <p role="alert" className="mt-4 rounded-lg bg-rose-50 p-3 text-sm text-rose-900">The backend returned waveform data that cannot be plotted safely.</p>}
      {!waveform && !waveformError && <Empty message={busy ? "Loading actual samples from the stored recording…" : "Choose a recording and load its waveform to inspect the signal."} />}
      <div className="mt-5 grid gap-4 lg:grid-cols-[1.2fr_0.8fr]">
        <article className="rounded-2xl border border-slate-200 bg-white p-5"><h2 className="font-semibold text-slate-900">Reading this waveform</h2><div className="mt-3 space-y-3 text-sm leading-6 text-slate-700"><p><strong>EEG</strong> records electrical potential variations over time using electrodes.</p><p><strong>Axes:</strong> horizontal is time; vertical is signal amplitude (unit unknown unless verified in source metadata). Peaks and troughs are changes in the recorded signal, and variation shows electrical activity changing over time.</p><p><strong>Channels:</strong> this implementation presents two channel slots. Anatomical electrode locations are not supplied here.</p><p>Observe this as a time-series representation. Artifacts, noise, and signal variation can affect interpretation. Individual peaks or waveform shapes do not identify ADHD, and visual inspection alone cannot support a clinical conclusion.</p></div></article>
        <article className="rounded-2xl border border-slate-200 bg-slate-50 p-5"><h2 className="font-semibold text-slate-900">Research preprocessing for model analysis</h2><p className="mt-2 text-sm leading-6 text-slate-700">The waveform above is raw uploaded data. During model analysis, the research pipeline applies a fourth-order Butterworth 0.5–40 Hz bandpass at 256 Hz using zero-phase filtering, trims one second from each edge, then forms non-overlapping four-second epochs (1024 samples). Notch filtering is disabled. These steps occur in the analysis pipeline; they are not applied to the chart.</p></article>
      </div>
    </section>}

    {tab === "Analysis" && <section>
      <Header title="Model analysis" detail="Run the existing research model against a recording you own. Results are research outputs, not diagnoses." />
      <div className="mt-5 flex flex-wrap items-end gap-3 rounded-2xl border border-slate-200 bg-white p-5"><div className="min-w-60 flex-1"><label htmlFor="analysis-recording" className="block text-sm font-medium">Recording</label><select id="analysis-recording" value={selectedRecording} onChange={(event) => setSelectedRecording(event.target.value)} className="mt-2 min-h-10 w-full rounded-lg border border-slate-300 px-3 text-sm"><option value="">Choose a recording</option>{recordings.map((recording) => <option key={recording.recording_id} value={recording.recording_id}>{recording.original_filename}</option>)}</select></div><button className={primaryButton} disabled={busy || !selectedRecording} onClick={() => void runAnalysis()}>{busy ? "Running analysis…" : "Start analysis"}</button></div>
      {selectedAnalysis && <AnalysisSummary analysis={selectedAnalysis} recording={recordings.find((recording) => recording.recording_id === selectedAnalysis.recording_id)} />}
      {!selectedAnalysis && <Empty message="Choose one of your recordings to begin a model analysis." />}
    </section>}

    {tab === "History" && <section>
      <Header title="Analysis history" detail="Saved analysis responses are loaded from the backend. Opening an analysis does not rerun inference." />
      {historyError && <p className="mt-5 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-900" role="alert">Could not load saved analyses: {historyError}</p>}
      {historyError ? null : historyLoading ? <p className="mt-5 text-sm text-slate-500" role="status">Loading saved analyses…</p> : analyses.length === 0 ? <Empty message="No persisted analyses are available for this account." /> : <ul className="mt-5 divide-y divide-slate-100 rounded-2xl border border-slate-200 bg-white">{analyses.map((analysis) => <li key={analysis.analysis_id} className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between"><div><p className="font-medium">{analysis.predicted_class ?? "No recording-level prediction"}</p><p className="mt-1 text-xs text-slate-500">{dateLabel(analysis.created_at)} · {analysis.status} · Recording {analysis.recording_id}</p></div><div className="flex flex-wrap gap-2"><button className={smallButton} disabled={busy} onClick={() => void openHistoricalAnalysis(analysis.analysis_id)}>Open saved results</button><button className={smallButton} disabled={reportLoading} onClick={() => void downloadAnalysisPdf(analysis.analysis_id)}>{reportLoading ? "Preparing PDF…" : "Download PDF"}</button></div></li>)}</ul>}
      {reportError && <p className="mt-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-900" role="alert">{reportError}</p>}
      {selectedAnalysis && <AnalysisSummary analysis={selectedAnalysis} recording={recordings.find((recording) => recording.recording_id === selectedAnalysis.recording_id)} />}
    </section>}

    {tab === "Reports" && <section>
      <Header title="Research reports" detail="Generate a PDF from a saved analysis, its stored recording metadata, and its persisted Integrated Gradients explanation." />
      {historyError && <p className="mt-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-900" role="alert">Saved analysis history is unavailable: {historyError}</p>}
      {historyError ? null : historyLoading ? <p className="mt-5 text-sm text-slate-500" role="status">Loading saved analyses…</p> : analyses.length === 0 ? <Empty message="No saved analyses are available for reports. Run an analysis first." /> : <div className="mt-5 max-w-3xl rounded-2xl border border-slate-200 bg-white p-5">
        <label htmlFor="report-analysis" className="block text-sm font-semibold text-slate-800">Saved analysis</label>
        <select id="report-analysis" value={selectedReportId} onChange={(event) => { setSelectedReportId(event.target.value); setReportAvailability(null); setReportError(""); }} className="mt-2 min-h-11 w-full rounded-lg border border-slate-300 bg-white px-3 text-sm">
          {analyses.map((analysis) => <option key={analysis.analysis_id} value={analysis.analysis_id}>{analysis.predicted_class ?? "No recording-level prediction"} · {dateLabel(analysis.created_at)} · {analysis.analysis_id}</option>)}
        </select>
        {reportError && <p className="mt-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-900" role="alert">{reportError}</p>}
        {selectedReportId && reportAvailability?.analysis_id !== selectedReportId && !reportError && <p className="mt-3 text-sm text-slate-500" role="status">Checking saved report data…</p>}
        {reportAvailability?.analysis_id === selectedReportId && <div className="mt-4 rounded-lg bg-slate-50 p-4 text-sm"><p className="font-medium">Report data availability</p><ul className="mt-2 space-y-1 text-slate-600"><li>Saved analysis: available</li><li>Recording metadata: {reportAvailability.recording_available ? "available" : "missing; report will label those fields"}</li><li>Persisted explanation: {reportAvailability.explanation_available ? "available" : "missing; attribution charts will be omitted and identified"}</li><li>Recording-level prediction: {reportAvailability.prediction_available ? "available" : "missing; report will identify it"}</li></ul></div>}
        <button className={`${primaryButton} mt-4`} disabled={!selectedReportId || reportAvailability?.analysis_id !== selectedReportId || reportLoading || historyLoading} onClick={() => void downloadAnalysisPdf(selectedReportId)}>{reportLoading ? "Preparing PDF…" : "Generate and download PDF"}</button>
      </div>}
    </section>}

    {tab === "Research Guide" && <ResearchGuide />}
  </div>;
}

const primaryButton = "min-h-10 rounded-lg bg-[#243b64] px-4 text-sm font-semibold text-white hover:bg-[#1b2f52] disabled:cursor-not-allowed disabled:opacity-60";
const secondaryButton = "min-h-10 rounded-lg border border-slate-300 bg-white px-4 text-sm font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-60";
const smallButton = "min-h-9 rounded-lg border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-60";

function MetaItem({ label, value }: { label: string; value: string }) { return <div><dt className="text-xs text-slate-500">{label}</dt><dd className="mt-1 font-semibold tabular-nums text-slate-900">{value}</dd></div>; }
function matSelectionLabel(recording: PersistentRecording) {
  const source = recording.provenance?.source_metadata;
  const task = source?.task_index;
  const slot = source?.storage_slot;
  return typeof task === "number" && typeof slot === "number" ? `MAT task ${task} · storage slot ${slot}` : null;
}
function ChannelWaveform({ channel, recording, samplingRate, duration, timeUnit }: { channel: WaveformData["channels"][number]; recording: PersistentRecording; samplingRate: number | null; duration: number | null; timeUnit: WaveformData["time_axis_unit"] }) {
  const label = channelDisplayName(recording, channel.channel_index);
  const data = channel.time_values.map((time, index) => ({ time, amplitude: channel.amplitude_values[index] }));
  return <section className="rounded-2xl border border-slate-200 bg-white p-4 sm:p-5"><div className="flex flex-wrap items-baseline justify-between gap-2"><h3 className="font-semibold text-slate-900">{label}</h3><span className="text-xs text-slate-500">{samplingRate ? `${samplingRate} Hz` : "Sampling frequency unknown"} · {duration != null ? `${duration.toFixed(2)} s` : "Duration unavailable"}</span></div><p className="mt-1 text-xs text-slate-500">{channel.n_original_samples.toLocaleString()} original samples in this view · {channel.amplitude_values.length.toLocaleString()} display points · stride {channel.stride}</p><div role="img" aria-label={`Raw EEG waveform for ${label}`} className="mt-3 h-72 w-full"><ResponsiveChartContainer><LineChart data={data} margin={{ top: 8, right: 18, left: 12, bottom: 24 }}><CartesianGrid stroke="#e2e8f0" vertical={false} /><XAxis dataKey="time" type="number" tick={{ fontSize: 11 }} domain={["dataMin", "dataMax"]} label={{ value: timeUnit === "seconds" ? "Time (seconds)" : "Sample index (sampling rate unknown)", position: "insideBottom", offset: -14 }} /><YAxis type="number" tick={{ fontSize: 11 }} width={72} label={{ value: "Amplitude (unit unspecified)", angle: -90, position: "insideLeft", style: { textAnchor: "middle" } }} /><Tooltip labelFormatter={(value) => `${Number(value).toFixed(3)} ${timeUnit === "seconds" ? "s" : "samples"}`} formatter={(value) => [Number(value).toPrecision(5), "Raw amplitude"]} /><Line type="linear" dataKey="amplitude" name={label} stroke={channel.channel_index === 0 ? "#2563eb" : "#d97706"} strokeWidth={1.25} dot={false} isAnimationActive={false} connectNulls={false} /></LineChart></ResponsiveChartContainer></div></section>;
}
function Header({ title, detail }: { title: string; detail: string }) { return <><h1 className="text-2xl font-bold tracking-tight text-[#172033]">{title}</h1><p className="mt-2 max-w-3xl text-sm leading-6 text-slate-600">{detail}</p></>; }
function Empty({ message }: { message: string }) { return <p className="mt-5 rounded-xl border border-dashed border-slate-300 bg-white p-6 text-center text-sm text-slate-500">{message}</p>; }
function CountCard({ title, count, statusMessage }: { title: string; count: number | null; statusMessage?: string }) { return <div className="rounded-2xl border border-slate-200 bg-white p-5"><p className="text-sm text-slate-600">{title}</p><p className="mt-2 text-3xl font-semibold text-[#172033]">{count ?? (statusMessage ? "Unavailable" : "—")}</p>{statusMessage && <p className="mt-1 text-xs text-slate-500">{statusMessage}</p>}</div>; }
function AnalysisSummary({ analysis, recording }: { analysis: PersistentAnalysis; recording?: PersistentRecording }) {
  const sourceMetadata = recording?.provenance?.source_metadata;
  const model = analysis.model_metadata ?? {};
  const processing = analysis.processing_metadata ?? {};
  const trialSummaries = (analysis.trials ?? []).map((trial) => (trial as { summary?: unknown }).summary).filter((summary): summary is Record<string, unknown> => Boolean(summary && typeof summary === "object"));
  const countPairs = trialSummaries.map((summary) => {
    const counts = summary.predicted_epoch_counts;
    if (!counts || typeof counts !== "object") return undefined;
    const { ADHD, Control } = counts as Record<string, unknown>;
    if (typeof ADHD !== "number" || typeof Control !== "number" || !Number.isFinite(ADHD) || !Number.isFinite(Control)) return undefined;
    return { ADHD, Control };
  });
  const aggregate = countPairs.length > 0 && countPairs.every((counts) => counts !== undefined)
    ? countPairs.reduce((total, counts) => ({ ADHD: total.ADHD + counts!.ADHD, Control: total.Control + counts!.Control }), { ADHD: 0, Control: 0 })
    : null;
  const voteLabel = trialSummaries.length > 1 ? "Analysis-wide epoch vote" : "Trial epoch vote";
  const epochVote = aggregate ? `${aggregate.ADHD === aggregate.Control ? "Tie" : aggregate.ADHD > aggregate.Control ? "ADHD" : "Control"} · ${aggregate.ADHD} ADHD / ${aggregate.Control} Control epoch labels` : "Unavailable";
  const missingHistory = analysis.history_compatibility === "incomplete" ? <p className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">This saved history record is incomplete. {analysis.missing_fields?.length ? `Missing fields: ${analysis.missing_fields.join(", ")}. ` : "Some result fields were not persisted. "}{analysis.unsupported_fields?.length ? `Unsupported legacy fields: ${analysis.unsupported_fields.join(", ")}. ` : ""}{analysis.recorded_error?.detail ? String(analysis.recorded_error.detail) : "Fields without saved values are shown as unavailable."}</p> : null;
  return <div className="mt-5 space-y-4 rounded-2xl border border-slate-200 bg-white p-5">
    <div className="flex flex-wrap items-center justify-between gap-3"><div><p className="text-xs uppercase tracking-wide text-slate-500">Research model prediction</p><h2 className="mt-1 text-2xl font-bold">{analysis.predicted_class ?? "No recording-level class"}</h2></div><span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium">{analysis.status}</span></div>
    {missingHistory}
    <dl className="grid gap-3 rounded-xl bg-slate-50 p-4 text-sm sm:grid-cols-2 lg:grid-cols-3"><MetaItem label="Selected recording" value={recording?.original_filename ?? analysis.recording_id} /><MetaItem label="Source dataset group" value={recording ? datasetGroup(recording) ?? "Not identified from filename" : "Recording metadata unavailable"} /><MetaItem label="Task / storage slot" value={typeof sourceMetadata?.task_index === "number" ? `Cell ${sourceMetadata.task_index} · slot ${typeof sourceMetadata.storage_slot === "number" ? sourceMetadata.storage_slot : "unknown"}` : "Not supplied"} /><MetaItem label="Sampling frequency" value={recording?.sampling_rate_hz ? `${recording.sampling_rate_hz} Hz` : `${String(processing.sampling_rate_hz ?? "Unknown")} Hz`} /><MetaItem label="Epochs processed" value={String(processing.epoch_count ?? "Not supplied")} /><MetaItem label="Checkpoint" value={String(model.checkpoint_filename ?? model.artifact_type ?? "Not supplied")} /></dl>
    <p className="text-sm text-slate-600">{analysis.adhd_probability == null ? "Recording-level model scores were not persisted." : analysis.control_probability == null ? `ADHD model score: ${analysis.adhd_probability.toFixed(4)} · Control score not persisted.` : `Arithmetic mean of epoch softmax outputs · ADHD model score: ${analysis.adhd_probability.toFixed(4)} · Control model score: ${analysis.control_probability.toFixed(4)}${analysis.threshold == null ? "" : ` · ADHD threshold: ${analysis.threshold}`}`}</p>
    <p className="text-sm text-slate-600">{voteLabel}: <strong>{epochVote}</strong></p>
    {analysis.threshold != null && <p className="text-xs leading-5 text-slate-600">When the API returns a recording-level score, its class applies the {analysis.threshold} ADHD threshold to the mean ADHD score for one continuous trial. The epoch vote counts individually thresholded epoch labels across the analyzed trial or trials; a tie has no majority class.</p>}
  </div>;
}
