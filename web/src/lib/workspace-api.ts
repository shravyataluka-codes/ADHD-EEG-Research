import { authenticatedFetch } from "@/lib/api";

export interface PersistentRecording {
  recording_id: string;
  original_filename: string;
  file_format?: string;
  file_size?: number;
  sampling_rate_hz?: number | null;
  n_channels?: number;
  n_samples?: number;
  n_trials?: number | null;
  dimensions?: number[];
  duration_seconds?: number | null;
  import_status?: string;
  created_at?: string;
  validation?: { warnings?: string[]; errors?: string[] };
  channel_names?: string[] | null;
  provenance?: { source?: string; source_metadata?: Record<string, unknown> };
}

export interface MatInspection {
  format: string;
  variables: Array<{ name: string; type: string; dtype?: string; shape?: number[]; is_numeric?: boolean; n_elements?: number }>;
  numeric_candidates: string[];
  task_cell_candidates: string[];
}

export interface PersistentAnalysis {
  analysis_id: string;
  recording_id: string;
  status: string;
  predicted_class: string | null;
  adhd_probability: number | null;
  control_probability: number | null;
  threshold: number | null;
  created_at: string;
  model_metadata: Record<string, unknown> | null;
  processing_metadata: Record<string, unknown> | null;
  scientific_limitations: string[] | null;
  explanation: { status: "available" | "unavailable"; method?: string | null; target?: string | null; integration_steps?: number | null; trials?: Record<string, unknown>[]; failure_reason?: string | null } | null;
  trials: Record<string, unknown>[] | null;
  history_compatibility?: "incomplete";
  missing_fields?: string[];
  unsupported_fields?: string[];
  recorded_error?: Record<string, unknown> | null;
}

export interface WaveformData {
  recording_id: string;
  trial_index: number | null;
  time_axis_unit: "seconds" | "sample_index";
  sampling_rate_hz: number | null;
  time_axis_note: string;
  downsampling_note: string;
  channels: Array<{
    channel_index: number;
    channel_name: string | null;
    time_values: number[];
    amplitude_values: number[];
    n_original_samples: number;
    stride: number;
  }>;
}

async function readResponse<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await authenticatedFetch(path, init);
  if (!response.ok) {
    let detail = "";
    try {
      const body = await response.json() as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
      else if (body.detail && typeof body.detail === "object" && "detail" in body.detail && typeof body.detail.detail === "string") detail = body.detail.detail;
    } catch { /* retain the status message */ }
    throw new Error(detail || `Request failed (HTTP ${response.status}).`);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export async function listRecordings() {
  return readResponse<{ recordings: PersistentRecording[]; total_count: number }>("/api/v2/recordings/persistent?limit=100");
}

export async function inspectMat(file: File) {
  const form = new FormData();
  form.append("file", file);
  return readResponse<MatInspection>("/api/v2/recordings/inspect-mat", { method: "POST", body: form });
}

export async function uploadRecording(file: File, samplingRate?: number, taskIndex?: number, storageSlot?: number, variableName?: string) {
  const form = new FormData();
  form.append("file", file);
  if (Number.isFinite(samplingRate)) form.append("sampling_rate_hz", String(samplingRate));
  if (Number.isInteger(taskIndex)) form.append("task_index", String(taskIndex));
  if (Number.isInteger(storageSlot)) form.append("storage_slot", String(storageSlot));
  if (variableName) form.append("variable_name", variableName);
  return readResponse<PersistentRecording>("/api/v2/recordings/persistent/upload", { method: "POST", body: form });
}

export async function loadRecording(id: string) {
  return readResponse<{ recording_id: string; loaded: boolean }>(`/api/v2/recordings/persistent/${encodeURIComponent(id)}/load`, { method: "POST" });
}

export async function removeRecording(id: string) {
  return readResponse<void>(`/api/v2/recordings/persistent/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export async function downloadRecording(id: string) {
  const response = await authenticatedFetch(`/api/v2/recordings/persistent/${encodeURIComponent(id)}/download`);
  if (!response.ok) throw new Error(`Download failed (HTTP ${response.status}).`);
  return response.blob();
}

export async function analyzePersistentRecording(id: string) {
  return readResponse<PersistentAnalysis>(`/api/v2/analyses/persistent/recordings/${encodeURIComponent(id)}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ include_explanation: true }),
  });
}

export async function listAnalyses() {
  return readResponse<{ analyses: PersistentAnalysis[]; total_count: number }>("/api/v2/analyses/persistent?limit=100");
}

export async function getAnalysis(id: string) {
  return readResponse<PersistentAnalysis>(`/api/v2/analyses/persistent/${encodeURIComponent(id)}`);
}

export async function getExplanation(id: string) {
  return readResponse<Record<string, unknown>>(`/api/v2/analyses/persistent/${encodeURIComponent(id)}/explanation`);
}

export async function getReportAvailability(id: string) {
  return readResponse<{ analysis_id: string; recording_available: boolean; explanation_available: boolean; prediction_available: boolean }>(
    `/api/v2/analyses/persistent/${encodeURIComponent(id)}/report/availability`,
  );
}

export async function downloadAnalysisReport(id: string) {
  const response = await authenticatedFetch(`/api/v2/analyses/persistent/${encodeURIComponent(id)}/report`);
  if (!response.ok) {
    let detail = "";
    try {
      const payload = await response.json() as { detail?: unknown };
      if (typeof payload.detail === "string") detail = payload.detail;
    } catch { /* use a safe status message */ }
    throw new Error(detail || `Report download failed (HTTP ${response.status}).`);
  }
  return response.blob();
}

export async function getWaveform(id: string, trialIndex = 0, startSeconds?: number, endSeconds?: number) {
  const query = new URLSearchParams({ trial_index: String(trialIndex), max_points: "2000" });
  if (startSeconds !== undefined) query.set("start_s", String(startSeconds));
  if (endSeconds !== undefined) query.set("end_s", String(endSeconds));
  return readResponse<WaveformData>(`/api/v2/recordings/persistent/${encodeURIComponent(id)}/waveform?${query.toString()}`);
}
