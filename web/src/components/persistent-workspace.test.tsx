import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { PersistentRecording, WaveformData } from "@/lib/workspace-api";
import { PersistentWorkspace } from "@/components/persistent-workspace";

const api = vi.hoisted(() => ({
  listRecordings: vi.fn(),
  listAnalyses: vi.fn(),
  loadRecording: vi.fn(),
  getWaveform: vi.fn(),
  inspectMat: vi.fn(),
  uploadRecording: vi.fn(),
  removeRecording: vi.fn(),
  downloadRecording: vi.fn(),
  analyzePersistentRecording: vi.fn(),
  getAnalysis: vi.fn(),
  getExplanation: vi.fn(),
  getReportAvailability: vi.fn(),
  downloadAnalysisReport: vi.fn(),
}));

vi.mock("@/lib/workspace-api", () => api);
vi.mock("@/components/charts/responsive-chart-container", () => ({
  ResponsiveChartContainer: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));
vi.mock("recharts", () => {
  const passthrough = ({ children }: { children?: React.ReactNode }) => <>{children}</>;
  return Object.fromEntries(["Bar", "BarChart", "CartesianGrid", "Cell", "Line", "LineChart", "ReferenceLine", "Tooltip", "XAxis", "YAxis"].map((name) => [name, passthrough]));
});

const recording: PersistentRecording = {
  recording_id: "actual-recording",
  original_filename: "FC.mat",
  file_format: "mat",
  n_channels: 2,
  n_samples: 7680,
  sampling_rate_hz: 256,
  duration_seconds: 30,
  provenance: { source: "mat_v5", source_metadata: { task_index: 1, storage_slot: 1 } },
};
const waveform: WaveformData = {
  recording_id: "actual-recording",
  trial_index: null,
  time_axis_unit: "seconds",
  sampling_rate_hz: 256,
  time_axis_note: "Time axis in seconds.",
  downsampling_note: "Display downsampling applied.",
  channels: [0, 1].map((channel_index) => ({
    channel_index,
    channel_name: null,
    time_values: [0, 1 / 256],
    amplitude_values: [0.2 + channel_index, 0.3 + channel_index],
    n_original_samples: 7680,
    stride: 4,
  })),
};

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("PersistentWorkspace signal inspection", () => {
  it("inspects and uploads a MATLAB recording through the persistent workflow", async () => {
    api.listRecordings.mockResolvedValue({ recordings: [], total_count: 0 });
    api.listAnalyses.mockResolvedValue({ analyses: [], total_count: 0 });
    api.inspectMat.mockResolvedValue({
      format: "mat_v5",
      variables: [{ name: "FC", type: "numeric", shape: [7680, 2] }],
      numeric_candidates: ["FC"],
      task_cell_candidates: [],
    });
    api.uploadRecording.mockResolvedValue({ recording_id: "new-mat-recording", validation: { warnings: [] } });
    const file = new File(["matlab data"], "FC.mat", { type: "application/octet-stream" });

    render(<PersistentWorkspace tab="Recordings" onNavigate={() => undefined} />);
    await userEvent.upload(screen.getByLabelText("MATLAB EEG file (.mat)"), file);
    await userEvent.click(screen.getByRole("button", { name: "Inspect MAT structure" }));
    await screen.findByLabelText("MAT variable");
    await userEvent.click(screen.getByRole("button", { name: "Upload recording" }));

    expect(api.inspectMat).toHaveBeenCalledWith(file);
    expect(api.uploadRecording).toHaveBeenCalledWith(file, undefined, undefined, undefined, "FC");
    expect(await screen.findByRole("status")).toHaveTextContent("Upload confirmed");
  });

  it("loads the stored waveform and renders both documented channel names and source metadata", async () => {
    api.listRecordings.mockResolvedValue({ recordings: [recording], total_count: 1 });
    api.listAnalyses.mockResolvedValue({ analyses: [], total_count: 0 });
    api.loadRecording.mockResolvedValue({ recording_id: recording.recording_id, loaded: true });
    api.getWaveform.mockResolvedValue(waveform);

    render(<PersistentWorkspace tab="Signal inspection" onNavigate={() => undefined} />);
    await screen.findByRole("option", { name: "FC.mat" });
    await userEvent.click(screen.getByRole("button", { name: "Load signal" }));

    expect(await screen.findByRole("img", { name: "Raw EEG waveform for Cz" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Raw EEG waveform for F4" })).toBeInTheDocument();
    expect(screen.getByText("Control")).toBeInTheDocument();
    expect(screen.getByText("Mendeley dataset documentation for Cell 1 (Cz, F4)")).toBeInTheDocument();
    expect(screen.getByText(/array slot; not a verified participant ID/)).toBeInTheDocument();
    expect(screen.getAllByText(/7,680 original samples in this view · 2 display points/)).toHaveLength(2);
    expect(api.loadRecording).toHaveBeenCalledWith(recording.recording_id);
    expect(api.getWaveform).toHaveBeenCalledWith(recording.recording_id, 0, undefined, undefined);
  });
});

describe("PersistentWorkspace model analysis", () => {
  it("renders actual returned prediction values separately from source group metadata", async () => {
    api.listRecordings.mockResolvedValue({ recordings: [{ ...recording, original_filename: "FADHD.mat" }], total_count: 1 });
    api.listAnalyses.mockResolvedValue({ analyses: [], total_count: 0 });
    api.analyzePersistentRecording.mockResolvedValue({
      analysis_id: "actual-fadhd-cell1-analysis",
      recording_id: recording.recording_id,
      status: "ok",
      predicted_class: "ADHD",
      adhd_probability: 0.7066822648048401,
      control_probability: 0.2933177053928375,
      threshold: 0.5,
      created_at: "2026-11-27T00:00:00Z",
      model_metadata: { artifact_type: "final_cell1_transformer_handcrafted_fusion", checkpoint_filename: "final_fusion_checkpoint.pt" },
      processing_metadata: { sampling_rate_hz: 256, epoch_count: 7, epoch_samples: 1024 },
      scientific_limitations: [],
      explanation: { status: "available", method: "joint_integrated_gradients", target: "ADHD-vs-Control logit margin (ADHD logit minus Control logit)", integration_steps: 128, trials: [] },
      trials: [{ summary: { valid_epoch_count: 7, predicted_epoch_counts: { Control: 1, ADHD: 6 }, majority_vote_class: "ADHD", mean_probabilities: { Control: 0.2933177053928375, ADHD: 0.7066822648048401 } } }],
    });

    render(<PersistentWorkspace tab="Analysis" onNavigate={() => undefined} />);
    await screen.findByRole("option", { name: "FADHD.mat" });
    await userEvent.click(screen.getByRole("button", { name: "Start analysis" }));

    expect(await screen.findByRole("heading", { name: "ADHD" })).toBeInTheDocument();
    expect(screen.getByText("ADHD", { selector: "dd" })).toBeInTheDocument();
    expect(screen.getByText("FADHD.mat", { selector: "dd" })).toBeInTheDocument();
    expect(screen.getByText("7")).toBeInTheDocument();
    expect(screen.getByText("final_fusion_checkpoint.pt")).toBeInTheDocument();
    expect(screen.getByText(/ADHD model score: 0\.7067/)).toBeInTheDocument();
    expect(screen.getByText(/6 ADHD \/ 1 Control epoch labels/)).toBeInTheDocument();
  });

  it("aggregates epoch votes across trials and labels them as analysis-wide", async () => {
    api.listRecordings.mockResolvedValue({ recordings: [recording], total_count: 1 });
    api.listAnalyses.mockResolvedValue({ analyses: [], total_count: 0 });
    api.analyzePersistentRecording.mockResolvedValue({
      analysis_id: "multi-trial-analysis", recording_id: recording.recording_id,
      status: "ok", predicted_class: "ADHD", adhd_probability: 0.6,
      control_probability: 0.4, threshold: 0.5, created_at: "2026-11-27T00:00:00Z",
      model_metadata: {}, processing_metadata: {}, scientific_limitations: [],
      explanation: { status: "available" },
      trials: [
        { summary: { predicted_epoch_counts: { ADHD: 6, Control: 1 } } },
        { summary: { predicted_epoch_counts: { ADHD: 2, Control: 5 } } },
      ],
    });

    render(<PersistentWorkspace tab="Analysis" onNavigate={() => undefined} />);
    await screen.findByRole("option", { name: "FC.mat" });
    await userEvent.click(screen.getByRole("button", { name: "Start analysis" }));

    expect(await screen.findByText(/Analysis-wide epoch vote/, { selector: "p" })).toHaveTextContent("ADHD · 8 ADHD / 6 Control epoch labels");
    expect(screen.queryByText(/6 ADHD \/ 1 Control epoch labels/)).not.toBeInTheDocument();
  });

  it("shows missing vote counts and scores as unavailable instead of zero", async () => {
    api.listRecordings.mockResolvedValue({ recordings: [recording], total_count: 1 });
    api.listAnalyses.mockResolvedValue({ analyses: [], total_count: 0 });
    api.analyzePersistentRecording.mockResolvedValue({
      analysis_id: "missing-counts-analysis", recording_id: recording.recording_id,
      status: "legacy", predicted_class: null, adhd_probability: null,
      control_probability: null, threshold: null, created_at: "2026-11-27T00:00:00Z",
      model_metadata: null, processing_metadata: null, scientific_limitations: null,
      explanation: null, history_compatibility: "incomplete", missing_fields: ["predicted_epoch_counts"],
      trials: [{ summary: {} }],
    });

    render(<PersistentWorkspace tab="Analysis" onNavigate={() => undefined} />);
    await screen.findByRole("option", { name: "FC.mat" });
    await userEvent.click(screen.getByRole("button", { name: "Start analysis" }));

    expect(await screen.findByText(/Trial epoch vote/, { selector: "p" })).toHaveTextContent("Unavailable");
    expect(screen.getByText(/Missing fields: predicted_epoch_counts/)).toBeInTheDocument();
    expect(screen.getByText(/Recording-level model scores were not persisted/)).toBeInTheDocument();
  });
});

describe("PersistentWorkspace research reports", () => {
  it("keeps repeated analyses selectable and downloads a report for the selected saved analysis", async () => {
    const savedAnalysis = (analysis_id: string, created_at: string) => ({
      analysis_id, recording_id: recording.recording_id, status: "ok", predicted_class: "Control",
      adhd_probability: 0.2, control_probability: 0.8, threshold: 0.5, created_at,
      model_metadata: {}, processing_metadata: {}, scientific_limitations: [],
      explanation: { status: "available" as const }, trials: [],
    });
    api.listRecordings.mockResolvedValue({ recordings: [recording], total_count: 1 });
    api.listAnalyses.mockResolvedValue({ analyses: [
      savedAnalysis("analysis-repeat-2", "2026-11-27T02:00:00Z"),
      savedAnalysis("analysis-repeat-1", "2026-11-27T01:00:00Z"),
    ], total_count: 2 });
    api.getReportAvailability.mockResolvedValue({ analysis_id: "analysis-repeat-2", recording_available: true, explanation_available: true, prediction_available: true });
    api.downloadAnalysisReport.mockResolvedValue(new Blob(["pdf"]));
    const oldCreate = URL.createObjectURL;
    const oldRevoke = URL.revokeObjectURL;
    URL.createObjectURL = vi.fn(() => "blob:report");
    URL.revokeObjectURL = vi.fn();

    render(<PersistentWorkspace tab="Reports" onNavigate={() => undefined} />);
    const select = await screen.findByRole("combobox", { name: "Saved analysis" });
    expect(select.querySelectorAll("option")).toHaveLength(2);
    expect(await screen.findByText("Persisted explanation: available")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Generate and download PDF" }));
    expect(api.downloadAnalysisReport).toHaveBeenCalledWith("analysis-repeat-2");

    URL.createObjectURL = oldCreate;
    URL.revokeObjectURL = oldRevoke;
  });
});
