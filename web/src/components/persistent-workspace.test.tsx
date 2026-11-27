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
  it("loads the stored waveform and renders both documented channel names and source metadata", async () => {
    api.listRecordings.mockResolvedValue({ recordings: [recording], total_count: 1 });
    api.listAnalyses.mockResolvedValue({ analyses: [], total_count: 0 });
    api.loadRecording.mockResolvedValue({ recording_id: recording.recording_id, loaded: true });
    api.getWaveform.mockResolvedValue(waveform);

    render(<PersistentWorkspace tab="Signal inspection" onNavigate={() => undefined} researchView={false} />);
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
