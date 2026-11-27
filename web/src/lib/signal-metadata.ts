import type { PersistentRecording } from "@/lib/workspace-api";

const MENDELEY_GROUPS: Record<string, "ADHD" | "Control"> = {
  FADHD: "ADHD",
  MADHD: "ADHD",
  FC: "Control",
  MC: "Control",
};

export function datasetGroup(recording: PersistentRecording): "ADHD" | "Control" | null {
  if (recording.file_format?.toLowerCase() !== "mat") return null;
  const sourceName = recording.original_filename.split(/[\\/]/).pop() ?? "";
  const match = /^(FADHD|MADHD|FC|MC)\.mat$/i.exec(sourceName);
  return match ? MENDELEY_GROUPS[match[1].toUpperCase()] : null;
}

export function isDocumentedCellOne(recording: PersistentRecording): boolean {
  const source = recording.provenance?.source_metadata;
  return datasetGroup(recording) !== null &&
    recording.file_format?.toLowerCase() === "mat" &&
    source?.task_index === 1 &&
    recording.n_channels === 2;
}

export function channelDisplayName(recording: PersistentRecording, channelIndex: number): string {
  if (isDocumentedCellOne(recording)) {
    if (channelIndex === 0) return "Cz";
    if (channelIndex === 1) return "F4";
  }
  return `Channel Slot ${channelIndex + 1}`;
}

export function channelMappingSource(recording: PersistentRecording): string {
  return isDocumentedCellOne(recording)
    ? "Mendeley dataset documentation for Cell 1 (Cz, F4)"
    : "No verified physical channel mapping for this recording";
}
