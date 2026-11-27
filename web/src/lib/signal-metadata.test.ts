import { describe, expect, it } from "vitest";
import type { PersistentRecording } from "@/lib/workspace-api";
import { channelDisplayName, channelMappingSource, datasetGroup, isDocumentedCellOne } from "@/lib/signal-metadata";

function recording(overrides: Partial<PersistentRecording> = {}): PersistentRecording {
  return {
    recording_id: "recording",
    original_filename: "FADHD.mat",
    file_format: "mat",
    n_channels: 2,
    provenance: { source: "mat_v5", source_metadata: { task_index: 1, storage_slot: 1 } },
    ...overrides,
  };
}

describe("documented Mendeley signal metadata", () => {
  it("labels the source group and maps both channels for approved Cell 1 recordings", () => {
    const source = recording();
    expect(datasetGroup(source)).toBe("ADHD");
    expect(isDocumentedCellOne(source)).toBe(true);
    expect(channelDisplayName(source, 0)).toBe("Cz");
    expect(channelDisplayName(source, 1)).toBe("F4");
    expect(channelMappingSource(source)).toContain("dataset documentation");
  });

  it("recognizes Control files without treating source group as a prediction", () => {
    expect(datasetGroup(recording({ original_filename: "FC.mat" }))).toBe("Control");
  });

  it("does not apply Cell 1 mapping to other tasks, formats, or unknown files", () => {
    const taskTwo = recording({ provenance: { source: "mat_v5", source_metadata: { task_index: 2 } } });
    const csv = recording({ original_filename: "FC.csv", file_format: "csv" });
    const renamed = recording({ original_filename: "study.mat" });
    for (const source of [taskTwo, csv, renamed]) {
      expect(isDocumentedCellOne(source)).toBe(false);
      expect(channelDisplayName(source, 0)).toBe("Channel Slot 1");
      expect(channelMappingSource(source)).toContain("No verified");
    }
    expect(datasetGroup(renamed)).toBeNull();
  });
});
