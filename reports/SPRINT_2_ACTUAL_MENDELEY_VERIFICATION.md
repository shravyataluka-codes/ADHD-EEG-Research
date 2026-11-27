# Sprint 2 — Actual Mendeley MATLAB Dataset Verification

## Scope and method

This verification used the four original files in the user's local `EEG` directory and the existing `api.app.ingestion.mat_reader` implementation. The originals were read only. No synthetic MATLAB fixture, model retraining, weight change, or existing workspace-file edit was used. The persistent-route check used the actual original file bytes, a temporary local file store, and an isolated repository stub; it did not connect to or modify the configured application database.

MAT structures were independently inspected with SciPy for exhaustive task/slot checks and then selected recordings were extracted with the application reader. The existing checkpoint was loaded read-only and its normal compatibility and preprocessing functions were applied to the two selected recordings.

## MATLAB file and variable inventory

All four headers identify classic MATLAB 5.0 MAT files (`mat_v5` according to the ingestion detector), platform `PCWIN64`, with MAT header version field `1.0`. The file creation timestamp in each header is below; this is MAT-file header metadata and does not identify the MATLAB desktop release used to author the files.

| Source file | MATLAB header timestamp | Public top-level variable | Top-level shape/type | Task-cell shape / inner type | Task-slot counts (cells 1–11) |
|---|---|---|---|---|---|
| FADHD.mat | Thu Jan 5 18:17:14 2023 | `FADHD` | 1×11 object/cell array | Each cell is numeric float64 `[11, samples, 2]` | 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11 |
| FC.mat | Thu Jan 5 18:17:19 2023 | `FC` | 1×11 object/cell array | Each cell is numeric float64 `[13, samples, 2]` | 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13 |
| MADHD.mat | Thu Jan 5 20:17:44 2023 | `MADHD` | 1×11 object/cell array | Each cell is numeric float64 `[27, samples, 2]` | 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27 |
| MC.mat | Thu Jan 5 20:17:50 2023 | `MC` | 1×11 object/cell array | Each cell is numeric float64 `[29, samples, 2]` | 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29 |

Each file has exactly one public variable. The application inspection function reports that variable as `numeric_array` with dtype `object`, shape `[1,11]`, 11 elements, and as the unique task-cell candidate; the actual object array is the outer MATLAB cell container. Its 11 entries each contain a regular numeric 3D array, not nested per-slot cells.

| Task cell | Actual shape in each file (slots × samples × channel slots) | Samples | Duration at 256 Hz | Mendeley task / published channel pair |
|---:|---|---:|---:|---|
| 1 | `[file slot count, 7680, 2]` | 7,680 | 30 s | Eyes-open baseline 1; Cz, F4 |
| 2 | `[file slot count, 5120, 2]` | 5,120 | 20 s | Eyes-closed 1; Cz, F4 |
| 3 | `[file slot count, 5120, 2]` | 5,120 | 20 s | Eyes-open 1; Cz, F4 |
| 4 | `[file slot count, 11520, 2]` | 11,520 | 45 s | Cognitive challenge; Cz, F4 |
| 5 | `[file slot count, 3840, 2]` | 3,840 | 15 s | Pre-Omni harmonic baseline; Cz, F4 |
| 6 | `[file slot count, 7680, 2]` | 7,680 | 30 s | Omni harmonic assessment; Cz, F4 |
| 7 | `[file slot count, 7680, 2]` | 7,680 | 30 s | Eyes-open baseline 2; O1, F4 |
| 8 | `[file slot count, 5120, 2]` | 5,120 | 20 s | Eyes-closed 2; O1, F4 (published duration says 30 s) |
| 9 | `[file slot count, 5120, 2]` | 5,120 | 20 s | Eyes-open 2; O1, F4 (published duration says 30 s) |
| 10 | `[file slot count, 11520, 2]` | 11,520 | 45 s | Eyes-closed; F3, F4 |
| 11 | `[file slot count, 11520, 2]` | 11,520 | 45 s | Eyes-closed; Fz, F4 |

The channel dimension is consistently two in all 44 task arrays. The source files contain no channel-name or per-cell channel-mapping variable, so the physical channel identities cannot be independently decoded from the array bytes. The task-specific electrode pairs above come from the [primary Mendeley dataset record](https://data.mendeley.com/datasets/6k4g25fhzg/1), not embedded MATLAB labels. Thus array-column slots are represented consistently; physical channel mapping is documented by task externally, not stored in these MAT variables. Slot 1's intended electrode changes across tasks, while the published mapping identifies F4 as slot 2 for all tasks.

## Recording quality and structural comparison

- All four files have the same 1×11 outer layout, 3D numeric task-array form, float64 samples, 2 channel slots, and the same task sample lengths.
- Slot counts are constant across all 11 tasks within each file, but differ by file: FADHD 11, FC 13, MADHD 27, MC 29. These are storage positions, not verified participant identities.
- Every one of the 880 stored slot recordings was checked for empty arrays and non-finite values. No task cell or storage slot was empty, malformed, or non-finite; no NaN or ±Inf samples were present.
- FADHD storage slot 7 has a constant channel slot 2 in all 11 tasks: its only unique value is `1.0` and its range is zero. Channel slot 1 varies. This is consistent with the documented corrupted female-ADHD slot; it was excluded from selected verification and is not renumbered.
- The actual task 8 and 9 lengths are 5,120 samples (20 s), while the Mendeley record specifies 30 s. This mismatch appears identically in all four files.

## Cell 1 extraction check

The selected source was Cell 1, one-based storage slot 1, for both files. Slot 1 is a storage-array position only; it is not asserted to identify a named participant. FADHD slot 7 was explicitly excluded.

| Source | MATLAB variable | Cell | Storage slot | Ingestion result | Extracted dimensions | Rate / finite check | Source comparison |
|---|---|---:|---:|---|---|---|---|
| FADHD.mat | `FADHD` | 1 | 1 | `mat_v5`, `7680×2` | 7,680×2 | 256 Hz; all finite | `array_equal=True`, max absolute difference `0.0`; SHA-256 `56f17aa1a8077bc16743f50bebba04e12b80dc54fe0f3c4d24d536030f3f677d` for both source and extracted array |
| FC.mat | `FC` | 1 | 1 | `mat_v5`, `7680×2` | 7,680×2 | 256 Hz; all finite | `array_equal=True`, max absolute difference `0.0`; SHA-256 `9ceffb9461e6b628199b1de5433cdc8b9c31670238895bb2454c444bd3ec2d6a` for both source and extracted array |

Both output arrays preserve both original channel columns in order. Application metadata records `task_index=1`, `storage_slot=1`, selected task shape, selected 2D shape, and rate validation. Channel names and signal units remain unknown, as they are absent from the source file.

## Application ingestion and persistence routes

The existing MAT inspection and persistent recording route functions were invoked on the actual FADHD.mat and FC.mat bytes. Both inspections returned `mat_v5` and the expected sole task-cell candidate. Both uploads returned metadata for `7680×2`, two channels, 256 Hz, 30 seconds, task 1, slot 1. The original file bytes were saved into temporary local storage, metadata was stored in a temporary in-memory repository, persistent reload re-parsed the stored file successfully, and waveform retrieval returned both channels with 7,680 source samples each and 1,920 display points each.

This was an in-process route-function verification with an explicitly supplied authenticated-user object and test storage/repository. It verifies actual-data route logic and round-trip storage, but it does not establish live HTTP authentication, the configured MongoDB persistence, or browser UI submission.

Live HTTP checks were blocked: the shell sandbox denied localhost socket access. A FastAPI `TestClient` attempt stalled while entering app lifespan on Windows and was interrupted. The Chrome UI was already open and authenticated, but the desktop control API returned `coordinate input geometry is unavailable`, so no upload was submitted through the UI. Therefore the authenticated HTTP and interactive UI workflow are **not passed**.

## Checkpoint compatibility

The existing checkpoint at `results/deep_learning/cell_01/final_fusion/run_20261116T092136Z/final_fusion_checkpoint.pt` loaded without modification. It declares artifact type `final_cell1_transformer_handcrafted_fusion`, model input of 2 channels × 1,024 samples, 256 Hz, and four-second epochs. The embedded preprocessing specifies a 0.5–40 Hz fourth-order Butterworth filter, zero-phase `sosfiltfilt`, one-second edge trimming, and non-overlapping epochs. It lists selected cells `[1, 5, 6, 7, 11]` and excludes FADHD slot 7.

For both verified Cell 1 recordings, the compatibility checker returned no errors. Existing checkpoint preprocessing produced 7 finite epochs of shape `[7, 1024, 2]`, with zero rejected epochs. Cell 1 therefore meets the checkpoint's technical input requirements.

Other tasks have two channels and at least 3,840 samples, enough length for the generic six-second trim-plus-epoch minimum. However, checkpoint metadata lists only selected training cells `[1, 5, 6, 7, 11]`; the channel pair also changes across tasks, and cells 8/9 have the duration discrepancy noted above. No model processing or inference was performed on the other cells, and they are not certified as checkpoint-compatible by this verification.

## Failed or blocked checks

1. Live authenticated HTTP workflow: blocked by sandbox localhost socket denial; the Windows `TestClient` lifespan attempt stalled. Not claimed passed.
2. Browser UI upload: blocked by desktop automation input failure. Not claimed passed.
3. Physical electrode names from the MAT variables: unavailable in the source structure; task channel pairs rely on the Mendeley documentation.
4. Checkpoint compatibility for tasks other than Cell 1: not verified; no inference was run on them.

## Provenance distinction

All dataset counts, shapes, quality findings, extraction comparisons, and round-trip route payloads in this report came from the actual local originals. No synthetic MATLAB fixtures were used. Compatibility findings came from loading the existing checkpoint and applying the existing compatibility/preprocessing code. The live UI and authenticated deployment path remain code-inspection / blocked checks as stated above.
