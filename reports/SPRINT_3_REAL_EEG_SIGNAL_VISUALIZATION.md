# Sprint 3 — Real EEG Signal Visualization

## Completion summary

Completed the signal-inspection workflow using the existing Firebase-authenticated persistent recording API and Recharts UI. No endpoint, storage architecture, inference behavior, scientific preprocessing, or model artifacts were added or changed.

## Data flow

1. In **Recordings**, the user selects a MATLAB file and uses the existing MAT structure inspection flow.
2. The user selects the MATLAB variable, one-based task/cell, one-based storage slot, and sampling rate, then uploads through the existing persistent upload endpoint.
3. In **Signal inspection**, the UI loads the selected persisted recording through the existing authenticated retrieval path and requests its waveform from the existing persistent waveform endpoint.
4. The backend re-reads the stored original bytes and returns the raw samples plus a documented visualization-only stride. The frontend plots these returned values without filtering or normalization.

## Implemented

- Source group is shown as dataset metadata for only the recognized original files (`FADHD.mat`, `FC.mat`, `MADHD.mat`, `MC.mat`). It is labeled as a source group, never as model output.
- Cell 1 with two channels from a recognized source file is labeled **Cz** and **F4**, using the dataset documentation. Other tasks and unrecognized sources remain labeled by channel slot.
- The metadata panel shows the MATLAB filename, source group, selected cell, storage-slot index, channel count, original samples per trial, sampling frequency, duration, and channel-mapping source. It states that a storage slot is not a verified participant ID.
- Each chart shows its channel name, sampling frequency, duration, time axis in seconds when the rate is known, neutral amplitude labeling with units unspecified, original source samples in the selected view, display point count, and stride.
- Empty and malformed waveform responses surface an alert instead of a blank chart. Existing upload, retrieval, authentication, and API error paths remain in use.
- FADHD storage slot 7 was not selected, renumbered, or changed.

## Files changed by Sprint 3

- `web/src/components/persistent-workspace.tsx` — metadata, approved Cell 1 labels, chart annotations, and waveform-response validation.
- `web/src/lib/signal-metadata.ts` — source-group and documented-channel mapping rules.
- `web/src/lib/signal-metadata.test.ts` — mapping and scope tests.
- `web/src/components/persistent-workspace.test.tsx` — signal-inspection rendering test.
- `reports/SPRINT_3_REAL_EEG_SIGNAL_VISUALIZATION.md` — this report.

No backend files were changed. Before Sprint 3, `git status --short` showed the pre-existing untracked paths `ADHD-EEG-Research/`, `PHASE2.diff`, `docs/MODEL_INTEGRATION_SPEC(1).md`, `docs/PHASE5_FRONTEND.md`, `docs/SPRINT_7_COMPLETION_AND_DATASET_TRANSITION.md`, `docs/pre_sprint_6.md`, `reports/COMPLETE_PROJECT_TECHNICAL_AUDIT.md`, `reports/EXPO_RUNTIME_VERIFICATION.md`, and `reports/project_audit/`. They were left untouched. The current HEAD was `64c30da` on `feature/drushti-detect-platform`; there were no tracked modifications at the start of this Sprint 3 work.

## Verification results

### Unit and UI component tests

- `cd web; npm test` — **passed**, 12 test files, 32 tests.
- The new mapping unit tests verify dataset groups, Cell 1 Cz/F4 mapping, and that mapping is not applied to other cells, formats, or unrecognized filenames.
- The new component test verifies the existing persistent retrieval calls are used and both channel charts and requested metadata are rendered. It uses a mocked API response; it is not a browser test against a live backend.

### Backend unit tests

- `python -m pytest api/tests/ingestion/test_visualization.py api/tests/test_persistent_route_dispatch.py -q` — **passed**, 35 tests in 4.66 seconds.
- `npx tsc --noEmit` from `web/` — **passed**.
- `npm run lint -- --no-warn-ignored` from `web/` — **passed**.

### Actual MATLAB data verification

The four original files were confirmed accessible in the user-provided Downloads directory and were not copied into the repository. As requested by the test brief, actual selected-data checks were run on `FADHD.mat` and `FC.mat`, Cell 1, storage slot 1:

- MAT inspection recognized each file as `mat_v5` and identified its source variable as a task-cell candidate.
- Existing `read_mat` extraction produced finite arrays of shape `7,680 × 2`, at 256 Hz and 30 seconds.
- Both extracted arrays matched the source arrays exactly (`numpy.testing.assert_array_equal`).
- Existing `get_waveform` output preserved each channel's original order and exact raw display values under stride 4: 7,680 original samples and 1,920 display points per channel.
- Time values matched `sample_index / 256` exactly for the returned display indices.

This is actual-data parser and waveform-function verification. It did not exercise the persistent route function or a live HTTP service with those files.

### Route, live HTTP, and browser verification

- Persistent route dispatch/ownership unit coverage is included in the 35 passing backend tests, but the persistent waveform route was **not** verified against the actual MATLAB bytes.
- A broader backend command (`python -m pytest api/tests/ingestion api/tests/test_phase4_3_storage.py api/tests/test_persistent_route_dispatch.py -q`) stalled after reporting 39% progress in this Windows environment and was interrupted. It produced no complete suite summary.
- **Live HTTP verification:** not performed.
- **Browser verification:** not performed. The UI component was tested with a mocked API response only.

## Startup commands

From the repository root, start the backend in one PowerShell terminal:

```powershell
$env:CORS_ALLOWED_ORIGINS = "http://localhost:3000"
python -m uvicorn api.app.main:app --host 127.0.0.1 --port 8000
```

Start the frontend in another terminal:

```powershell
Set-Location web
Copy-Item .env.example .env.local  # only if .env.local does not already exist
npm ci                            # only needed when dependencies are not installed
npm run dev
```

Sign in at `http://localhost:3000`. Configure `NEXT_PUBLIC_API_BASE_URL` in `web/.env.local` if the API uses another address. Firebase credentials and a working persistent storage/database configuration are required for authenticated persistence.

## Browser verification checklist

1. Sign in and open **Recordings**.
2. Select `FADHD.mat` or `FC.mat`, inspect its MAT structure, choose its task-cell variable, set sampling rate to 256 Hz, task/cell to 1, and storage slot to 1; upload.
3. Confirm the uploaded filename and metadata appear in the recording list. The slot is described as a storage position, not a participant identity.
4. Select **Inspect signal** for the upload, then **Load signal**.
5. Confirm separate Cz and F4 charts, 256 Hz, 30 seconds, 7,680 original samples, and the documented Cell 1 mapping source.
6. Confirm the chart says amplitude units are unspecified and shows its display point count separately from source sample count.
7. Try an unsupported/corrupt MAT file or select no recording; confirm a readable error appears and no fabricated chart is shown.

## Remaining verification limits

The complete backend ingestion test run did not finish, and the actual persistent waveform route, authenticated live HTTP path, and browser workflow remain unverified in this environment. No commit was created.
