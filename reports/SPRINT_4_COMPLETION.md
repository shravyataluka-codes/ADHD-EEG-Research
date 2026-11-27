# Sprint 4 — Real Model Inference and Integrated Gradients

Date: 2026-11-27

## Outcome

Connected the existing authenticated persistent-recording analysis flow to visible checkpoint and preprocessing metadata, exposed the Integrated Gradients target, and added temporal EEG attribution alongside the existing handcrafted-feature attribution. The existing Cell 1 checkpoint and the canonical `src.inference` / `src.explainability` implementations were reused. No model architecture, weights, preprocessing implementation, persistence architecture, or waveform pipeline was changed.

## Data and model verification

Loaded `results/deep_learning/cell_01/final_fusion/run_20261116T092136Z/final_fusion_checkpoint.pt` with `FinalFusionInference.from_checkpoint` on CPU. The loader accepted artifact type `final_cell1_transformer_handcrafted_fusion`, 40 feature names, and class mapping `Control=0`, `ADHD=1`.

The original local Mendeley MAT files were read with the existing MATLAB reader using Cell 1 / task 1 and storage slot 1. Each selected array was `[7680, 2]`, finite, and sampled at 256 Hz. The checkpoint pipeline applied its saved fourth-order 0.5–40 Hz Butterworth SOS zero-phase filter, one-second edge trim per side, and non-overlapping 1,024-sample epochs. Each recording yielded 7 complete epochs (`[7, 1024, 2]`), no rejected epochs, and a 40-feature row per epoch (`[7, 40]`). No other task cells or storage slots were tested or inferred to be compatible.

| Actual recording | Source group from filename | Epoch model class counts (Control / ADHD) | Recording prediction | Mean ADHD model output | Mean Control model output |
| --- | --- | ---: | --- | ---: | ---: |
| `FADHD.mat`, Cell 1, slot 1 | ADHD | 1 / 6 | ADHD | 0.7066823 | 0.2933177 |
| `FC.mat`, Cell 1, slot 1 | Control | 5 / 2 | Control | 0.2721074 | 0.7278926 |

These are softmax model outputs, not calibrated clinical probabilities. The recording class uses the 0.5 threshold on the arithmetic mean of epoch ADHD outputs. The separate epoch majority vote counts each epoch after its individual 0.5 threshold; a tie has no majority class. Thus the recording-level class is not derived from the source dataset group or from a majority-vote substitute.

## Integrated Gradients verification

Ran the existing joint Integrated Gradients implementation for both recordings with 128 Gauss–Legendre integration steps and its existing zero-valued normalized-input baseline. The explained scalar is the ADHD logit minus the Control logit. The code attributes both the normalized temporal input and normalized handcrafted feature input; it does not attribute the filtering operation.

| Recording | Temporal attribution shape (channel slots × samples) | Handcrafted feature shape | Finite values | Maximum absolute completeness residual |
| --- | ---: | ---: | --- | ---: |
| `FADHD.mat` | `[2, 1024]` | `[40]` | Yes, both branches | 0.007471 |
| `FC.mat` | `[2, 1024]` | `[40]` | Yes, both branches | 0.009813 |

Attribution values describe model behavior for these inputs. They do not establish causation, biomarkers, or clinical validity.

## Route and frontend integration

Exercised the authenticated persistent analysis route function `analyze_persistent_recording` using the actual stored-byte reload path, actual FADHD MATLAB bytes, actual checkpoint, and actual inference/explanation code. In-memory repository and storage doubles were used, and the async thread-pool wrapper was invoked inline. The route function returned `ok`, seven processed epochs, an available 128-step explanation with the expected target, and persisted one analysis and one explanation. This was a route-function smoke test; it did not use ASGI routing, HTTP, MongoDB, Firebase, or a browser.

Analysis now shows the selected filename, source group, task and storage slot, sampling frequency, processed epoch count, checkpoint filename, model outputs, recording-level threshold rule, and separate thresholded epoch vote. Explainability shows the target and baseline, and can display temporal attribution for both input slots and handcrafted-feature attribution. The existing raw waveform display path remains in place.

## Tests and verification levels

- Actual MATLAB preprocessing, inference, and Integrated Gradients: passed for both approved recordings as detailed above.
- Checkpoint load smoke test: passed with the specified final checkpoint.
- Backend offline unit tests: 72 passed across model compatibility, MAT ingestion, preprocessing, features, and the explainability wrapper.
- Backend inference/explainability tests: 5 passed, 1 skipped. The skipped outer-fold parity test requires separate processed dataset and OOF run artifacts, which are not present; it is separate from the specified final checkpoint smoke test.
- Frontend tests: 12 files passed, 33 tests passed. Includes an Analysis rendering test using the actual FADHD inference values and checks that source group and prediction are displayed separately.
- TypeScript: `npx tsc --noEmit` passed.
- ESLint: `npm run lint` passed.
- Persistent route-function smoke: passed for actual FADHD bytes and real model/explanation code, using in-memory repository/storage doubles.
- Live HTTP: not verified. In this Windows execution environment, `asyncio.run` stalls while creating its loopback socket pair (`socket.accept`); the API `TestClient` route tests consequently could not complete. No live backend server was exercised.
- Browser UI: not verified. Frontend component tests passed, but no authenticated browser session was used.
- Sprint 3 waveform: its implementation was not changed; existing persistent-workspace signal-inspection tests passed within the frontend suite.

## Changed files

- `api/app/model_adapter/schemas.py` — explanation target field.
- `api/app/model_adapter/service.py` — checkpoint filename, epoch processing metadata, aggregation description, and explanation target in analysis responses.
- `api/app/persistent_analysis_routes.py` — persist and return explanation target with stored Integrated Gradients data.
- `web/src/lib/workspace-api.ts` — type the explanation target response field.
- `web/src/components/persistent-workspace.tsx` — show analysis metadata and aggregation, and render temporal and feature attribution values from the API response.
- `web/src/components/persistent-workspace.test.tsx` — actual-result Analysis rendering coverage.
- `reports/SPRINT_4_COMPLETION.md` — this report.

Pre-existing untracked files and directories listed in the sprint brief were left untouched. No changes were staged or committed.

## Local startup and browser verification

Use the repository’s configured Firebase and MongoDB environment. From PowerShell, start the backend:

```powershell
Set-Location C:\projects\ADHD-EEG-Research
$env:CORS_ALLOWED_ORIGINS = "http://localhost:3000"
python -m uvicorn api.app.main:app --host 127.0.0.1 --port 8000
```

In another PowerShell window, start the frontend (with `web/.env.local` populated from the provided example and the Firebase web configuration):

```powershell
Set-Location C:\projects\ADHD-EEG-Research\web
npm run dev
```

Then open `http://localhost:3000`, sign in, upload and inspect the original `FADHD.mat`, set sampling rate 256 Hz, select Cell 1 and storage slot 1, and run Analysis. Confirm source group ADHD, model prediction, checkpoint filename, 7 processed epochs, and returned scores. Open Explainability, load the detailed values, and confirm the target, temporal channel-slot chart, feature attribution chart, and limitations. Repeat with `FC.mat` (expected source group Control and the actual tested model prediction Control). Finally open Signal inspection and confirm the raw waveform still renders. Do not generalize these results to other task cells or storage slots.

## Research limitations

This remains an exploratory research prototype. The 553 training examples are Cell 1 examples, not 553 independently verified participants. Historical group splits use provisional storage-slot identifiers, and independent participant-level evaluation and calibration have not been established. No clinical diagnostic, clinical validation, participant-independent generalization, real-world accuracy, or biomarker claim is supported.
