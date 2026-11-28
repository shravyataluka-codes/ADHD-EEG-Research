# Sprint 5 — MongoDB Persistence and PDF Reporting

**Completed:** 27 November 2026  
**Scope:** MongoDB persistence verification, safe recording cleanup, and authenticated research PDF reports.

## Implementation

- Reused the existing asynchronous MongoDB lifecycle, repository contracts, authenticated API dependencies, and persistent recording/analysis routes.
- Recording deletion now removes explanations and analyses scoped to the owned recording before deleting its blob and metadata. This includes all stored analysis history, not just a limited page of results. Repeated intentional analyses remain separate records, with explanations associated to their analysis IDs.
- Added authenticated report and availability routes under `/api/v2/analyses/persistent/{analysis_id}/report`. Both use the existing Firebase-authenticated-user dependency. The route retrieves the analysis only through its owner-scoped repository query, validates recording ownership and explanation-to-analysis association, and returns 404 for foreign or missing analyses.
- The PDF is generated from the persisted recording, analysis, and explanation records only. Unavailable source fields are labeled “Not recorded”; the report does not synthesize participant identity or missing scientific measurements. It includes persisted model/results/epoch/explanation values, a temporal visualization, signed feature values, and limitations.
- Added report selection and generation/download actions to the existing Reports and History views. The existing Firebase-authenticated API client is used.

## MongoDB Atlas verification

Verification used the configured Atlas database through the application's existing MongoDB client and repositories.

- Atlas connection and existing index initialization succeeded.
- Existing persisted dataset rows were found for `FADHD.mat` / Cell1 / storage slot 1: **1 recording, 2 saved analyses, 2 saved explanations**. This confirms separate persisted analysis history for repeated runs.
- No persisted `FC.mat` recording was present for Cell1 / slot 1, and no local `FADHD.mat` or `FC.mat` files were available for a new upload-and-analysis round trip. Accordingly, the FC dataset path was not claimed as verified.
- A temporary, uniquely named Atlas integration fixture was inserted through the existing repositories: one recording, two analyses, and their explanations. Read-after-write and owner scoping were verified; cleanup removed only the fixture's explanation and analysis documents and then its recording. **Zero fixture documents remained.** This verifies actual Atlas persistence and scoped cleanup, separate from the mocked repository tests.
- The actual persisted FADHD report route returned `application/pdf` (58,120 bytes) from its existing Atlas documents. A different owner received **404**.

## PDF and security verification

- Generated a PDF from persisted Atlas recording, analysis, and explanation documents. `pdfinfo` and text extraction confirmed a four-page A4 PDF, persisted prediction/epoch/explanation content, all 40 persisted feature values, and “Not recorded” labels for absent legacy fields. The temporal plot spans the stored epoch through sample index 1023. The rendered pages were visually inspected.
- Firebase authentication is enforced by the route dependency, verified by inspecting the registered FastAPI dependencies. Unit tests verify that a foreign owner's analysis cannot be retrieved; direct Atlas route verification also returned 404 for another owner.
- Browser verification reached the authenticated Reports page in Chrome, but its saved-history request failed with a browser API network error. Therefore a browser-triggered download was **not** verified. PDF generation and the protected route were verified directly; this does not substitute for browser download verification.

## Tests and checks

- Backend focused suite: **24 passed** (`test_persistent_reports.py`, `test_phase4_4_analysis.py`, `test_persistent_route_dispatch.py`, `test_persistence_foundation.py`, `test_phase4_3_storage.py`). Repository fake/in-memory tests are mocked; the separate Atlas integration fixture above is the actual MongoDB persistence check.
- Frontend Vitest: **12 files, 34 tests passed**.
- TypeScript: `npx tsc --noEmit` passed.
- ESLint: `npm run lint` passed.
- A full `pytest api/tests` run did not complete: an existing ingestion `TestClient` test blocked in AnyIO's Windows Proactor socket-pair path (`socket.accept` / `_fallback_socketpair`). This is an environment limitation; it is not reported as a passing full backend suite.
- Browser Reports loading/download remains unverified because the active frontend could not reach its configured API address.

## Changed files

- `api/app/infrastructure/mongodb/repositories.py`
- `api/app/main.py`
- `api/app/model_adapter/service.py`
- `api/app/persistent_analysis_routes.py`
- `api/app/persistent_reports.py` (new)
- `api/app/recording_management.py`
- `api/app/repositories/contracts.py`
- `api/app/research_report_pdf.py` (new)
- `api/requirements-api.txt`
- `api/tests/test_persistence_foundation.py`
- `api/tests/test_persistent_reports.py` (new)
- `api/tests/test_persistent_route_dispatch.py`
- `api/tests/test_phase4_4_analysis.py`
- `web/src/components/persistent-workspace.test.tsx`
- `web/src/components/persistent-workspace.tsx`
- `web/src/lib/workspace-api.ts`

No files were staged, committed, or pushed. Pre-existing untracked workspace files were preserved.

## Follow-up — persistent history compatibility

**Completed:** 27 November 2026

Read-only inspection of the configured Atlas `analyses` collection found four documents: three current records with outer fields `_id`, `owner_id`, `recording_id`, `created_at`, `result`, `status`, `completed_at`, and `error`; their `result` contains `analysis_id`, `recording_id`, `status`, `predicted_class`, `adhd_probability`, `control_probability`, `threshold`, `model_metadata`, `processing_metadata`, `created_at`, `scientific_limitations`, `explanation`, and `trials`. One failed-analysis record has the same outer lifecycle fields, while its `result` contains only `recording_id`. This is the older failure-persistence path used when analysis raises `AnalysisError`; it does not contain predictions, probabilities, model metadata, processing metadata, explanation, trials, or limitations.

The history endpoint now maps analysis ID, recording ID, status, and creation time from the outer persisted document. Complete records still use the unchanged `AnalysisResponse`. Incomplete persisted records use a separate history-only response with explicit `null` values, `history_compatibility: "incomplete"`, missing/unsupported field lists, and the stored error. This preserves failed history entries without inventing scientific outputs or weakening the current response model. The single-analysis GET shares this compatibility mapping. No MongoDB records were rewritten or deleted.


## Final closeout audit — 28 November 2026

### Final implementation and historical compatibility

- Current complete records continue to use the strict `AnalysisResponse` model. Incomplete historical records use a history-only compatibility response with null outputs, explicit missing/unsupported field lists, and persisted failure lifecycle/error data. Analysis detail uses the same compatibility mapping. No historical document was rewritten.
- The frontend represents incomplete history explicitly and distinguishes an explanation that was not persisted. Reports are generated from the selected persisted analysis, its owner-scoped recording, and its associated persisted explanation.
- The API and frontend retain Firebase-authenticated dependencies/requests and owner-scoped repository access for history, detail, explanation, and report retrieval.

### MongoDB and live HTTP evidence

- **Prior direct Atlas evidence (27 November):** The compatibility handler was run read-only against Atlas and returned four validated analyses (three complete and one incomplete); owner-scoped recording history returned two recordings, and a persisted explanation was retrievable. Earlier Sprint 5 integration evidence above records the Atlas fixture read-after-write/owner-scope check and cleanup, with no fixture documents remaining. This is direct database/repository evidence, not authenticated HTTP evidence.
- **Current closeout attempt (28 November):** Ports 8000 and 3000 were checked and had no listening processes. A read-only Atlas report regeneration attempt did not complete within the execution window, so no new live database read is claimed for this closeout.
- **Firebase-authenticated HTTP:** Not verified. Neither `GET /api/v2/analyses/persistent?limit=100` nor `GET /api/v2/recordings/persistent?limit=100`, analysis detail, or explanation retrieval was observed through an authenticated live HTTP request in this closeout. No authentication bypass was used.
- **Browser history/refresh:** Not verified. Chrome computer-use inspection was blocked because the tool could not determine the current browser URL. Consequently, current plus incomplete history rendering and the post-refresh appearance of a new analysis remain unconfirmed end to end.

### PDF scientific metadata correction and verification

- The primary Mendeley dataset record documents Cell 1 as the eyes-open baseline with channels Cz and F4 and describes two channels in each task array: [Mendeley Data record](https://data.mendeley.com/datasets/6k4g25fhzg/1). The repository's actual-MAT investigation found no channel-name/mapping variable in those arrays. The report now labels Cz/F4 as **documentation-derived** and explicitly states the unnamed MATLAB slots do not independently verify that mapping.
- PDF source correction is implemented in `api/app/research_report_pdf.py`, with regression assertions in `api/tests/test_persistent_reports.py`. The previously inspected downloaded report predates this correction. A newly generated PDF from persisted Atlas documents and its browser download/content-type/filename/open-and-all-pages inspection were **not** completed in this closeout; do not treat the source change or unit fixture as that verification.
- A local renderer smoke check generated a two-page A4 PDF from an in-memory test fixture and confirmed the corrected documentation-derived/unverified wording is present in the PDF text. This checks PDF rendering only; it is not a persisted-record report or a browser verification.
- The PDF generator continues to label model outputs as non-calibrated scores and states that Integrated Gradients does not establish causation or biomarkers and participant-independent generalization is unestablished.

### Verification results and remaining work

- Frontend Vitest: **34 tests passed across 12 files**.
- TypeScript (`npx tsc --noEmit`): **passed**.
- ESLint (`npm run lint`): **passed**.
- Backend focused suite: **not run**. The required Python 3.12 `.venv` does not contain the `pytest` module. No global Python 3.13 interpreter was used.
- The new channel-mapping regression assertions could not be executed as a pytest test without pytest installed. The equivalent corrected phrases were checked in the local renderer smoke PDF described above. Earlier backend/frontend test counts above are prior results and are not represented as rerun in this closeout.
- **Sprint 5 is not marked complete.** Mandatory authenticated HTTP and browser end-to-end checks remain outstanding, including corrected PDF download/open inspection and refreshed history verification. The corrected PDF renderer code is in place, but this is not a substitute for those checks.

### Closeout files changed

In this closeout, the scientific mapping wording changed in `api/app/research_report_pdf.py`, its output regression assertion was added in `api/tests/test_persistent_reports.py`, and this report was updated. Previously documented compatibility edits in backend/frontend remain in the working tree. Unrelated pre-existing untracked files were left untouched. No files were staged or committed.
