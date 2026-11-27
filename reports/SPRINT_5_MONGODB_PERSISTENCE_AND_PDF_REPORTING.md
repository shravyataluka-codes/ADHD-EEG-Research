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
