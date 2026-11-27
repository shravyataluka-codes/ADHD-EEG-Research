"""Authenticated PDF reports for persisted analyses."""

import logging
import re
from dataclasses import asdict
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from api.app.auth_routes import get_authenticated_user
from api.app.research_report_pdf import build_research_pdf

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v2/analyses/persistent", tags=["Persisted research reports"])


def _state(request, user):
    if not user.application_user_id:
        raise HTTPException(503, "Internal user identity is unavailable.")
    state = request.app.state
    if (getattr(state, "database_error", None) or getattr(state, "analysis_repository", None) is None
            or getattr(state, "recording_repository", None) is None or getattr(state, "explanation_repository", None) is None):
        raise HTTPException(503, "Persisted report service unavailable.")
    return state


async def _owned_documents(state, analysis_id, owner_id):
    try:
        analysis = await state.analysis_repository.get_owned(analysis_id, owner_id)
    except Exception as exc:
        logger.exception("Report analysis lookup failed")
        raise HTTPException(503, "Analysis storage is unavailable.") from exc
    if analysis is None:
        raise HTTPException(404, "Analysis not found.")
    if analysis.owner_id != owner_id:
        raise HTTPException(404, "Analysis not found.")
    try:
        # The relationship comes from the owner-scoped analysis document. The recording
        # is looked up with the same owner to prevent cross-account metadata access.
        recording = await state.recording_repository.get_owned(analysis.recording_id, owner_id)
        explanation_rows = await state.explanation_repository.list_for_analysis(analysis_id, owner_id, limit=1)
    except Exception as exc:
        logger.exception("Report relationship lookup failed")
        raise HTTPException(503, "Persisted report data is unavailable.") from exc
    explanation = explanation_rows[0] if explanation_rows else None
    if explanation and (
        explanation.owner_id != owner_id
        or explanation.analysis_id != analysis.id
        or explanation.recording_id not in (None, analysis.recording_id)
    ):
        logger.error("Persisted explanation relationship is inconsistent for analysis %s", analysis_id)
        explanation = None
    if recording and (recording.id != analysis.recording_id or recording.owner_id != owner_id):
        logger.error("Persisted recording relationship is inconsistent for analysis %s", analysis_id)
        recording = None
    return analysis, recording, explanation


@router.get("/{analysis_id}/report/availability")
async def report_availability(analysis_id: str, request: Request, user=Depends(get_authenticated_user)):
    state = _state(request, user)
    analysis, recording, explanation = await _owned_documents(state, analysis_id, user.application_user_id)
    result = analysis.result or {}
    return {
        "analysis_id": analysis.id,
        "recording_available": recording is not None,
        "explanation_available": explanation is not None,
        "prediction_available": result.get("predicted_class") is not None,
    }


@router.get("/{analysis_id}/report")
async def download_persisted_report(analysis_id: str, request: Request, user=Depends(get_authenticated_user)):
    state = _state(request, user)
    analysis, recording, explanation = await _owned_documents(state, analysis_id, user.application_user_id)
    try:
        payload = await run_in_threadpool(
            build_research_pdf,
            asdict(recording) if recording else None,
            asdict(analysis),
            asdict(explanation) if explanation else None,
            datetime.now(timezone.utc).isoformat(),
        )
    except Exception as exc:
        logger.exception("Persisted research PDF generation failed (%s)", type(exc).__name__)
        raise HTTPException(500, "The research PDF could not be generated.") from exc
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", analysis.id)[:80] or "analysis"
    return Response(payload, media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="drushti-detect-report-{safe_id}.pdf"',
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
    })
