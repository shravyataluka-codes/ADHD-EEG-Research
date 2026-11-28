from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.routing import APIRoute

from api.app.domain.auth import AuthenticatedUser
from api.app.domain.entities import Analysis, Explanation, Recording
from api.app.persistent_reports import download_persisted_report, report_availability
from api.app.research_report_pdf import AttributionPlot


NOW = datetime(2026, 11, 27, tzinfo=timezone.utc)


def _drive(coroutine):
    try:
        return coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Route unexpectedly suspended on an external operation")


class AnalysisRepository:
    def __init__(self, row):
        self.row = row

    async def get_owned(self, analysis_id, owner_id):
        if self.row and self.row.id == analysis_id and self.row.owner_id == owner_id:
            return self.row
        return None


class RecordingRepository:
    def __init__(self, row):
        self.row = row

    async def get_owned(self, recording_id, owner_id):
        if self.row and self.row.id == recording_id and self.row.owner_id == owner_id:
            return self.row
        return None


class ExplanationRepository:
    def __init__(self, row):
        self.row = row

    async def list_for_analysis(self, analysis_id, owner_id, *, limit=100, skip=0):
        if self.row and self.row.analysis_id == analysis_id and self.row.owner_id == owner_id:
            return [self.row]
        return []


def _request(*, owner="u1", analysis_id="a1", include_recording=True, include_explanation=True):
    recording = Recording("r1", owner, NOW, {
        "original_filename": "FC.mat", "file_format": "mat", "sampling_rate_hz": 256,
        "n_channels": 2, "n_samples": 7680, "duration_seconds": 30,
        "provenance": {"source": "mat_v5", "source_metadata": {"task_index": 1, "storage_slot": 1}},
    }) if include_recording else None
    result = {
        "analysis_id": analysis_id, "recording_id": "r1", "status": "ok",
        "predicted_class": "Control", "adhd_probability": 0.21, "control_probability": 0.79,
        "threshold": 0.5, "created_at": NOW.isoformat(),
        "model_metadata": {"artifact_type": "final_cell1_transformer_handcrafted_fusion", "checkpoint_filename": "final_fusion_checkpoint.pt", "class_mapping": {"Control": 0, "ADHD": 1}},
        "processing_metadata": {"sampling_rate_hz": 256, "epoch_count": 7, "epoch_samples": 1024, "preprocessing": {"filter": {"family": "butterworth"}}, "aggregation": "mean epoch scores"},
        "trials": [{"trial_index": 0, "summary": {"valid_epoch_count": 7, "predicted_epoch_counts": {"Control": 6, "ADHD": 1}, "majority_vote_class": "Control"},
                    "epoch_predictions": [{"epoch_index": 1, "predicted_class": "Control", "probability_control": 0.8, "probability_adhd": 0.2}]}],
        "scientific_limitations": [],
    }
    analysis = Analysis(analysis_id, owner, "r1", NOW, result)
    explanation = Explanation("e1", owner, analysis_id, NOW, {
        "recording_id": "r1", "method": "joint_integrated_gradients", "target": "ADHD logit minus Control logit",
        "integration_steps": 128, "status": "available",
        "metadata": {"baseline_description": "Zero normalized inputs"},
        "trials": [{"trial_index": 0, "result": {
            "baseline_description": "Zero normalized inputs",
            "mean_signed_raw_attribution": [[-0.2, 0.1, 0.3], [0.2, -0.1, -0.3]],
            "feature_names": ["alpha", "beta"], "mean_signed_feature_attribution": [0.4, -0.1],
        }}],
    }, recording_id="r1") if include_explanation else None
    state = SimpleNamespace(database_error=None, analysis_repository=AnalysisRepository(analysis),
                            recording_repository=RecordingRepository(recording), explanation_repository=ExplanationRepository(explanation))
    return SimpleNamespace(app=SimpleNamespace(state=state))


def test_pdf_endpoint_rejects_cross_user_analysis_access():
    request = _request()
    foreign_user = AuthenticatedUser("firebase-2", application_user_id="u2")
    with pytest.raises(HTTPException) as raised:
        _drive(report_availability("a1", request, foreign_user))
    assert raised.value.status_code == 404


def test_pdf_routes_reuse_firebase_authenticated_user_dependency():
    from api.app.auth_routes import get_authenticated_user
    from api.app.persistent_reports import router

    endpoints = {route.endpoint.__name__: route for route in router.routes if isinstance(route, APIRoute)}
    for name in ("report_availability", "download_persisted_report"):
        route = endpoints[name]
        assert any(dependency.call is get_authenticated_user for dependency in route.dependant.dependencies)


def test_report_availability_identifies_missing_persisted_documents():
    request = _request(include_recording=False, include_explanation=False)
    user = AuthenticatedUser("firebase-1", application_user_id="u1")
    result = _drive(report_availability("a1", request, user))
    assert result == {"analysis_id": "a1", "recording_available": False, "explanation_available": False, "prediction_available": True}


def test_temporal_chart_downsampling_spans_the_complete_persisted_epoch():
    plot = AttributionPlot(list(range(1024)), "test")
    assert len(plot.values) == 320
    assert plot.first_sample_index == 0
    assert plot.last_sample_index == 1023
    assert plot.values[0] == 0
    assert plot.values[-1] == 1023


def test_pdf_uses_persisted_metadata_results_and_integrated_gradients(monkeypatch):
    from api.app import research_report_pdf

    async def inline_worker(function, *args):
        return function(*args)
    monkeypatch.setattr("api.app.persistent_reports.run_in_threadpool", inline_worker)
    original_table = research_report_pdf._table
    tables = []

    def capture_table(rows, *args, **kwargs):
        tables.append(rows)
        return original_table(rows, *args, **kwargs)

    monkeypatch.setattr(research_report_pdf, "_table", capture_table)
    request = _request()
    user = AuthenticatedUser("firebase-1", application_user_id="u1")
    response = _drive(download_persisted_report("a1", request, user))
    assert response.media_type == "application/pdf"
    assert response.body.startswith(b"%PDF-")
    assert b"FC.mat" in response.body
    assert b"final_fusion_checkpoint.pt" in response.body
    assert b"Zero normalized inputs" in response.body
    assert b"ADHD" in response.body
    recording_rows = next(rows for rows in tables if any(row[0] == "Channel mapping source" for row in rows))
    mapping_text = dict(recording_rows)["Channel mapping source"]
    assert "Documentation-derived from Mendeley Cell 1 (Cz, F4)" in mapping_text
    assert "this mapping is not independently verified from the array" in mapping_text


def test_pdf_generation_keeps_available_report_when_explanation_is_missing(monkeypatch):
    async def inline_worker(function, *args):
        return function(*args)
    monkeypatch.setattr("api.app.persistent_reports.run_in_threadpool", inline_worker)
    request = _request(include_explanation=False)
    user = AuthenticatedUser("firebase-1", application_user_id="u1")
    response = _drive(download_persisted_report("a1", request, user))
    assert response.body.startswith(b"%PDF-")
    assert b"Persisted explanation document is missing" in response.body
