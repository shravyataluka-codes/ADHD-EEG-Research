"""Compatibility coverage for old and current persisted analysis history."""

from datetime import datetime, timezone
from types import SimpleNamespace

from api.app.domain.auth import AuthenticatedUser
from api.app.domain.entities import Analysis, Explanation
from api.app.model_adapter.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    ExplanationResponse,
    IncompletePersistentAnalysisResponse,
)
from api.app.persistent_analysis_routes import (
    _response,
    analyze_persistent_recording,
    get_persistent_explanation,
    list_persistent_analyses,
)


def _drive(coroutine):
    try:
        return coroutine.send(None)
    except StopIteration as completed:
        return completed.value


def _current_response(analysis_id="analysis-current", recording_id="recording-1"):
    return AnalysisResponse(
        analysis_id=analysis_id,
        recording_id=recording_id,
        status="ok",
        predicted_class="ADHD",
        adhd_probability=0.73,
        control_probability=0.27,
        threshold=0.5,
        model_metadata={"artifact_type": "checkpoint"},
        processing_metadata={"epoch_count": 2},
        created_at=datetime(2026, 11, 27, tzinfo=timezone.utc),
        scientific_limitations=["Research output only."],
        explanation=ExplanationResponse(status="unavailable", failure_reason="Not requested."),
        trials=[{"trial_index": 0}],
    )


def _entity(result, *, analysis_id="analysis-1", owner_id="owner-1", recording_id="recording-1", status="ok", error=None):
    return Analysis(
        id=analysis_id,
        owner_id=owner_id,
        recording_id=recording_id,
        created_at=datetime(2026, 11, 27, tzinfo=timezone.utc),
        result=result,
        status=status,
        error=error,
    )


def test_current_persisted_record_keeps_the_current_response_contract():
    persisted = _current_response()
    entity = _entity(persisted.model_dump(mode="json"), analysis_id=persisted.analysis_id)

    restored = _response(entity)

    assert isinstance(restored, AnalysisResponse)
    assert restored.model_dump(mode="json") == persisted.model_dump(mode="json")


def test_legacy_failed_record_maps_outer_fields_and_marks_unrecorded_values():
    created = datetime(2026, 11, 20, tzinfo=timezone.utc)
    entity = Analysis(
        id="legacy-failure",
        owner_id="owner-1",
        recording_id="recording-1",
        created_at=created,
        result={"recording_id": "recording-1"},
        status="failed",
        error={"error_type": "incompatible_recording", "detail": "No valid epochs."},
    )

    restored = _response(entity)

    assert isinstance(restored, IncompletePersistentAnalysisResponse)
    assert (restored.analysis_id, restored.recording_id, restored.status, restored.created_at) == (
        "legacy-failure", "recording-1", "failed", created,
    )
    assert restored.predicted_class is None
    assert restored.adhd_probability is None
    assert restored.control_probability is None
    assert restored.threshold is None
    assert restored.model_metadata is None
    assert restored.explanation is None
    assert restored.trials is None
    assert set(restored.missing_fields) == {
        "predicted_class", "adhd_probability", "control_probability", "threshold",
        "model_metadata", "processing_metadata", "scientific_limitations", "explanation", "trials",
    }
    assert restored.recorded_error == entity.error


def test_genuinely_absent_fields_are_null_and_persisted_values_are_preserved():
    entity = _entity({
        "predicted_class": None,
        "adhd_probability": None,
        "control_probability": None,
        "scientific_limitations": ["Persisted limitation."],
    }, status="no_valid_epochs")

    restored = _response(entity)

    assert isinstance(restored, IncompletePersistentAnalysisResponse)
    assert restored.predicted_class is None
    assert "predicted_class" not in restored.missing_fields
    assert restored.scientific_limitations == ["Persisted limitation."]
    assert "threshold" in restored.missing_fields


def test_unsupported_historical_field_is_identified_without_failing_history():
    restored = _response(_entity({"threshold": "unknown"}, status="failed"))

    assert isinstance(restored, IncompletePersistentAnalysisResponse)
    assert restored.threshold is None
    assert restored.unsupported_fields == ["threshold"]


def test_history_returns_current_and_legacy_rows_without_losing_owner_isolation():
    current = _current_response()
    rows = [
        _entity(current.model_dump(mode="json"), analysis_id=current.analysis_id),
        _entity({"recording_id": "recording-1"}, analysis_id="legacy", status="failed",
                error={"detail": "No result was produced."}),
        _entity({"recording_id": "recording-1"}, analysis_id="foreign", owner_id="owner-2", status="failed"),
    ]

    class Repository:
        async def list_owned(self, owner_id, *, limit=100, skip=0):
            assert (limit, skip) == (100, 0)
            return [row for row in rows if row.owner_id == owner_id]

    user = AuthenticatedUser("firebase-uid", application_user_id="owner-1")
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        database_error=None,
        recording_repository=object(),
        analysis_repository=Repository(),
        explanation_repository=object(),
        file_storage=object(),
    )))

    history = _drive(list_persistent_analyses(request, user, recording_id=None, limit=100, skip=0))

    assert history.total_count == 2
    assert [item.analysis_id for item in history.analyses] == [current.analysis_id, "legacy"]
    assert isinstance(history.analyses[0], AnalysisResponse)
    assert isinstance(history.analyses[1], IncompletePersistentAnalysisResponse)


def test_created_analysis_is_returned_by_history_with_current_response(monkeypatch):
    persisted = []
    response = _current_response(analysis_id="new-analysis")

    class AnalysisRepository:
        async def create(self, entity):
            persisted.append(entity)

        async def list_owned(self, owner_id, *, limit=100, skip=0):
            return [entity for entity in persisted if entity.owner_id == owner_id]

    class ExplanationRepository:
        async def create(self, _entity):
            raise AssertionError("No explanation should be persisted for this test")

    async def load_recording(_state, _recording_id, _owner_id):
        return SimpleNamespace(recording_id="recording-1")

    async def analyze(_service, _recording_id, _include_explanation):
        return response

    monkeypatch.setattr("api.app.persistent_analysis_routes._load_recording", load_recording)
    monkeypatch.setattr("api.app.persistent_analysis_routes.AnalysisService.analyze", analyze)
    user = AuthenticatedUser("firebase-uid", application_user_id="owner-1")
    state = SimpleNamespace(
        database_error=None,
        recording_repository=object(),
        analysis_repository=AnalysisRepository(),
        explanation_repository=ExplanationRepository(),
        file_storage=object(),
        predictor=object(),
        recordings={},
    )
    request = SimpleNamespace(app=SimpleNamespace(state=state))

    created = _drive(analyze_persistent_recording("recording-1", AnalysisRequest(), request, user))
    history = _drive(list_persistent_analyses(request, user, recording_id=None, limit=100, skip=0))

    assert created.analysis_id == "new-analysis"
    assert len(persisted) == 1
    assert history.total_count == 1
    assert isinstance(history.analyses[0], AnalysisResponse)
    assert history.analyses[0].analysis_id == created.analysis_id


def test_explanations_remain_owner_scoped_and_retrievable_for_current_records():
    current = _current_response()
    entity = _entity(current.model_dump(mode="json"), analysis_id=current.analysis_id)
    explanation = Explanation("explanation-1", "owner-1", entity.id, entity.created_at,
                              {"method": "joint_integrated_gradients", "trials": [{"trial_index": 0}]})

    class AnalysisRepository:
        async def get_owned(self, analysis_id, owner_id):
            return entity if (analysis_id, owner_id) == (entity.id, entity.owner_id) else None

    class ExplanationRepository:
        async def list_for_analysis(self, analysis_id, owner_id, *, limit=100, skip=0):
            assert limit == 1
            return [explanation] if (analysis_id, owner_id) == (entity.id, entity.owner_id) else []

    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        database_error=None,
        recording_repository=object(),
        analysis_repository=AnalysisRepository(),
        explanation_repository=ExplanationRepository(),
        file_storage=object(),
    )))
    owner = AuthenticatedUser("firebase-uid", application_user_id="owner-1")
    foreign = AuthenticatedUser("other-firebase-uid", application_user_id="owner-2")

    assert _drive(get_persistent_explanation(entity.id, request, owner)) == explanation.content
    assert _drive(_missing_explanation(request, entity.id, foreign)) is None


async def _missing_explanation(request, analysis_id, user):
    from fastapi import HTTPException
    try:
        return await get_persistent_explanation(analysis_id, request, user)
    except HTTPException as error:
        assert error.status_code == 404
        return None
