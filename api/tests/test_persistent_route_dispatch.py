"""Regression coverage for persistent collection routes and empty states."""

from pathlib import Path
from types import SimpleNamespace

from starlette.routing import Match

from api.app.domain.auth import AuthenticatedUser
from api.app.main import create_app
from api.app.recording_management import get_persistent_waveform, list_persistent_recordings
from api.app.persistent_analysis_routes import list_persistent_analyses
from api.app.settings import Settings


class EmptyRecordingRepository:
    async def list_owned(self, owner_id, *, limit=100, skip=0):
        return []


class EmptyAnalysisRepository:
    async def list_owned(self, owner_id, *, limit=100, skip=0):
        return []

    async def list_for_recording(self, recording_id, owner_id, *, limit=100, skip=0):
        return []


class MissingOwnedRecordingRepository:
    async def get_owned(self, recording_id, owner_id):
        self.query = (recording_id, owner_id)
        return None


class UnusedStorage:
    def retrieve(self, _key):
        raise AssertionError("storage must not be accessed for an unowned recording")


def _drive(coroutine):
    """Drive immediate async fakes without opening a Windows asyncio loop."""
    try:
        return coroutine.send(None)
    except StopIteration as completed:
        return completed.value


def test_static_persistent_paths_win_before_legacy_dynamic_routes():
    app = create_app(
        settings=Settings(checkpoint_path=Path("missing-checkpoint.pt")),
        predictor_loader=lambda *_args, **_kwargs: None,
    )
    cases = (
        ("/api/v2/recordings/persistent", "GET", "list_persistent_recordings"),
        ("/api/v2/analyses/persistent", "GET", "list_persistent_analyses"),
    )
    for path, method, expected_endpoint in cases:
        scope = {"type": "http", "path": path, "method": method, "root_path": "", "headers": []}
        matching = [route for route in app.router.routes if route.matches(scope)[0] is Match.FULL]
        assert matching[0].endpoint.__name__ == expected_endpoint


def test_authenticated_persistent_empty_lists_return_empty_payloads():
    user = AuthenticatedUser("firebase-1", application_user_id="mongo-user-1")
    recording_request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        recording_repository=EmptyRecordingRepository(), file_storage=object(), database_error=None,
    )))
    analysis_request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        recording_repository=object(), analysis_repository=EmptyAnalysisRepository(),
        explanation_repository=object(), file_storage=object(), database_error=None,
    )))

    recordings = _drive(list_persistent_recordings(recording_request, user, limit=100, skip=0))
    analyses = _drive(list_persistent_analyses(analysis_request, user, recording_id=None, limit=100, skip=0))

    assert recordings == {"recordings": [], "total_count": 0}
    assert analyses.analyses == []
    assert analyses.total_count == 0


def test_persistent_waveform_rejects_recording_not_owned_by_user():
    from fastapi import HTTPException

    user = AuthenticatedUser("firebase-1", application_user_id="mongo-user-1")
    repository = MissingOwnedRecordingRepository()
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        recording_repository=repository, file_storage=UnusedStorage(), database_error=None,
    )))

    try:
        _drive(get_persistent_waveform(request, "other-users-recording", user=user))
    except HTTPException as error:
        assert error.status_code == 404
    else:
        raise AssertionError("waveform endpoint must hide recordings not owned by the user")

    assert repository.query == ("other-users-recording", "mongo-user-1")
