from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from api.app.application.authentication import AuthenticationService
from api.app.auth_routes import get_authenticated_user
from api.app.domain.auth import AuthenticatedUser
from api.app.domain.entities import User
from api.app.infrastructure.firebase.auth import FirebaseAuthenticationProvider
from api.app.infrastructure.firebase.test_auth import TestAuthenticationProvider
from api.app.repositories.auth_contracts import AuthenticationError, AuthenticationProviderUnavailable
from api.app.settings import Settings


def run_async(function, *args):
    import anyio
    return anyio.run(function, *args, backend="asyncio")


def settings(**kwargs):
    values = dict(checkpoint_path=Path("checkpoint.pt"), max_upload_size_bytes=1024,
                  max_request_size_bytes=2048, allowed_origins=("http://localhost:3000",))
    values.update(kwargs)
    return Settings(**values)


def test_auth_endpoint_accepts_token_and_syncs_user(monkeypatch):
    async def inline_threadpool(func, *args):
        return func(*args)
    monkeypatch.setattr("api.app.auth_routes.run_in_threadpool", inline_threadpool)
    repository = MagicMock()
    repository.get_by_firebase_uid = AsyncMock(return_value=None)
    repository.create = AsyncMock(side_effect=lambda user: user)
    service = AuthenticationService(TestAuthenticationProvider({"good": {"uid": "firebase-1", "email": "a@example.test", "email_verified": True}}), repository)
    request = MagicMock()
    request.app.state.authentication_service = service
    user = run_async(get_authenticated_user, request, __import__("fastapi.security", fromlist=["HTTPAuthorizationCredentials"]).HTTPAuthorizationCredentials(scheme="Bearer", credentials="good"))
    assert user.firebase_uid == "firebase-1"
    assert user.application_user_id != "firebase-1"
    assert user.email == "a@example.test"
    assert user.email_verified is True
    repository.create.assert_awaited_once()


def test_auth_endpoint_reports_missing_mongodb_user_repository(monkeypatch):
    async def inline_threadpool(func, *args):
        return func(*args)
    monkeypatch.setattr("api.app.auth_routes.run_in_threadpool", inline_threadpool)
    request = MagicMock()
    request.app.state.authentication_service = AuthenticationService(
        TestAuthenticationProvider({"good": {"uid": "firebase-1", "email": "a@example.test"}})
    )
    from fastapi.security import HTTPAuthorizationCredentials
    with pytest.raises(HTTPException) as raised:
        run_async(get_authenticated_user, request, HTTPAuthorizationCredentials(scheme="Bearer", credentials="good"))
    assert raised.value.status_code == 503
    assert raised.value.detail == "User identity synchronization unavailable."


def test_auth_endpoint_logs_safe_synchronization_exception_details(monkeypatch, caplog):
    async def inline_threadpool(func, *args):
        return func(*args)

    monkeypatch.setattr("api.app.auth_routes.run_in_threadpool", inline_threadpool)
    monkeypatch.setenv("APP_ENV", "development")
    repository = MagicMock()
    repository.get_by_firebase_uid = AsyncMock(
        side_effect=RuntimeError(
            "server selection failed for mongodb://user:password@db.example; "
            "uid=firebase-private-uid email=person@example.test"
        )
    )
    provider = TestAuthenticationProvider({"good": {"uid": "firebase-private-uid", "email": "person@example.test"}})
    request = MagicMock()
    request.app.state.authentication_service = AuthenticationService(provider, repository)
    from fastapi.security import HTTPAuthorizationCredentials

    caplog.set_level("WARNING", logger="api.app.auth_routes")
    with pytest.raises(HTTPException):
        run_async(
            get_authenticated_user,
            request,
            HTTPAuthorizationCredentials(scheme="Bearer", credentials="good"),
        )

    assert "error_type=RuntimeError" in caplog.text
    assert "server selection failed for [redacted MongoDB URI]" in caplog.text
    assert "[redacted]" in caplog.text
    assert "firebase-private-uid" not in caplog.text
    assert "person@example.test" not in caplog.text
    assert "user:password" not in caplog.text


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Basic abc"}, {"Authorization": "Bearer bad"}])
def test_auth_endpoint_rejects_missing_or_invalid_token(headers):
    from fastapi.security import HTTPAuthorizationCredentials
    provider = TestAuthenticationProvider({"good": {"uid": "u"}})
    request = MagicMock()
    request.app.state.authentication_service = AuthenticationService(provider)
    auth = None
    if "Authorization" in headers:
        scheme, token = headers["Authorization"].split(" ", 1)
        if scheme.lower() == "bearer":
            auth = HTTPAuthorizationCredentials(scheme=scheme, credentials=token)
    with pytest.raises(HTTPException) as raised:
        run_async(get_authenticated_user, request, auth)
    assert raised.value.status_code == 401


@pytest.mark.parametrize("error", [AuthenticationError("expired"), AuthenticationError("revoked")])
def test_service_surfaces_expired_and_revoked_verification_errors(error):
    provider = MagicMock()
    provider.verify_token.side_effect = error
    with pytest.raises(AuthenticationError):
        AuthenticationService(provider).authenticate("token")


def test_firebase_provider_reuses_app_and_verifies_with_revocation_check(monkeypatch):
    import firebase_admin
    from firebase_admin import auth
    app = MagicMock(project_id="project")
    get_app = MagicMock(return_value=app)
    initialize = MagicMock()
    verify = MagicMock(return_value={"uid": "u", "email": "u@example.test"})
    monkeypatch.setattr(firebase_admin, "get_app", get_app)
    monkeypatch.setattr(firebase_admin, "initialize_app", initialize)
    monkeypatch.setattr(auth, "verify_id_token", verify)
    certificate = MagicMock(return_value=object())
    monkeypatch.setattr(firebase_admin.credentials, "Certificate", certificate)
    provider = FirebaseAuthenticationProvider("project", "service.json")
    assert provider.verify_token("signed") == {"uid": "u", "email": "u@example.test"}
    assert provider.verify_token("signed") ["uid"] == "u"
    get_app.assert_called_once()
    initialize.assert_not_called()
    assert verify.call_args.kwargs["check_revoked"] is True


def test_firebase_initializes_once_when_no_default_app(monkeypatch):
    import firebase_admin
    from firebase_admin import auth
    app = MagicMock(project_id="project")
    get_app = MagicMock(side_effect=[ValueError("no app"), app])
    initialize = MagicMock(return_value=app)
    verify = MagicMock(return_value={"uid": "u"})
    monkeypatch.setattr(firebase_admin, "get_app", get_app)
    monkeypatch.setattr(firebase_admin, "initialize_app", initialize)
    monkeypatch.setattr(auth, "verify_id_token", verify)
    certificate = MagicMock(return_value=object())
    monkeypatch.setattr(firebase_admin.credentials, "Certificate", certificate)
    provider = FirebaseAuthenticationProvider("project", "service.json")
    provider.verify_token("a")
    provider.verify_token("b")
    initialize.assert_called_once()
    assert initialize.call_args.kwargs["options"] == {"projectId": "project"}
    certificate.assert_called_once_with("service.json")


def test_firebase_requires_project_id_before_admin_initialization(monkeypatch):
    import firebase_admin
    initialize = MagicMock()
    monkeypatch.setattr(firebase_admin, "initialize_app", initialize)

    with pytest.raises(AuthenticationProviderUnavailable, match="FIREBASE_PROJECT_ID"):
        FirebaseAuthenticationProvider().verify_token("signed")

    initialize.assert_not_called()


def test_startup_firebase_project_validation_is_clear():
    from api.app.infrastructure.firebase.auth import require_firebase_project_id

    with pytest.raises(RuntimeError, match="FIREBASE_PROJECT_ID"):
        require_firebase_project_id(None)
    assert require_firebase_project_id("drishti-detect") is None


def test_firebase_reuses_app_initialized_by_another_provider(monkeypatch):
    import firebase_admin
    from firebase_admin import auth

    app = MagicMock(project_id="project")
    get_app = MagicMock(side_effect=[ValueError("no app"), app])
    initialize = MagicMock(side_effect=ValueError("The default Firebase app already exists."))
    verify = MagicMock(return_value={"uid": "u"})
    monkeypatch.setattr(firebase_admin, "get_app", get_app)
    monkeypatch.setattr(firebase_admin, "initialize_app", initialize)
    monkeypatch.setattr(firebase_admin.credentials, "Certificate", MagicMock(return_value=object()))
    monkeypatch.setattr(auth, "verify_id_token", verify)

    provider = FirebaseAuthenticationProvider("project", "service.json")
    assert provider.verify_token("signed") == {"uid": "u"}

    initialize.assert_called_once()
    assert get_app.call_count == 2
    verify.assert_called_once_with("signed", app=app, check_revoked=True)


def test_firebase_initialization_logs_exact_error_message_in_development(monkeypatch, caplog):
    import firebase_admin

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setattr(firebase_admin, "get_app", MagicMock(side_effect=ValueError("no app")))
    monkeypatch.setattr(firebase_admin.credentials, "Certificate", MagicMock(return_value=object()))
    monkeypatch.setattr(
        firebase_admin, "initialize_app",
        MagicMock(side_effect=ValueError("Invalid service account certificate.")),
    )

    with pytest.raises(AuthenticationProviderUnavailable):
        FirebaseAuthenticationProvider("drishti-detect", "service.json").verify_token("signed")

    assert "error_type=ValueError" in caplog.text
    assert "error_message=Invalid service account certificate." in caplog.text


def test_firebase_unavailable_and_invalid_token_are_classified(monkeypatch):
    import firebase_admin
    from firebase_admin import auth
    monkeypatch.setattr(firebase_admin, "get_app", MagicMock(side_effect=RuntimeError("down")))
    with pytest.raises(AuthenticationProviderUnavailable):
        FirebaseAuthenticationProvider().verify_token("token")
    monkeypatch.setattr(firebase_admin, "get_app", MagicMock(return_value=object()))
    monkeypatch.setattr(auth, "verify_id_token", MagicMock(side_effect=ValueError("expired")))
    with pytest.raises(AuthenticationError):
        FirebaseAuthenticationProvider().verify_token("token")
    monkeypatch.setattr(auth, "verify_id_token", MagicMock(side_effect=auth.CertificateFetchError("offline", OSError("offline"))))
    with pytest.raises(AuthenticationProviderUnavailable):
        FirebaseAuthenticationProvider().verify_token("token")


@pytest.mark.parametrize(
    "detail",
    [
        "Token audience does not match project drishti-detect",
        "Token issuer must be https://securetoken.google.com/drishti-detect",
    ],
)
def test_firebase_invalid_id_token_logs_safe_sdk_diagnostic(monkeypatch, caplog, detail):
    import firebase_admin
    from firebase_admin import auth

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setattr(firebase_admin, "get_app", MagicMock(return_value=MagicMock(project_id="drishti-detect")))
    error = auth.InvalidIdTokenError(
        f"{detail}; email=person@example.test; Authorization: Bearer secret-header; "
        "token=eyJhbGci.eyJzdWI.verysecret"
    )
    monkeypatch.setattr(auth, "verify_id_token", MagicMock(side_effect=error))
    caplog.set_level("WARNING", logger="api.app.infrastructure.firebase.auth")

    with pytest.raises(AuthenticationError):
        FirebaseAuthenticationProvider("drishti-detect").verify_token("secret-id-token")

    assert "error_type=InvalidIdTokenError" in caplog.text
    assert detail in caplog.text
    assert "[redacted email]" in caplog.text
    assert "Bearer [redacted]" in caplog.text
    assert "[redacted token]" in caplog.text
    assert "person@example.test" not in caplog.text
    assert "secret-header" not in caplog.text
    assert "verysecret" not in caplog.text
    assert "secret-id-token" not in caplog.text


def test_firebase_rejects_preexisting_admin_app_for_wrong_project(monkeypatch):
    import firebase_admin
    monkeypatch.setattr(firebase_admin, "get_app", MagicMock(return_value=MagicMock(project_id="other-project")))
    with pytest.raises(AuthenticationProviderUnavailable):
        FirebaseAuthenticationProvider("drishti-detect").verify_token("token")


def test_auth_me_returns_internal_user_id_for_verified_firebase_uid(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.app.auth_routes import router

    repository = MagicMock()
    repository.get_by_firebase_uid = AsyncMock(return_value=User(
        "mongo-internal-42", "researcher@example.test", datetime.now(timezone.utc),
        {"firebase_uid": "firebase-user-7"},
    ))
    repository.update = AsyncMock(return_value=None)
    provider = MagicMock()
    provider.verify_token.return_value = {"uid": "firebase-user-7", "email": "researcher@example.test"}
    app = FastAPI()
    app.include_router(router)
    app.state.authentication_service = AuthenticationService(provider, repository)

    with TestClient(app) as client:
        response = client.get("/api/v2/auth/me", headers={"Authorization": "Bearer signed-firebase-token"})

    assert response.status_code == 200
    assert response.json()["firebase_uid"] == "firebase-user-7"
    assert response.json()["user_id"] == "mongo-internal-42"
    provider.verify_token.assert_called_once_with("signed-firebase-token")
    repository.get_by_firebase_uid.assert_awaited_once_with("firebase-user-7")


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer invalid"}])
def test_auth_me_missing_or_invalid_token_returns_401(headers):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.app.auth_routes import router

    provider = MagicMock()
    provider.verify_token.side_effect = AuthenticationError("invalid")
    app = FastAPI()
    app.include_router(router)
    app.state.authentication_service = AuthenticationService(provider, MagicMock())
    with TestClient(app) as client:
        response = client.get("/api/v2/auth/me", headers=headers)
    assert response.status_code == 401


def test_auth_me_database_unavailable_returns_503():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.app.auth_routes import router

    repository = MagicMock()
    repository.get_by_firebase_uid = AsyncMock(side_effect=RuntimeError("database offline"))
    provider = MagicMock()
    provider.verify_token.return_value = {"uid": "firebase-user-7"}
    app = FastAPI()
    app.include_router(router)
    app.state.authentication_service = AuthenticationService(provider, repository)
    with TestClient(app) as client:
        response = client.get("/api/v2/auth/me", headers={"Authorization": "Bearer valid"})
    assert response.status_code == 503
    assert response.json()["detail"] == "User identity synchronization unavailable."


def test_synchronization_updates_existing_user_and_resolves_duplicate_race():
    async def scenario():
        repo = MagicMock()
        repo.get_by_firebase_uid = AsyncMock(side_effect=[None, User("internal-1", "x@test", datetime.now(timezone.utc)), None, User("internal-2", None, datetime.now(timezone.utc))])
        repo.create = AsyncMock(side_effect=[RuntimeError("duplicate"), User("internal-2", None, datetime.now(timezone.utc))])
        repo.update = AsyncMock(return_value=None)
        service = AuthenticationService(TestAuthenticationProvider({"t": {"uid": "uid", "email": "x@test"}}), repo)
        identity = service.authenticate("t")
        await service.synchronize_user(identity)
        existing = User("internal-1", "x@test", datetime.now(timezone.utc), {"firebase_uid": "uid"})
        repo.get_by_firebase_uid = AsyncMock(side_effect=[existing, None])
        await service.synchronize_user(identity)
        repo.update.assert_awaited_once()
    run_async(scenario)


def test_test_provider_is_rejected_in_production():
    with pytest.raises(ValueError, match="disabled in production"):
        settings(auth_provider="test", app_environment="production")
