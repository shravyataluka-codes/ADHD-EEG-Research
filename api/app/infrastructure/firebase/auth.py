"""Firebase Admin SDK token verification, isolated to infrastructure."""

from pathlib import Path
import logging
import os
import re

from api.app.repositories.auth_contracts import AuthenticationError, AuthenticationProviderUnavailable

LOGGER = logging.getLogger(__name__)


def require_firebase_project_id(project_id):
    if not project_id or not str(project_id).strip():
        raise RuntimeError(
            "Firebase authentication requires FIREBASE_PROJECT_ID. Set it to the existing Firebase project ID "
            "in the backend process environment or repository root .env file."
        )


def _development_mode():
    return os.getenv("APP_ENV", "development").strip().lower() not in {"prod", "production"}


def _safe_verification_error_message(error):
    """Keep useful SDK diagnostics while removing common identity secrets."""
    message = str(error)
    message = re.sub(r"\bBearer\s+\S+", "Bearer [redacted]", message, flags=re.IGNORECASE)
    message = re.sub(r"\beyJ[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b", "[redacted token]", message)
    message = re.sub(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b", "[redacted email]", message)
    message = re.sub(r"-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----", "[redacted private key]", message, flags=re.DOTALL)
    return message[:500]


class FirebaseAuthenticationProvider:
    def __init__(self, project_id=None, credentials_path=None):
        self.project_id = project_id
        self.credentials_path = Path(credentials_path) if credentials_path else None
        self._app = None

    def _get_app(self):
        if self._app is not None:
            return self._app
        try:
            require_firebase_project_id(self.project_id)
        except RuntimeError as error:
            raise AuthenticationProviderUnavailable(
                "FIREBASE_PROJECT_ID is required for Firebase Admin authentication. "
                "Set it to the existing Firebase project ID in the backend environment or repository root .env."
            ) from error
        try:
            import firebase_admin
            from firebase_admin import credentials
            try:
                app = firebase_admin.get_app()
            except ValueError:
                options = {"projectId": self.project_id} if self.project_id else None
                credential = credentials.Certificate(str(self.credentials_path)) if self.credentials_path else credentials.ApplicationDefault()
                try:
                    app = firebase_admin.initialize_app(credential, options=options)
                except ValueError:
                    # Another provider instance may have initialized the default
                    # app after our first get_app() call.
                    try:
                        app = firebase_admin.get_app()
                    except ValueError:
                        raise
            app_project_id = getattr(app, "project_id", None) or getattr(app, "options", {}).get("projectId")
            if self.project_id and app_project_id != self.project_id:
                raise RuntimeError("Firebase Admin app project does not match configured project.")
            self._app = app
            return app
        except Exception as error:
            if _development_mode():
                LOGGER.warning(
                    "Firebase Admin initialization failed (error_type=%s, project_configured=%s, credentials_path_configured=%s, credentials_file_exists=%s).",
                    type(error).__name__, bool(self.project_id), bool(self.credentials_path),
                    bool(self.credentials_path and self.credentials_path.is_file()),
                )
            raise AuthenticationProviderUnavailable("Firebase authentication is unavailable.") from error

    def verify_token(self, token):
        if not isinstance(token, str) or not token.strip():
            raise AuthenticationError("Bearer token is required.")
        try:
            from firebase_admin import auth
            decoded = auth.verify_id_token(token, app=self._get_app(), check_revoked=True)
            return decoded
        except AuthenticationError:
            raise
        except AuthenticationProviderUnavailable:
            raise
        except Exception as error:
            # Firebase token exception classes vary by SDK version; classify verification
            # failures as 401 and initialization/network failures as unavailable above.
            from firebase_admin import auth
            if _development_mode():
                LOGGER.warning(
                    "Firebase ID token verification failed (error_type=%s, project_id=%s, error_message=%s).",
                    type(error).__name__, self.project_id or "<unset>", _safe_verification_error_message(error),
                )
            if isinstance(error, auth.CertificateFetchError):
                raise AuthenticationProviderUnavailable("Firebase authentication is unavailable.") from error
            if isinstance(error, (
                auth.InvalidIdTokenError,
                auth.ExpiredIdTokenError,
                auth.RevokedIdTokenError,
                auth.UserDisabledError,
                ValueError,
                KeyError,
            )):
                raise AuthenticationError("Invalid or expired authentication token.") from error
            raise AuthenticationProviderUnavailable("Firebase authentication is unavailable.") from error
