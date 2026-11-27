"""FastAPI application for the Drushti Detect EEG research tool."""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.inference import FinalFusionInference
from src.preprocessing import RecordingRejectedError
from src.ui_service import UIInputError

from .ingestion.routes import router as ingestion_router
from .model_adapter.routes import router as analyses_router
from .schemas import AnalysisResponse, HealthResponse, ReadyResponse
from .service import UploadTooLargeError, analyze_csv_upload
from .settings import Settings
from .infrastructure.mongodb.database import MongoDatabase
from .application.authentication import AuthenticationService
from .infrastructure.firebase.auth import FirebaseAuthenticationProvider, require_firebase_project_id
from .infrastructure.firebase.test_auth import TestAuthenticationProvider
from .infrastructure.mongodb.repositories import MongoUserRepository, MongoRecordingRepository, MongoAnalysisRepository, MongoExplanationRepository
from .infrastructure.storage.local.local_storage import LocalFileStorageProvider
from .infrastructure.storage.storage_service import StorageService
from .recording_management import router as recording_management_router
from .auth_routes import router as auth_router
from .persistent_analysis_routes import router as persistent_analyses_router
from .persistent_reports import router as persistent_reports_router


LOGGER = logging.getLogger(__name__)


class RequestTooLargeError(Exception):
    """Request body exceeded the configured ASGI receive limit."""


class RequestBodyLimitMiddleware:
    """Enforce a body limit for both declared and streamed request bodies."""

    def __init__(self, app, max_body_size_bytes):
        self.app = app
        self.max_body_size_bytes = max_body_size_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", ()))
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                response = JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )
                await response(scope, receive, send)
                return
            if declared_size < 0:
                response = JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )
                await response(scope, receive, send)
                return
            if declared_size > self.max_body_size_bytes:
                response = JSONResponse(
                    status_code=413,
                    content={"detail": "Request exceeds the configured size limit."},
                )
                await response(scope, receive, send)
                return

        received_size = 0

        async def limited_receive():
            nonlocal received_size
            message = await receive()
            if message["type"] == "http.request":
                received_size += len(message.get("body", b""))
                if received_size > self.max_body_size_bytes:
                    scope.setdefault("state", {})["request_body_too_large"] = True
                    raise RequestTooLargeError()
            return message

        await self.app(scope, limited_receive, send)


def create_app(settings=None, predictor_loader=None, database_factory=None, authentication_provider=None):
    """Build the service; loader injection keeps API tests checkpoint-free."""
    configuration = settings or Settings.from_env()
    loader = predictor_loader or FinalFusionInference.from_checkpoint
    db_factory = database_factory or MongoDatabase

    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = None
        app.state.model_load_error_type = None
        app.state.recordings = {}
        app.state.recordings_lock = asyncio.Lock()
        app.state.analyses = {}
        app.state.analyses_lock = asyncio.Lock()
        app.state.database = None
        app.state.database_error = None
        app.state.user_repository = None
        app.state.recording_repository = None
        app.state.analysis_repository = None
        app.state.explanation_repository = None
        app.state.file_storage = None
        mongodb_uri = getattr(configuration, "mongodb_uri", None)
        if mongodb_uri:
            database = db_factory(mongodb_uri, configuration.mongodb_database)
            try:
                await database.connect()
                app.state.database = database
                app.state.user_repository = MongoUserRepository(database.database)
                app.state.recording_repository = MongoRecordingRepository(database.database)
                app.state.analysis_repository = MongoAnalysisRepository(database.database)
                app.state.explanation_repository = MongoExplanationRepository(database.database)
            except Exception as error:
                app.state.database_error = type(error).__name__
                if getattr(configuration, "mongodb_required", False):
                    raise RuntimeError(
                        "MongoDB is required but startup initialization failed. "
                        "Check MONGODB_URI and Atlas network access."
                    ) from error
                LOGGER.error("MongoDB initialization failed (%s).", type(error).__name__)
        elif getattr(configuration, "mongodb_required", False):
            raise RuntimeError("MongoDB is required but MONGODB_URI is not configured.")
        provider = authentication_provider
        if isinstance(provider, TestAuthenticationProvider) and configuration.app_environment.strip().lower() in {"prod", "production"}:
            raise RuntimeError("The test authentication provider is disabled in production.")
        if provider is None:
            if configuration.auth_provider == "test":
                if configuration.app_environment.strip().lower() in {"prod", "production"}:
                    raise RuntimeError("The test authentication provider is disabled in production.")
                provider = TestAuthenticationProvider()
            else:
                require_firebase_project_id(configuration.firebase_project_id)
                provider = FirebaseAuthenticationProvider(
                    configuration.firebase_project_id,
                    configuration.firebase_credentials_path,
                )
        app.state.authentication_service = AuthenticationService(provider, app.state.user_repository)
        try:
            app.state.file_storage = StorageService(LocalFileStorageProvider(configuration.local_storage_path))
        except Exception as error:
            app.state.storage_error = type(error).__name__
            LOGGER.error("File storage initialization failed (%s).", type(error).__name__)
        # Phase 2: temporary in-memory recording store
        try:
            app.state.predictor = loader(
                str(configuration.checkpoint_path),
                device="cpu",
            )
        except Exception as error:
            app.state.model_load_error_type = type(error).__name__
            LOGGER.error(
                "Final fusion checkpoint initialization failed (%s).",
                app.state.model_load_error_type,
            )
        app.state.inference_semaphore = asyncio.Semaphore(
            configuration.max_concurrent_inference
        )
        try:
            yield
        finally:
            if app.state.database is not None:
                await app.state.database.close()
                app.state.database = None

    app = FastAPI(
        title="Drushti Detect API",
        description=(
            "Drushti Detect provides research-only EEG inference and Integrated "
            "Gradients explanations. Not a clinical diagnostic service."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = configuration

    app.add_middleware(
        RequestBodyLimitMiddleware,
        max_body_size_bytes=configuration.max_request_size_bytes,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(configuration.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "Authorization"],
    )

    # Mount persistent routers before legacy dynamic routes such as
    # /api/v2/recordings/{recording_id} and /api/v2/analyses/{analysis_id}.
    # Otherwise those routes capture the static "persistent" segment and
    # return a misleading not-found response before these handlers run.
    app.include_router(recording_management_router)
    app.include_router(persistent_analyses_router)
    app.include_router(persistent_reports_router)
    # Phase 2: mount legacy ingestion and analysis routers after static routes.
    app.include_router(ingestion_router)
    app.include_router(analyses_router)
    app.include_router(auth_router)

    @app.exception_handler(RequestTooLargeError)
    async def request_too_large_error_handler(_request, _error):
        return JSONResponse(
            status_code=413,
            content={"detail": "Request exceeds the configured size limit."},
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler_safe(request, error):
        if request.scope.get("state", {}).get("request_body_too_large"):
            return JSONResponse(
                status_code=413,
                content={"detail": "Request exceeds the configured size limit."},
            )
        return await http_exception_handler(request, error)

    @app.exception_handler(RequestValidationError)
    async def request_validation_error_handler(_request, _error):
        return JSONResponse(
            status_code=422,
            content={
                "detail": (
                    "Invalid request. Provide a CSV file and a numeric "
                    "sampling_rate in Hz."
                )
            },
        )

    @app.get("/health", response_model=HealthResponse)
    async def health():
        return HealthResponse()

    @app.get("/ready", response_model=ReadyResponse)
    async def ready(request: Request):
        if request.app.state.predictor is None:
            return JSONResponse(
                status_code=503,
                content={"detail": "The inference model is not ready."},
            )
        return ReadyResponse()

    @app.post("/api/v1/analyze", response_model=AnalysisResponse)
    async def analyze(
        request: Request,
        file: UploadFile = File(..., description="CSV with two numeric channels."),
        sampling_rate: float = Form(..., description="Sampling rate in Hz."),
    ):
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail="The inference model is not ready.",
            )

        semaphore = request.app.state.inference_semaphore
        try:
            await asyncio.wait_for(
                semaphore.acquire(),
                timeout=configuration.inference_wait_timeout_seconds,
            )
        except asyncio.TimeoutError as error:
            raise HTTPException(
                status_code=503,
                detail="Inference capacity is busy; retry the request shortly.",
            ) from error

        try:
            content = await file.read(configuration.max_upload_size_bytes + 1)
            if len(content) > configuration.max_upload_size_bytes:
                raise UploadTooLargeError(
                    "Upload exceeds the configured file-size limit."
                )
            return await run_in_threadpool(
                analyze_csv_upload,
                predictor,
                file.filename or "",
                content,
                sampling_rate,
                configuration,
            )
        except UploadTooLargeError as error:
            raise HTTPException(status_code=413, detail=str(error)) from error
        except UIInputError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except RecordingRejectedError as error:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Recording rejected by EEG quality checks "
                    f"({error.reason}; channel slots {error.channel_slots})."
                ),
            ) from error
        except HTTPException:
            raise
        except Exception as error:
            LOGGER.error("Recording analysis failed (%s).", type(error).__name__)
            raise HTTPException(
                status_code=500,
                detail="Analysis failed due to an internal inference error.",
            ) from None
        finally:
            try:
                await file.close()
            finally:
                semaphore.release()

    return app


app = create_app()
