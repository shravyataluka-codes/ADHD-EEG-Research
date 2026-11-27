"""Authenticated persistent recording operations (Phase 4.3)."""
import io
import logging
import uuid
from urllib.parse import quote
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from api.app.auth_routes import get_authenticated_user
from api.app.domain.entities import Recording
from api.app.ingestion.csv_reader import read_csv
from api.app.ingestion.mat_reader import AmbiguousStructureError, IngestionError, UnsupportedFormatError, read_mat
from api.app.infrastructure.storage.interfaces import StorageConflict, StorageError, StorageUnavailable
from api.app.ingestion.csv_reader import read_csv
from api.app.ingestion.mat_reader import read_mat
from api.app.ingestion.visualization import get_waveform
from api.app.ingestion.schemas_ingestion import WaveformChannelResponse, WaveformDataResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v2/recordings", tags=["Persistent recordings (Phase 4.3)"])


def _safe_name(name: str | None) -> str:
    # Store a basename for metadata only; it is never used to form a storage path.
    return Path((name or "upload").replace("\\", "/")).name[:255] or "upload"


def _metadata(rec: Recording):
    public = dict(rec.metadata)
    public.pop("storage_key", None)
    return {"recording_id": rec.id, **public}


def _dependencies(request: Request, user):
    if not user.application_user_id:
        raise HTTPException(503, "Persistent recording service unavailable: internal user identity is unavailable.")
    repo = getattr(request.app.state, "recording_repository", None)
    storage = getattr(request.app.state, "file_storage", None)
    if repo is None or storage is None or getattr(request.app.state, "database_error", None):
        raise HTTPException(503, "Persistent recording service unavailable.")
    return repo, storage


@router.post("/persistent/upload", status_code=201)
async def upload_persistent_recording(
    request: Request,
    file: UploadFile = File(...),
    sampling_rate_hz: float | None = Form(None),
    variable_name: str | None = Form(None),
    time_axis: int | None = Form(None),
    channel_axis: int | None = Form(None),
    task_index: int | None = Form(None),
    storage_slot: int | None = Form(None),
    user=Depends(get_authenticated_user),
):
    repo, storage = _dependencies(request, user)
    original = _safe_name(file.filename)
    suffix = Path(original).suffix.lower()
    if suffix not in {".csv", ".mat"}:
        raise HTTPException(415, "Supported file types are .csv and .mat.")
    max_bytes = request.app.state.settings.ingestion_max_upload_size_bytes
    chunks, size = [], 0
    while True:
        chunk = await file.read(min(1024 * 1024, max_bytes + 1 - size))
        if not chunk:
            break
        size += len(chunk)
        if size > max_bytes:
            await file.close()
            raise HTTPException(413, "Upload exceeds the configured size limit.")
        chunks.append(chunk)
    await file.close()
    content = b"".join(chunks)
    try:
        if suffix == ".csv":
            eeg = await run_in_threadpool(read_csv, content, original, sampling_rate_hz)
        else:
            eeg = await run_in_threadpool(
                read_mat, content, original, sampling_rate_hz, variable_name,
                time_axis, channel_axis, task_index=task_index,
                storage_slot=storage_slot,
            )
    except UnsupportedFormatError as exc:
        raise HTTPException(415, str(exc)) from exc
    except (AmbiguousStructureError, IngestionError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("EEG import failed")
        raise HTTPException(422, "EEG file could not be imported.") from exc

    now = datetime.now(timezone.utc)
    recording_id = str(uuid.uuid4())
    key = f"{uuid.uuid4().hex}{suffix}"
    storage_meta = {
        "original_filename": original, "storage_key": storage.reference(key),
        "file_format": suffix[1:], "file_size": size,
        "sampling_rate_hz": eeg.sampling_rate_hz, "n_channels": eeg.n_channels,
        "channel_names": eeg.channel_names, "n_samples": eeg.n_samples,
        "n_trials": eeg.n_trials, "dimensions": list(eeg.data_shape),
        "duration_seconds": eeg.duration_seconds, "import_status": eeg.import_status,
        "validation": {"warnings": eeg.warnings, "errors": eeg.errors},
        "quality": {}, "provenance": {"source": eeg.provenance, "source_metadata": eeg.source_metadata},
        "created_at": now, "updated_at": now,
    }
    try:
        await run_in_threadpool(storage.save, key, io.BytesIO(content), max_bytes=max_bytes)
    except StorageConflict as exc:
        raise HTTPException(503, "Storage key collision; retry the upload.") from exc
    except StorageError as exc:
        logger.exception("Recording file storage failed")
        raise HTTPException(503, "Recording storage is unavailable.") from exc
    try:
        created = await repo.create(Recording(id=recording_id, owner_id=user.application_user_id, created_at=now, metadata=storage_meta))
    except Exception as exc:
        try:
            await run_in_threadpool(storage.delete, key)
        except Exception:
            logger.exception("Compensating file cleanup failed for recording %s", recording_id)
        logger.exception("Recording metadata persistence failed")
        raise HTTPException(503, "Recording metadata could not be persisted.") from exc
    # Keep the Phase 2 canonical representation available for this process's analysis endpoints.
    eeg.recording_id = recording_id
    request.app.state.recordings[recording_id] = eeg
    return _metadata(created)


@router.get("/persistent")
async def list_persistent_recordings(
    request: Request,
    user=Depends(get_authenticated_user),
    limit: int = Query(default=100, ge=1, le=100),
    skip: int = Query(default=0, ge=0),
):
    repo, _ = _dependencies(request, user)
    try:
        rows = await repo.list_owned(user.application_user_id, limit=limit, skip=skip)
    except Exception as exc:
        logger.exception("Recording listing failed")
        raise HTTPException(503, "Recording storage is unavailable.") from exc
    return {"recordings": [_metadata(row) for row in rows], "total_count": len(rows)}


async def _owned(request, recording_id, user):
    repo, storage = _dependencies(request, user)
    row = await repo.get_owned(recording_id, user.application_user_id)
    if row is None:
        raise HTTPException(404, "Recording not found.")
    return row, storage


@router.get("/persistent/{recording_id}")
async def get_persistent_recording(request: Request, recording_id: str, user=Depends(get_authenticated_user)):
    row, _ = await _owned(request, recording_id, user)
    return _metadata(row)


@router.get("/persistent/{recording_id}/download")
async def download_persistent_recording(request: Request, recording_id: str, user=Depends(get_authenticated_user)):
    row, storage = await _owned(request, recording_id, user)
    key = row.metadata.get("storage_key")
    try:
        stream = await run_in_threadpool(storage.retrieve, key)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Stored recording file is missing.") from exc
    except StorageError as exc:
        raise HTTPException(503, "Recording storage is unavailable.") from exc
    filename = quote(row.metadata.get("original_filename", "recording"), safe="")
    return StreamingResponse(stream, media_type="application/octet-stream", headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}"})


@router.post("/persistent/{recording_id}/load")
async def load_persistent_recording(request: Request, recording_id: str, user=Depends(get_authenticated_user)):
    """Rehydrate the canonical Phase 2 EEGRecording representation on demand."""
    row, storage = await _owned(request, recording_id, user)
    key = row.metadata.get("storage_key")
    try:
        stream = await run_in_threadpool(storage.retrieve, key)
        try:
            content = await run_in_threadpool(stream.read)
        finally:
            stream.close()
    except FileNotFoundError as exc:
        raise HTTPException(404, "Stored recording file is missing.") from exc
    except StorageError as exc:
        raise HTTPException(503, "Recording storage is unavailable.") from exc
    metadata = row.metadata
    try:
        if metadata["file_format"] == "csv":
            eeg = await run_in_threadpool(read_csv, content, metadata["original_filename"], metadata.get("sampling_rate_hz"))
        elif metadata.get("file_format") == "mat":
            provenance = metadata.get("provenance", {})
            source = provenance.get("source_metadata", {})
            eeg = await run_in_threadpool(
                read_mat, content, metadata["original_filename"],
                metadata.get("sampling_rate_hz"), source.get("variable_name"),
                source.get("time_axis"), source.get("channel_axis"),
                task_index=source.get("task_index"),
                storage_slot=source.get("storage_slot"),
            )
        else:
            raise HTTPException(422, "Stored recording format is unsupported.")
    except HTTPException:
        raise
    except UnsupportedFormatError as exc:
        raise HTTPException(415, str(exc)) from exc
    except (AmbiguousStructureError, IngestionError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("Persisted recording could not be reloaded")
        raise HTTPException(422, "Stored recording could not be imported.") from exc
    eeg.recording_id = recording_id
    request.app.state.recordings[recording_id] = eeg
    return {"recording_id": recording_id, "loaded": True}


@router.get("/persistent/{recording_id}/waveform", response_model=WaveformDataResponse)
async def get_persistent_waveform(
    request: Request,
    recording_id: str,
    start_s: float | None = None,
    end_s: float | None = None,
    trial_index: int = 0,
    max_points: int = 2000,
    user=Depends(get_authenticated_user),
):
    """Return downsampled waveform data only after persistent ownership checks."""
    if trial_index < 0 or max_points < 10 or max_points > 2000:
        raise HTTPException(422, "trial_index must be non-negative and max_points must be between 10 and 2000.")
    row, storage = await _owned(request, recording_id, user)
    metadata = row.metadata
    try:
        stream = await run_in_threadpool(storage.retrieve, metadata.get("storage_key"))
        try:
            content = await run_in_threadpool(stream.read)
        finally:
            stream.close()
    except FileNotFoundError as exc:
        raise HTTPException(404, "Stored recording file is missing.") from exc
    except StorageError as exc:
        raise HTTPException(503, "Recording storage is unavailable.") from exc
    try:
        if metadata.get("file_format") == "csv":
            eeg = await run_in_threadpool(read_csv, content, metadata["original_filename"], metadata.get("sampling_rate_hz"))
        elif metadata.get("file_format") == "mat":
            source = metadata.get("provenance", {}).get("source_metadata", {})
            eeg = await run_in_threadpool(
                read_mat, content, metadata["original_filename"],
                metadata.get("sampling_rate_hz"), source.get("variable_name"),
                source.get("time_axis"), source.get("channel_axis"),
                task_index=source.get("task_index"),
                storage_slot=source.get("storage_slot"),
            )
        else:
            raise HTTPException(422, "Stored recording format is unsupported.")
        # The inspection UI has two channel slots. Do not serialize every
        # channel from a large MAT array when only the first two are displayed.
        channel_indices = list(range(min(2, eeg.n_channels)))
        waveform = await run_in_threadpool(get_waveform, eeg, channel_indices, start_s, end_s, None, None, max_points, trial_index)
    except HTTPException:
        raise
    except UnsupportedFormatError as exc:
        raise HTTPException(415, str(exc)) from exc
    except (AmbiguousStructureError, IngestionError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except IndexError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("Persisted waveform could not be generated")
        raise HTTPException(422, "Stored recording could not be visualized.") from exc
    return WaveformDataResponse(
        recording_id=recording_id,
        trial_index=trial_index if eeg.n_trials and eeg.n_trials > 1 else None,
        time_axis_unit=waveform.time_axis_unit,
        sampling_rate_hz=waveform.sampling_rate_hz,
        time_axis_note=waveform.time_axis_note,
        downsampling_note=waveform.downsampling_note,
        channels=[WaveformChannelResponse(
            channel_index=channel.channel_index,
            channel_name=channel.channel_name,
            time_values=channel.time_values,
            amplitude_values=channel.amplitude_values,
            n_original_samples=channel.n_original_samples,
            stride=channel.stride,
        ) for channel in waveform.channels],
    )


@router.delete("/persistent/{recording_id}", status_code=204)
async def delete_persistent_recording(request: Request, recording_id: str, user=Depends(get_authenticated_user)):
    row, storage = await _owned(request, recording_id, user)
    owner_id = user.application_user_id
    analysis_repository = getattr(request.app.state, "analysis_repository", None)
    explanation_repository = getattr(request.app.state, "explanation_repository", None)
    if analysis_repository is None or explanation_repository is None:
        raise HTTPException(503, "Recording relationship cleanup is unavailable.")
    try:
        # Both bulk deletes are unbounded and owner scoped. Explanation records
        # carry recording_id as well as analysis_id, so repeated analyses are
        # cleaned without truncating at the history pagination limit.
        await explanation_repository.delete_for_recording(recording_id, owner_id)
        await analysis_repository.delete_for_recording(recording_id, owner_id)
    except Exception as exc:
        logger.exception("Recording relationship cleanup failed")
        raise HTTPException(503, "Related analysis records could not be cleaned up.") from exc
    key = row.metadata.get("storage_key")
    try:
        await run_in_threadpool(storage.delete, key)
    except StorageError as exc:
        logger.exception("Recording file deletion failed")
        raise HTTPException(503, "Recording storage is unavailable.") from exc
    if not await request.app.state.recording_repository.delete_owned(recording_id, owner_id):
        raise HTTPException(503, "Recording metadata could not be deleted.")
    request.app.state.recordings.pop(recording_id, None)
