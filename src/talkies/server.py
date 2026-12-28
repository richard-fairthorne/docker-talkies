"""FastAPI app — OpenAI-compatible speech endpoints + resource-mgmt API.

Endpoints (mirror the speaches surface where possible so the LiteLLM resource
manager can drive both with the same client code):

  GET    /healthz                          unauthenticated liveness
  GET    /api/ready                        readiness: 200 iff TALKIES_PRELOAD models are loaded
  GET    /v1/models                        list configured model_ids (with modality)
  GET    /v1/audio/voices                  list TTS voices by model
  GET    /api/ps                           list currently loaded model_ids
  DELETE /api/ps/{model_id}                evict one model from VRAM/RAM
  POST   /unload                           evict all loaded models
  POST   /v1/audio/transcriptions          OpenAI-compatible ASR
  POST   /v1/audio/speech                  OpenAI-compatible TTS

The DELETE /api/ps/{model_id} path accepts URL-encoded model_ids so the LiteLLM
resource manager's existing `model_id.replace("/", "%2F")` call works against
both speaches and this service.
"""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import unquote

import json
import tempfile
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from . import config
from . import downloads as downloads_mod
from . import files as files_mod
from . import tts as tts_mod
from .audio import (
    AudioConversionError,
    NotStereoError,
    to_wav_16k_mono,
    to_wav_16k_split_lr,
)
from .auth import BearerAuthMiddleware
from .logging import configure as configure_logging
from .mcp_server import build_mcp_server
from .models import build_backends, is_asr_backend, is_tts_backend
from .models.base import TranscribeResult


async def _wait_for_gpu_drain() -> None:
    """Block until in-flight CUDA deallocations have actually completed.

    Each backend's ``unload()`` calls ``torch.cuda.empty_cache()`` and
    returns. That call hands the work to the CUDA driver which finishes
    asynchronously — the Python side gets control back BEFORE the GPU
    blocks are actually returned to the allocator pool. On a memory-tight
    host the next ``backend.get_model()`` then races against the still-
    freeing buffers and the load OOMs (typical failure: ctranslate2 +
    NeMo back-to-back on a single GPU).

    A single ``torch.cuda.synchronize()`` waits for the device to finish
    every queued op, including the dealloc work, before we return. Cheap
    when the device is already idle (microseconds); the right barrier
    otherwise. Importing torch lazily so non-CUDA images stay light.
    """

    def _sync() -> None:
        try:
            import torch
        except ImportError:
            return
        if not torch.cuda.is_available():
            return
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    await asyncio.to_thread(_sync)


_VERBOSE_FORMATS = {"verbose_json", "srt", "vtt"}


log = logging.getLogger("talkies.server")


def _resolve_device(req: str) -> str:
    if req != "auto":
        return req
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


REGISTRY = config.load_registry()
DEVICE = _resolve_device(config.DEVICE)
BACKENDS = build_backends(REGISTRY, DEVICE)


async def _idle_sweeper() -> None:
    """Unload backends idle longer than TALKIES_MODEL_TTL."""
    while True:
        try:
            await asyncio.sleep(config.SWEEPER_INTERVAL_SECONDS)
            ttl = config.MODEL_IDLE_TIMEOUT_SECONDS
            if ttl <= 0:
                continue
            for model_id, backend in BACKENDS.items():
                if not backend.loaded():
                    continue
                last = backend.last_used_secs_ago()
                if last is None:
                    continue
                if last < ttl:
                    continue
                log.info(
                    "idle sweeper: unloading %s (idle %.1fs >= %.1fs)",
                    model_id,
                    last,
                    ttl,
                )
                try:
                    await backend.unload()
                except Exception:  # noqa: BLE001
                    log.exception("idle sweeper: unload %s failed", model_id)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("idle sweeper iteration failed")


_sweeper_task: asyncio.Task[None] | None = None
_async_job_sweeper_task: asyncio.Task[None] | None = None

# In-flight async transcription counter for concurrency limiting.
# When _active_async_jobs >= TALKIES_MAX_CONCURRENT_ASYNC (default 1),
# the POST /v1/audio/transcriptions/async endpoint returns 503 so the
# callrecording-processor can release the job back to the pending queue.
_active_async_jobs: int = 0
_shutting_down: bool = False


# ---------------------------------------------------------------------------
# Async transcription job store
# ---------------------------------------------------------------------------

_ASYNC_JOB_TTL_SECONDS = 3600
_ASYNC_JOB_SWEEPER_INTERVAL = 300

_JOBS_DIR = Path(os.environ.get("TALKIES_JOBS_DIR", "/data/jobs"))


def _write_job(job_id: str, data: dict[str, Any]) -> None:
    _JOBS_DIR.mkdir(parents=True, exist_ok=True)
    path = _JOBS_DIR / f"{job_id}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=str))
    tmp.rename(path)


def _read_job(job_id: str) -> dict[str, Any] | None:
    path = _JOBS_DIR / f"{job_id}.json"
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def _delete_job(job_id: str) -> None:
    try:
        (_JOBS_DIR / f"{job_id}.json").unlink()
    except OSError:
        pass


async def _async_job_sweeper() -> None:
    while True:
        try:
            await asyncio.sleep(_ASYNC_JOB_SWEEPER_INTERVAL)
            if not _JOBS_DIR.exists():
                continue
            now = time.time()
            for f in _JOBS_DIR.glob("*.json"):
                try:
                    job = json.loads(f.read_text())
                except (json.JSONDecodeError, OSError):
                    continue
                completed = job.get("completed_at")
                if completed and (now - float(completed)) > _ASYNC_JOB_TTL_SECONDS:
                    f.unlink(missing_ok=True)
                    log.debug("async job sweeper: removed expired job %s", f.stem)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("async job sweeper iteration failed")


# Forward-declared so _lifespan can drive its session_manager.run() — the
# actual FastMCP instance is built (and assigned here) further down, after
# `load_audio_from_path` / `run_transcription_pipeline` exist, since both
# are injected as callables into the MCP tools.
MCP_SERVER: Any = None


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    files_mod.ensure_base(config.FILES_DIR)
    log.info(
        "talkies starting: device=%s models=%s ttl=%.0fs files_dir=%s auth=%s",
        DEVICE,
        list(BACKENDS.keys()),
        config.MODEL_IDLE_TIMEOUT_SECONDS,
        config.FILES_DIR,
        "on" if config.AUTH_TOKEN else "off",
    )

    for model_id in config.PRELOAD:
        if model_id not in BACKENDS:
            log.warning("preload: unknown model %s — skipping", model_id)
            continue
        log.info("preload: %s", model_id)
        try:
            await BACKENDS[model_id].get_model()
        except Exception:  # noqa: BLE001
            log.exception("preload %s failed", model_id)

    global _sweeper_task, _async_job_sweeper_task
    _sweeper_task = asyncio.create_task(_idle_sweeper(), name="talkies-sweeper")
    _async_job_sweeper_task = asyncio.create_task(
        _async_job_sweeper(), name="talkies-async-job-sweeper"
    )
    try:
        # MCP's streamable HTTP transport needs its session manager
        # running for the lifetime of the app.
        async with MCP_SERVER.session_manager.run():
            yield
    finally:
        global _shutting_down
        _shutting_down = True
        log.info("graceful shutdown: rejecting new jobs, waiting for %d in-flight", _active_async_jobs)

        while _active_async_jobs > 0:
            log.info("graceful shutdown: %d in-flight job(s) remaining", _active_async_jobs)
            await asyncio.sleep(1)

        for task in (_sweeper_task, _async_job_sweeper_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass


app = FastAPI(
    title="talkies",
    description=(
        "OpenAI-compatible speech wrapper — /v1/audio/transcriptions over "
        "Whisper / Parakeet / Canary ASR + /v1/audio/speech over Kokoro TTS. "
        "Lazy-loads models on first request, idle-unloads after TALKIES_MODEL_TTL."
    ),
    lifespan=_lifespan,
)


class _MCPSlashRewriteMiddleware:
    """Rewrite ``/v1/mcp`` to ``/v1/mcp/`` before routing.

    Starlette's ``Mount("/v1/mcp", ...)`` serves requests at ``/v1/mcp/*``
    but emits a 307 redirect for the bare ``/v1/mcp`` form. Compliant
    clients re-POST to the new location, but enough MCP clients / curl
    scripts trip on it that rewriting the path here is cheaper than the
    docs churn of "remember the trailing slash".
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") == "http" and scope.get("path") == "/v1/mcp":
            scope = dict(scope)
            scope["path"] = "/v1/mcp/"
            scope["raw_path"] = b"/v1/mcp/"
        await self.app(scope, receive, send)


# Optional bearer auth covers EVERY route — including the mounted MCP
# sub-app. Pass-through when AUTH_TOKEN is empty (the historical default).
app.add_middleware(BearerAuthMiddleware, token=config.AUTH_TOKEN)
# Outermost: normalise `/v1/mcp` -> `/v1/mcp/` so the Mount redirect
# never fires. Has to wrap the auth middleware so the rewritten path is
# what auth + routing see.
app.add_middleware(_MCPSlashRewriteMiddleware)


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {"ok": True, "device": DEVICE, "models": list(BACKENDS.keys())}


@app.get("/api/ready")
def ready() -> JSONResponse:
    """Readiness: 200 once every TALKIES_PRELOAD slug is loaded, 503 before.

    Lets the orchestrator hold a pod out of Service rotation until its
    preloaded model is actually resident (first-boot prefetch + model load
    can take minutes on cold NFS). Always 200 when TALKIES_PRELOAD is
    empty — nothing is promised, so nothing can be pending. Slugs not in
    the registry are skipped: preload logs a warning for them and they can
    never become resident, so gating on them would pin the pod NotReady
    forever.
    """
    preload = [mid for mid in config.PRELOAD if mid in BACKENDS]
    waiting = [mid for mid in preload if not BACKENDS[mid].loaded()]
    if waiting:
        return JSONResponse(
            {"ready": False, "waiting_for": waiting},
            status_code=503,
        )
    return JSONResponse(
        {
            "ready": True,
            "models": {mid: BACKENDS[mid].loaded() for mid in preload},
        }
    )


def _modality_of(model_id: str) -> str:
    backend = BACKENDS[model_id]
    if is_tts_backend(backend):
        return "tts"
    return "asr"


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": mid,
                "object": "model",
                "owned_by": "talkies",
                "modality": _modality_of(mid),
            }
            for mid in BACKENDS.keys()
        ],
    }


@app.get("/v1/audio/voices")
def list_voices() -> dict[str, Any]:
    """List available TTS voices across all loaded TTS models.

    Returned shape: ``{"voices": [{"voice": str, "model": str,
    "default": bool, "origin": str?}]}``. Pass any ``voice`` value to
    ``POST /v1/audio/speech`` together with its ``model`` slug — voices
    are not interchangeable across models (each TTS engine owns its own
    catalog).

    ``origin`` is set to ``"builtin"`` (shipped in the image) or
    ``"custom"`` (mounted via ``/data/custom-voices/``) for backends that
    expose a ``voice_origins()`` method; omitted otherwise.
    """
    out: list[dict[str, Any]] = []
    for mid, backend in BACKENDS.items():
        if not is_tts_backend(backend):
            continue
        try:
            default = backend.default_voice()
            catalog = backend.voices()
        except RuntimeError as exc:
            log.warning("voice listing failed for %s: %s", mid, exc)
            continue
        origins: dict[str, str] = {}
        if hasattr(backend, "voice_origins"):
            try:
                origins = backend.voice_origins()
            except Exception:  # noqa: BLE001
                log.exception("voice_origins() failed for %s", mid)
        for v in catalog:
            entry: dict[str, Any] = {"voice": v, "model": mid, "default": v == default}
            if v in origins:
                entry["origin"] = origins[v]
            out.append(entry)
    return {"voices": out}


@app.get("/api/ps")
def list_loaded() -> dict[str, Any]:
    return {
        "models": [
            {
                "id": mid,
                "repo": BACKENDS[mid].repo,
                "loaded": BACKENDS[mid].loaded(),
                "idle_seconds": BACKENDS[mid].last_used_secs_ago(),
            }
            for mid in BACKENDS.keys()
            if BACKENDS[mid].loaded()
        ]
    }


@app.delete("/api/ps/{model_id:path}")
async def unload_one(model_id: str) -> JSONResponse:
    decoded = unquote(model_id)
    backend = BACKENDS.get(decoded)
    if backend is None:
        return JSONResponse({"detail": f"unknown model {decoded!r}"}, status_code=404)
    if not backend.loaded():
        return JSONResponse({"detail": "not loaded"}, status_code=404)
    await backend.unload()
    return JSONResponse({"unloaded": decoded}, status_code=200)


@app.post("/unload")
async def unload_all() -> dict[str, Any]:
    unloaded = []
    for model_id, backend in BACKENDS.items():
        if not backend.loaded():
            continue
        try:
            await backend.unload()
            unloaded.append(model_id)
        except Exception:  # noqa: BLE001
            log.exception("unload %s failed", model_id)
    return {"unloaded": unloaded}


_DIARIZATION_TRUE = {"true", "1", "yes", "on"}


def _parse_diarization(raw: str | None) -> bool:
    if raw is None:
        return False
    return raw.strip().lower() in _DIARIZATION_TRUE


async def load_audio_from_path(file_path: str) -> tuple[bytes, str]:
    """Return ``(raw_bytes, original_name)`` for a URL or staged-file path.

    Raises ``downloads_mod.DownloadError`` / ``files_mod.FilePathError`` for
    bad input, ``FileNotFoundError`` if a staged path is missing. The
    ``TALKIES_MAX_UPLOAD_BYTES`` cap intentionally does NOT apply here —
    the file already lives on disk (or got fetched into the cache under
    the URL-download cap), and this function just hands the bytes back.
    """
    if downloads_mod.is_url(file_path):
        src_path = await downloads_mod.ensure_downloaded(file_path)
    else:
        rel = files_mod.sanitize_path(file_path)
        src_path = files_mod.resolve_under(config.FILES_DIR, rel)
        if not src_path.is_file():
            raise FileNotFoundError(f"file_path not found: {file_path}")
    raw = await asyncio.to_thread(src_path.read_bytes)
    return raw, src_path.name


class SpeechRequest(BaseModel):
    """OpenAI-compatible POST body for ``/v1/audio/speech``.

    ``instructions`` controls speech style for backends that support it
    (Qwen3-TTS: passed as the ``instruct`` parameter to ``generate_voice_clone``;
    works best in ICL mode i.e. when a ``.txt`` transcript exists for the voice).
    Ignored by Kokoro, which has no instruction-prompt input.
    ``speed`` clamped to 0.25-4.0 (matches OpenAI's documented range).
    """

    model: str
    input: str
    voice: str | None = None
    response_format: str | None = None
    speed: float | None = Field(default=None, ge=0.25, le=4.0)
    instructions: str | None = None
    # Non-OpenAI extra params — OpenAI SDKs send via extra_body={...}; cURL just
    # adds JSON keys. All are silently ignored by backends that don't use them
    # (Kokoro). Qwen3-TTS reads them across all three modes.
    #
    # `language`           — spoken language (Qwen3 custom_voice / voice_design;
    #                        base mode reads voice's sibling .lang file first).
    # `temperature`        — sampler temperature (Qwen3 only; default 0.9).
    # `top_k`              — top-k truncation (Qwen3 only; default 50).
    # `top_p`              — nucleus sampling (Qwen3 only; default 1.0).
    # `repetition_penalty` — penalize codec-token repeats (Qwen3 only; default 1.05).
    # `max_new_tokens`     — codec-step cap (Qwen3 only; default 2048 = model max).
    # `do_sample`          — false = greedy decode (Qwen3 only; default true).
    language: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_k: int | None = Field(default=None, ge=1, le=1000)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repetition_penalty: float | None = Field(default=None, ge=0.5, le=2.0)
    max_new_tokens: int | None = Field(default=None, ge=1, le=2048)
    do_sample: bool | None = None


@app.post("/v1/audio/speech")
async def speech(body: SpeechRequest) -> Response:
    model = body.model
    if log.isEnabledFor(logging.DEBUG):
        # Full request body — DEBUG only, PII-bearing (input text +
        # instructions). Logged before validation so rejected requests are
        # captured too. `input_len` stays visible at higher levels' mental
        # model; the raw text is DEBUG-gated.
        log.debug(
            "tts request",
            extra={
                "endpoint": "/v1/audio/speech",
                "req_model": model,
                "req_voice": body.voice,
                "req_response_format": body.response_format,
                "req_speed": body.speed,
                "req_language": body.language,
                "req_instructions": body.instructions,
                "req_sampling": {
                    "temperature": body.temperature,
                    "top_k": body.top_k,
                    "top_p": body.top_p,
                    "repetition_penalty": body.repetition_penalty,
                    "max_new_tokens": body.max_new_tokens,
                    "do_sample": body.do_sample,
                },
                "input_len": len(body.input),
                "input_text": body.input,
            },
        )
    if model not in BACKENDS:
        raise HTTPException(
            status_code=404,
            detail=f"unknown model {model!r}; configured: {list(BACKENDS.keys())}",
        )
    backend = BACKENDS[model]
    if not is_tts_backend(backend):
        raise HTTPException(
            status_code=400,
            detail=f"model {model!r} is not a TTS model — try /v1/audio/transcriptions",
        )

    try:
        default_voice = backend.default_voice()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    voice = body.voice or default_voice
    catalog = backend.voices()
    if voice not in catalog:
        raise HTTPException(
            status_code=400,
            detail=(
                f"unknown voice {voice!r} for model {model!r}; "
                f"{len(catalog)} voice(s) available — call GET /v1/audio/voices "
                "to list them"
            ),
        )

    fmt = (body.response_format or "mp3").lower()
    if fmt not in tts_mod.SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"unsupported response_format {fmt!r}; supported: "
                f"{list(tts_mod.SUPPORTED_FORMATS)}"
            ),
        )

    speed = body.speed if body.speed is not None else 1.0

    if not body.input.strip():
        raise HTTPException(status_code=400, detail="input text is empty")

    # Sibling eviction — TTS competes with ASR for the same VRAM/RAM pool.
    siblings = [(mid, b) for mid, b in BACKENDS.items() if mid != model and b.loaded()]
    if siblings:
        log.info(
            "evicting %d sibling backend(s) before loading %s (tts): %s",
            len(siblings),
            model,
            [mid for mid, _ in siblings],
        )
        await asyncio.gather(*(b.unload() for _, b in siblings), return_exceptions=True)
        await _wait_for_gpu_drain()

    # PCM streaming path — only when the backend natively supports it
    # (currently Qwen3-TTS only). Yields int16 LE PCM chunks as they are
    # decoded; no container header. The X-Sample-Rate header signals the
    # waveform parameters to the client.
    # Non-OpenAI sampling knobs (Qwen3-TTS only — Kokoro silently drops).
    # Pack into a single dict so the backend signature stays clean as we
    # add or remove knobs over time.
    sampling: dict[str, Any] = {
        k: v
        for k, v in {
            "temperature": body.temperature,
            "top_k": body.top_k,
            "top_p": body.top_p,
            "repetition_penalty": body.repetition_penalty,
            "max_new_tokens": body.max_new_tokens,
            "do_sample": body.do_sample,
        }.items()
        if v is not None
    }

    if fmt == "pcm" and hasattr(backend, "synthesize_stream"):
        chunk_size = config.QWEN3_STREAM_CHUNK_SIZE
        if log.isEnabledFor(logging.DEBUG):
            log.debug(
                "tts stream start",
                extra={
                    "resp_model": model,
                    "resp_voice": voice,
                    "resp_format": fmt,
                    "resp_sample_rate": backend.sample_rate,  # type: ignore[union-attr]
                    "chunk_size": chunk_size,
                },
            )

        async def _pcm_stream() -> AsyncIterator[bytes]:
            try:
                async for chunk in backend.synthesize_stream(  # type: ignore
                    body.input,
                    voice=voice,
                    speed=speed,
                    instructions=body.instructions,
                    language=body.language,
                    sampling=sampling,
                    chunk_size=chunk_size,
                ):
                    yield chunk
            except (ValueError, FileNotFoundError, RuntimeError) as exc:
                # Headers are already committed; log and stop the stream.
                log.error("qwen3_tts streaming error (stream aborted): %s", exc)

        return StreamingResponse(
            _pcm_stream(),
            media_type="application/octet-stream",
            headers={"X-Sample-Rate": str(backend.sample_rate)},  # type: ignore
        )

    try:
        synth = await backend.synthesize(
            body.input,
            voice=voice,
            speed=speed,
            instructions=body.instructions,
            language=body.language,
            sampling=sampling,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        audio_bytes, content_type = await tts_mod.encode_audio(
            synth.pcm_int16, synth.sample_rate, fmt
        )
    except tts_mod.TTSEncodingError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if log.isEnabledFor(logging.DEBUG):
        log.debug(
            "tts response",
            extra={
                "resp_model": model,
                "resp_voice": voice,
                "resp_format": fmt,
                "resp_sample_rate": synth.sample_rate,
                "resp_bytes": len(audio_bytes),
                "resp_content_type": content_type,
            },
        )
    return Response(content=audio_bytes, media_type=content_type)


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile | None = File(default=None),
    file_path: str | None = Form(default=None),
    model: str = Form(...),
    language: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    prompt: str | None = Form(default=None),
    temperature: float | None = Form(default=None),
    timestamp_granularities: list[str] = Form(
        default=[], alias="timestamp_granularities[]"
    ),
    diarization: str | None = Form(default=None),
) -> Any:
    if _shutting_down:
        return JSONResponse(
            status_code=503,
            content={"detail": "server shutting down", "busy": True},
        )
    if log.isEnabledFor(logging.DEBUG):
        log.debug(
            "asr request",
            extra={
                "endpoint": "/v1/audio/transcriptions",
                "req_model": model,
                "req_language": language,
                "req_response_format": response_format,
                "req_diarization": diarization,
                "req_timestamp_granularities": timestamp_granularities,
                "req_prompt": prompt,
                "req_temperature": temperature,
                "req_has_upload": file is not None and (file.filename or "") != "",
                "req_file_path": file_path,
            },
        )
    del prompt, temperature  # accepted for OpenAI compatibility, not used

    has_upload = file is not None and (file.filename or "") != ""
    has_path = file_path is not None and file_path.strip() != ""
    if has_upload == has_path:
        raise HTTPException(
            status_code=400,
            detail="must specify exactly one of `file` (multipart upload) "
            "or `file_path` (path under /v1/files)",
        )

    if model not in BACKENDS:
        raise HTTPException(
            status_code=404,
            detail=f"unknown model {model!r}; configured: {list(BACKENDS.keys())}",
        )
    if not is_asr_backend(BACKENDS[model]):
        raise HTTPException(
            status_code=400,
            detail=f"model {model!r} is not an ASR model — try /v1/audio/speech",
        )

    do_diarize = _parse_diarization(diarization)

    if has_upload:
        assert file is not None  # for type checkers; has_upload guarantees this
        raw = await file.read()
        if len(raw) > config.MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"upload too large ({len(raw)} bytes "
                    f"> {config.MAX_UPLOAD_BYTES})"
                ),
            )
        original_name = file.filename or "audio"
    else:
        assert file_path is not None
        try:
            raw, original_name = await load_audio_from_path(file_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (downloads_mod.DownloadError, files_mod.FilePathError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        payload = await run_transcription_pipeline(
            raw=raw,
            original_name=original_name,
            model=model,
            language=language,
            response_format=response_format,
            do_diarize=do_diarize,
            granularities=timestamp_granularities,
        )
    except KeyError as exc:
        # Race: model went away between the 404 check above and the
        # pipeline's own check (config reload, etc.). Map to 404.
        raise HTTPException(
            status_code=404,
            detail=f"unknown model {exc.args[0]!r}",
        ) from exc
    except NotStereoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AudioConversionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    fmt = (response_format or "json").lower()
    if log.isEnabledFor(logging.DEBUG):
        transcript = payload.get("text") if isinstance(payload, dict) else payload
        log.debug(
            "asr transcript",
            extra={
                "resp_model": model,
                "resp_format": fmt,
                "resp_source": original_name,
                "resp_bytes": len(raw),
                "transcript": transcript,
            },
        )
    return _wrap_payload(payload, fmt=fmt)


@app.post("/v1/audio/transcriptions/async")
async def transcribe_async(
    file: UploadFile | None = File(default=None),
    file_path: str | None = Form(default=None),
    model: str = Form(...),
    language: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    diarization: str | None = Form(default=None),
    left_speaker: str | None = Form(default=None),
    right_speaker: str | None = Form(default=None),
    timestamp_granularities: list[str] = Form(
        default=[], alias="timestamp_granularities[]"
    ),
) -> JSONResponse:
    has_upload = file is not None and (file.filename or "") != ""
    has_path = file_path is not None and file_path.strip() != ""
    if has_upload == has_path:
        raise HTTPException(
            status_code=400,
            detail="must specify exactly one of `file` (multipart upload) "
            "or `file_path` (path under /v1/files)",
        )

    if model not in BACKENDS:
        raise HTTPException(
            status_code=404,
            detail=f"unknown model {model!r}; configured: {list(BACKENDS.keys())}",
        )
    if not is_asr_backend(BACKENDS[model]):
        raise HTTPException(
            status_code=400,
            detail=f"model {model!r} is not an ASR model — try /v1/audio/speech",
        )

    do_diarize = _parse_diarization(diarization)

    if has_upload:
        assert file is not None
        raw = await file.read()
        if len(raw) > config.MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"upload too large ({len(raw)} bytes > {config.MAX_UPLOAD_BYTES})",
            )
        original_name = file.filename or "audio"
    else:
        assert file_path is not None
        try:
            raw, original_name = await load_audio_from_path(file_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (downloads_mod.DownloadError, files_mod.FilePathError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    suffix = Path(original_name).suffix or ".wav"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix, prefix="talkies_async_")
    with os.fdopen(fd, "wb") as f:
        f.write(raw)

    global _active_async_jobs
    if _shutting_down:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return JSONResponse(
            status_code=503,
            content={"detail": "server shutting down", "busy": True},
        )
    _max_concurrent = int(os.environ.get("TALKIES_MAX_CONCURRENT_ASYNC", "1"))
    if _active_async_jobs >= _max_concurrent:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return JSONResponse(
            status_code=503,
            content={"detail": "max concurrent async jobs reached", "busy": True},
        )

    _active_async_jobs += 1

    job_id = str(uuid.uuid4())
    _write_job(job_id, {
        "job_id": job_id,
        "status": "pending",
        "result": None,
        "error": None,
        "created_at": time.time(),
        "completed_at": None,
        "tmp_path": tmp_path,
    })

    fmt = (response_format or "json").lower()
    asyncio.create_task(
        _process_async_job(
            job_id, tmp_path, original_name, model, language, fmt, do_diarize,
            timestamp_granularities, left_speaker, right_speaker,
        ),
        name=f"talkies-async-{job_id[:8]}",
    )

    log.info("async transcription job %s submitted (model=%s, %d bytes)", job_id, model, len(raw))
    return JSONResponse(
        status_code=202,
        content={"job_id": job_id, "status": "pending"},
    )


async def _process_async_job(
    job_id: str,
    audio_path: str,
    original_name: str,
    model: str,
    language: str | None,
    fmt: str,
    do_diarize: bool,
    granularities: list[str],
    left_speaker: str | None = None,
    right_speaker: str | None = None,
) -> None:
    global _active_async_jobs
    job = _read_job(job_id)
    if job is None:
        _active_async_jobs -= 1
        return

    job["status"] = "processing"
    _write_job(job_id, job)
    log.info("async transcription job %s processing started", job_id)

    try:
        with open(audio_path, "rb") as f:
            raw = f.read()

        payload = await run_transcription_pipeline(
            raw=raw,
            original_name=original_name,
            model=model,
            language=language,
            response_format=fmt,
            do_diarize=do_diarize,
            granularities=granularities,
            left_speaker=left_speaker,
            right_speaker=right_speaker,
        )

        wrapped = _wrap_payload(payload, fmt=fmt)
        if isinstance(wrapped, Response):
            job["result"] = {"text": payload if isinstance(payload, str) else payload.get("text", "")}
        else:
            job["result"] = wrapped

        job["status"] = "completed"
        job["completed_at"] = time.time()
        _write_job(job_id, job)
        log.info("async transcription job %s completed", job_id)
    except KeyError:
        job["status"] = "failed"
        job["error"] = f"unknown model {model!r}"
        job["completed_at"] = time.time()
        _write_job(job_id, job)
    except NotStereoError as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        job["completed_at"] = time.time()
        _write_job(job_id, job)
    except AudioConversionError as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        job["completed_at"] = time.time()
        _write_job(job_id, job)
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        job["completed_at"] = time.time()
        _write_job(job_id, job)
        log.exception("async transcription job %s failed", job_id)
    finally:
        _active_async_jobs -= 1
        try:
            os.unlink(audio_path)
        except OSError:
            pass


@app.get("/v1/audio/transcriptions/jobs/{job_id}")
async def get_transcription_job(job_id: str) -> JSONResponse:
    job = _read_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"job {job_id!r} not found (may have expired or pod was restarted)",
        )

    response: dict[str, Any] = {"job_id": job["job_id"], "status": job["status"]}

    if job["status"] == "completed":
        response["result"] = job["result"]
    elif job["status"] == "failed":
        response["error"] = job["error"]

    return JSONResponse(content=response)


async def run_transcription_pipeline(
    *,
    raw: bytes,
    original_name: str,
    model: str,
    language: str | None,
    response_format: str,
    do_diarize: bool,
    granularities: list[str] | None = None,
    left_speaker: str | None = None,
    right_speaker: str | None = None,
) -> str | dict[str, Any]:
    """Run the post-audio-resolution transcribe flow; return the raw payload.

    Returns:
      str for fmt in {text/txt/srt/vtt}; dict for fmt in {json/verbose_json}.

    Raises:
      KeyError                — unknown model slug (caller maps to 404)
      NotStereoError          — diarization=true on a mono / >2ch input (400)
      AudioConversionError    — ffmpeg couldn't decode the bytes (400)

    Shared between the HTTP endpoint and the MCP ``transcribe`` tool so
    both stay in lock-step on eviction, language defaults, and the render.
    """
    if model not in BACKENDS:
        raise KeyError(model)
    backend = BACKENDS[model]
    entry = REGISTRY[model]
    source_lang = language or entry.get("default_source_lang")
    target_lang = entry.get("default_target_lang", source_lang)
    task = entry.get("default_task", "asr")
    fmt = (response_format or "json").lower()
    # Timestamps are needed for verbose_json (always) and srt/vtt (built from
    # segments). Cheaper formats (text/json) skip the timestamp pass — except
    # under diarization, where we use per-segment timestamps to interleave
    # L/R speakers chronologically. Without timestamps the text/json output
    # would degenerate to "L: <all L text>\nR: <all R text>" blocks.
    needs_timestamps = fmt in _VERBOSE_FORMATS or do_diarize
    grans = list(granularities or [])

    # Evict sibling backends — all talkies models compete for the same
    # GPU/RAM, so loading a new one while another is resident risks OOM.
    siblings = [(mid, b) for mid, b in BACKENDS.items() if mid != model and b.loaded()]
    if siblings:
        log.info(
            "evicting %d sibling backend(s) before loading %s: %s",
            len(siblings),
            model,
            [mid for mid, _ in siblings],
        )
        await asyncio.gather(*(b.unload() for _, b in siblings), return_exceptions=True)
        await _wait_for_gpu_drain()

    if do_diarize:
        l_path, r_path = await asyncio.to_thread(
            to_wav_16k_split_lr, raw, original_name
        )
        try:
            duration = await asyncio.to_thread(_wav_duration_seconds, l_path)
            # Transcribe channels sequentially through the same backend so the
            # model only sits resident once.
            l_res = await backend.transcribe(
                l_path,
                source_lang=source_lang,
                target_lang=target_lang,
                task=task,
                with_timestamps=needs_timestamps,
            )
            r_res = await backend.transcribe(
                r_path,
                source_lang=source_lang,
                target_lang=target_lang,
                task=task,
                with_timestamps=needs_timestamps,
            )
        finally:
            for p in (l_path, r_path):
                try:
                    os.unlink(p)
                except OSError:
                    pass

        result = _merge_lr_results(
            l_res, r_res,
            left_label=left_speaker or "L",
            right_label=right_speaker or "R",
        )
        if duration is not None and result.duration is None:
            result.duration = duration
        if result.language is None:
            result.language = source_lang
        return _render_payload(
            result, fmt=fmt, task=task, granularities=grans, diarized=True
        )

    wav_path = await asyncio.to_thread(to_wav_16k_mono, raw, original_name)
    try:
        duration = await asyncio.to_thread(_wav_duration_seconds, wav_path)
        result = await backend.transcribe(
            wav_path,
            source_lang=source_lang,
            target_lang=target_lang,
            task=task,
            with_timestamps=needs_timestamps,
        )
    finally:
        try:
            os.unlink(wav_path)
        except OSError:
            pass

    if duration is not None and result.duration is None:
        result.duration = duration
    if result.language is None:
        result.language = source_lang
    return _render_payload(
        result, fmt=fmt, task=task, granularities=grans, diarized=False
    )


def _wrap_payload(payload: str | dict[str, Any], *, fmt: str) -> Any:
    """Translate the pipeline payload into the FastAPI response object."""
    if fmt in ("text", "txt"):
        return PlainTextResponse(str(payload))
    if fmt == "srt":
        return PlainTextResponse(str(payload), media_type="application/x-subrip")
    if fmt == "vtt":
        return PlainTextResponse(str(payload), media_type="text/vtt")
    return payload


def _resolve_files_path(raw: str) -> Any:
    try:
        rel = files_mod.sanitize_path(raw)
        return files_mod.resolve_under(config.FILES_DIR, rel), str(rel)
    except files_mod.FilePathError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/v1/files")
def files_list() -> dict[str, Any]:
    return {"files": files_mod.list_files(config.FILES_DIR)}


@app.put("/v1/files/{path:path}")
async def files_put(path: str, request: Request) -> JSONResponse:
    dest, rel_str = _resolve_files_path(path)
    body = await request.body()
    if len(body) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"upload too large ({len(body)} bytes > {config.MAX_UPLOAD_BYTES})",
        )
    await asyncio.to_thread(files_mod.write_atomic, dest, body)
    return JSONResponse(
        {"path": rel_str, "size": len(body)},
        status_code=201,
    )


@app.get("/v1/files/{path:path}")
def files_get(path: str) -> FileResponse:
    src, rel_str = _resolve_files_path(path)
    if src.is_symlink() or not src.is_file():
        raise HTTPException(status_code=404, detail=f"file not found: {rel_str}")
    mime, _ = mimetypes.guess_type(src.name)
    return FileResponse(
        path=str(src),
        media_type=mime or "application/octet-stream",
        filename=src.name,
    )


@app.delete("/v1/files/{path:path}")
def files_delete(path: str) -> JSONResponse:
    target, rel_str = _resolve_files_path(path)
    if target.is_symlink() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"file not found: {rel_str}")
    try:
        target.unlink()
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"unlink failed: {exc}") from exc
    files_mod.prune_empty_parents(target, config.FILES_DIR)
    return JSONResponse({"deleted": rel_str}, status_code=200)


def _render_payload(
    result: TranscribeResult,
    *,
    fmt: str,
    task: str,
    granularities: list[str],
    diarized: bool,
) -> str | dict[str, Any]:
    """Convert a TranscribeResult into the raw payload for the response.

    Returns a string for plain-text formats (text/txt/srt/vtt) and a dict
    for JSON formats (json/verbose_json). The HTTP wrapper / MCP tool then
    decides how to serialise + transport it.
    """
    if fmt in ("text", "txt"):
        return _diarized_text(result) if diarized else result.text
    if fmt == "verbose_json":
        return _verbose_json_response(result, task=task, granularities=granularities)
    if fmt == "srt":
        return _segments_to_srt(_segments_for_subtitles(result), diarized=diarized)
    if fmt == "vtt":
        return _segments_to_vtt(_segments_for_subtitles(result), diarized=diarized)
    if diarized:
        return {"text": _diarized_text(result)}
    return {"text": result.text}


def _tag_channel(items: list[dict], channel: str) -> list[dict]:
    """Return a fresh list with `channel` annotated on each segment/word."""
    out: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        copy = dict(item)
        copy["channel"] = channel
        out.append(copy)
    return out


def _merge_lr_results(
    l_res: TranscribeResult, r_res: TranscribeResult,
    left_label: str = "L", right_label: str = "R",
) -> TranscribeResult:
    """Combine left+right per-channel results into one diarized TranscribeResult.

    Segments and words are tagged with channel ("L"/"R") and merged by start
    time so the timeline reads chronologically across speakers. Text is
    rebuilt by walking the merged segments and prefixing each with its
    channel (one transcript line per channel switch / segment), matching the
    text/srt/vtt output shape.
    """
    l_segs = _tag_channel(list(l_res.segments), left_label)
    r_segs = _tag_channel(list(r_res.segments), right_label)
    merged_segs = sorted(
        l_segs + r_segs, key=lambda s: (float(s.get("start") or 0), s["channel"])
    )
    # Re-id after merge so downstream consumers see contiguous ids.
    for idx, seg in enumerate(merged_segs):
        seg["id"] = idx

    l_words = _tag_channel(list(l_res.words), "L")
    r_words = _tag_channel(list(r_res.words), "R")
    merged_words = sorted(
        l_words + r_words, key=lambda w: (float(w.get("start") or 0), w["channel"])
    )

    if merged_segs:
        # Plain-text / json output collapses consecutive same-channel segments
        # into one turn line so the reader sees "L: <whole sentence>" instead
        # of one short line per breath. Verbose_json / srt / vtt keep the raw
        # granular segments — clients reading those need the per-segment
        # timestamps. See _merge_consecutive_same_channel for the rule.
        turn_text_lines: list[str] = []
        cur_channel: str | None = None
        cur_parts: list[str] = []
        for seg in merged_segs:
            chan = seg["channel"]
            piece = str(seg.get("text", "")).strip()
            if not piece:
                continue
            if chan != cur_channel:
                if cur_channel is not None and cur_parts:
                    turn_text_lines.append(
                        f"{cur_channel}: {' '.join(cur_parts).strip()}"
                    )
                cur_channel = chan
                cur_parts = [piece]
            else:
                cur_parts.append(piece)
        if cur_channel is not None and cur_parts:
            turn_text_lines.append(f"{cur_channel}: {' '.join(cur_parts).strip()}")
        text = "\n".join(turn_text_lines)
    else:
        # Backends that don't emit segments (SALM): fall back to whole-channel
        # text blocks, one per channel that produced output.
        parts: list[str] = []
        if l_res.text.strip():
            parts.append(f"{left_label}: {l_res.text.strip()}")
        if r_res.text.strip():
            parts.append(f"{right_label}: {r_res.text.strip()}")
        text = "\n".join(parts)

    duration = max(
        (d for d in (l_res.duration, r_res.duration) if d is not None), default=None
    )
    language = l_res.language or r_res.language

    return TranscribeResult(
        text=text,
        segments=merged_segs,
        words=merged_words,
        language=language,
        duration=duration,
        supports_timestamps=(l_res.supports_timestamps or r_res.supports_timestamps),
    )


def _diarized_text(result: TranscribeResult) -> str:
    """Render the channel-prefixed text body. `_merge_lr_results` already
    formats text this way; this is a thin alias for clarity at call sites.
    """
    return result.text


def _wav_duration_seconds(wav_path: str) -> float | None:
    """Return duration of a 16-bit mono PCM WAV in seconds."""
    import wave

    try:
        with wave.open(wav_path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if not rate:
                return None
            return frames / float(rate)
    except (OSError, wave.Error):
        return None


def _verbose_json_response(
    result: TranscribeResult,
    *,
    task: str,
    granularities: list[str],
) -> dict[str, Any]:
    """Build OpenAI-shaped verbose_json. Whisper-only fields (avg_logprob,
    compression_ratio, no_speech_prob, temperature, tokens) are passed through
    from the backend when available, falling back to None/empty for backends
    that don't produce them.

    Note on granularities: OpenAI defaults to `segment` only, with `word`
    opt-in via `timestamp_granularities[]=word`. The LiteLLM proxy collapses
    repeated form fields to a single value (last wins), so a client asking
    for both via LiteLLM arrives here as `['word']`. To avoid that footgun
    we always emit both — it's free for us since the backend computes both
    in the same pass, and clients that only read one are unaffected.
    """
    del granularities  # always emit both; see docstring

    segments_out: list[dict] = []
    for seg in result.segments:
        item: dict[str, Any] = {
            "id": seg.get("id", 0),
            "seek": 0,
            "start": seg["start"],
            "end": seg["end"],
            "text": seg.get("text", ""),
            "tokens": seg.get("tokens", []),
            "temperature": seg.get("temperature", 0.0),
            "avg_logprob": seg.get("avg_logprob"),
            "compression_ratio": seg.get("compression_ratio"),
            "no_speech_prob": seg.get("no_speech_prob"),
        }
        if "channel" in seg:
            item["channel"] = seg["channel"]
        segments_out.append(item)

    return {
        "task": "translate" if task == "ast" else "transcribe",
        "language": result.language or "en",
        "duration": result.duration if result.duration is not None else 0.0,
        "text": result.text,
        "segments": segments_out,
        "words": list(result.words),
    }


def _segments_for_subtitles(result: TranscribeResult) -> list[dict]:
    if result.segments:
        return result.segments
    # Fallback: one segment spanning the full audio duration.
    end = result.duration if result.duration is not None else 0.0
    return [{"id": 0, "start": 0.0, "end": end, "text": result.text}]


def _format_srt_timestamp(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _format_vtt_timestamp(seconds: float) -> str:
    return _format_srt_timestamp(seconds).replace(",", ".")


def _seg_text(seg: dict, *, diarized: bool) -> str:
    text = str(seg.get("text", "")).strip()
    if diarized:
        channel = seg.get("channel")
        if channel:
            return f"{channel}: {text}"
    return text


def _segments_to_srt(segments: list[dict], *, diarized: bool = False) -> str:
    lines: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        lines.append(str(idx))
        lines.append(
            f"{_format_srt_timestamp(seg['start'])} --> "
            f"{_format_srt_timestamp(seg['end'])}"
        )
        lines.append(_seg_text(seg, diarized=diarized))
        lines.append("")
    return "\n".join(lines)


def _segments_to_vtt(segments: list[dict], *, diarized: bool = False) -> str:
    lines: list[str] = ["WEBVTT", ""]
    for seg in segments:
        lines.append(
            f"{_format_vtt_timestamp(seg['start'])} --> "
            f"{_format_vtt_timestamp(seg['end'])}"
        )
        lines.append(_seg_text(seg, diarized=diarized))
        lines.append("")
    return "\n".join(lines)


# MCP server wiring. Built once at import time so the lifespan can drive
# its session manager and FastAPI routes know about the mount.
MCP_SERVER = build_mcp_server(
    backends=BACKENDS,
    registry=REGISTRY,
    transcribe_runner=run_transcription_pipeline,
    audio_loader=load_audio_from_path,
)
app.mount("/v1/mcp", MCP_SERVER.streamable_http_app())


def main() -> int:
    configure_logging()
    import uvicorn

    log.info("talkies: starting on 0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_config=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
