"""FastAPI application factory for layout-md-ocr."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from layout_md_ocr import __version__
from layout_md_ocr.api.extract import router as extract_router
from layout_md_ocr.api.objects import router as objects_router
from layout_md_ocr.api.pdf import router as pdf_router
from layout_md_ocr.logging_utils import configure_logging, get_request_id, request_id_var
from layout_md_ocr.schemas.response import HealthResponse, ReadyResponse
from layout_md_ocr.services.pipeline import close_vlm_service
from layout_md_ocr.services.segmentator import (
    get_model_load_error,
    is_model_loaded,
    preload_segmentator_model,
)
from layout_md_ocr.settings import settings

configure_logging(level=settings.log_level, json_logs=settings.log_json)
logger = logging.getLogger("layout_md_ocr.main")

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Preload YOLOv8 segmentator on startup and release async VLM clients on shutdown."""
    if settings.segmentator_preload:
        logger.info("Preloading YOLOv8 segmentator model during startup")
        loaded = await asyncio.to_thread(preload_segmentator_model)
        if not loaded:
            logger.warning(
                "YOLOv8 segmentator preload failed; /ready will report not_ready until loaded",
                extra={"error": get_model_load_error()},
            )
    else:
        logger.info("Skipping segmentator preload (SEGMENTATOR_PRELOAD=false)")

    try:
        yield
    finally:
        await close_vlm_service()
        logger.info("Shutdown complete; closed async VLM resources")


def create_app() -> FastAPI:
    application = FastAPI(
        title="layout-md-ocr API",
        description=(
            "Production two-stage document layout detection (YOLOv8 DocLayNet) + "
            "stateless async VLM OCR, multi-page PDF conversion, and structured extraction API."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    cors_origins = settings.get_cors_origins()
    allow_credentials = settings.cors_allow_credentials and ("*" not in cors_origins)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        incoming_id = request.headers.get("x-request-id", "").strip()
        req_id = (
            incoming_id
            if incoming_id and _SAFE_REQUEST_ID_RE.match(incoming_id)
            else str(uuid.uuid4())
        )
        token = request_id_var.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.info(
                "HTTP request finished",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": elapsed_ms,
                },
            )
            return response
        finally:
            request_id_var.reset(token)

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        # Never expose raw Python tracebacks to clients
        logger.error(
            "Unhandled server exception",
            extra={"error_type": type(exc).__name__},
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "request_id": get_request_id(),
            },
        )

    @application.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @application.get("/health", response_model=HealthResponse, tags=["Health"])
    def health() -> HealthResponse:
        """Liveness probe — returns 200 whenever the API process is alive."""
        return HealthResponse(status="ok", version=__version__)

    @application.get("/ready", response_model=ReadyResponse, tags=["Health"])
    def ready() -> JSONResponse:
        """Readiness probe — returns 200 only when the layout model is loaded and ready."""
        seg_loaded = is_model_loaded()
        vlm_configured = bool(settings.openai_base_url and settings.openai_api_model)
        if seg_loaded:
            payload = ReadyResponse(
                status="ready",
                version=__version__,
                segmentator_loaded=True,
                vlm_configured=vlm_configured,
            )
            return JSONResponse(status_code=200, content=payload.model_dump())

        payload = ReadyResponse(
            status="not_ready",
            version=__version__,
            segmentator_loaded=False,
            vlm_configured=vlm_configured,
            detail=get_model_load_error() or "Segmentator model is not loaded yet.",
        )
        return JSONResponse(status_code=503, content=payload.model_dump())

    application.include_router(objects_router, tags=["OCR"])
    application.include_router(pdf_router, tags=["PDF"])
    application.include_router(extract_router, tags=["Extraction"])
    return application


app = create_app()
