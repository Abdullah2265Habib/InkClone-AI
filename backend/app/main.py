"""InkClone FastAPI application."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import router
from app.context import get_context
from app.core.config import get_settings
from app.core.errors import AppError, error_envelope
from app.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    ctx = get_context()
    logger.info(
        "InkClone starting",
        extra={"stage": "startup"},
    )
    logger.info("Storage root: %s", ctx.storage.root)
    logger.info("Dataset folder: %s", ctx.storage.dataset_root)
    from app.services.training_service import migrate_all_profiles

    migrate_all_profiles(ctx)
    yield
    ctx.jobs.shutdown()
    logger.info("InkClone stopped", extra={"stage": "shutdown"})


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="InkClone API",
        version=settings.app_version,
        description=(
            "Local-first handwriting profile learning and vector handwriting generation. "
            "Upload scanned handwritten PDFs, build a profile, and export SVG/PDF documents."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        duration_ms = int((time.perf_counter() - started) * 1000)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        if request.url.path.startswith(settings.api_prefix):
            logger.info(
                "%s %s -> %s (%sms)",
                request.method,
                request.url.path,
                response.status_code,
                duration_ms,
            )
        return response

    app.include_router(router, prefix=settings.api_prefix)

    @app.exception_handler(AppError)
    async def app_error_handler(_request: Request, exc: AppError):
        return JSONResponse(
            status_code=exc.status_code,
            content=error_envelope(exc.code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_request: Request, exc: RequestValidationError):
        details = {
            "fields": [
                {
                    "loc": ".".join(str(part) for part in error.get("loc", [])),
                    "message": error.get("msg", "Invalid value"),
                }
                for error in exc.errors()
            ]
        }
        return JSONResponse(
            status_code=422,
            content=error_envelope(
                "validation_error",
                "Some fields are invalid. Check the highlighted values and try again.",
                details,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(_request: Request, exc: StarletteHTTPException):
        message = str(exc.detail) if exc.detail else "The request could not be completed."
        return JSONResponse(
            status_code=exc.status_code,
            content=error_envelope("http_error", message),
        )

    @app.exception_handler(Exception)
    async def unexpected_handler(_request: Request, exc: Exception):
        logger.exception("unhandled API exception")
        return JSONResponse(
            status_code=500,
            content=error_envelope(
                "internal_error",
                "Something went wrong on the local server. Check the server log and retry.",
            ),
        )

    dist = settings.frontend_dist
    if settings.serve_frontend and dist.exists() and (dist / "index.html").exists():
        assets = dist / "assets"
        if assets.exists():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa_fallback(full_path: str):
            if full_path.startswith(settings.api_prefix.strip("/")):
                return JSONResponse(
                    status_code=404,
                    content=error_envelope("not_found", "API route not found."),
                )
            candidate = (dist / full_path).resolve()
            if (
                full_path
                and dist in candidate.parents
                and candidate.is_file()
            ):
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")

    return app


app = create_app()
