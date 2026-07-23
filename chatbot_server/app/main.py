from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.kb import open_kb_connection
from app.repository import SupabaseRepository
from app.routes.admin import router as admin_router
from app.routes.chat import router as chat_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    repository = None
    if settings.database_url:
        repository = SupabaseRepository(settings.database_url)
        repository.open()
    app.state.repository = repository
    try:
        yield
    finally:
        if repository is not None:
            repository.close()


app = FastAPI(title="Kanpo Chatbot Server", version="0.1.0", lifespan=lifespan)
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(_, exc: HTTPException):
    if isinstance(exc.detail, dict) and "error" in exc.detail:
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": "HTTP_ERROR", "message": str(exc.detail)}},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_, exc: RequestValidationError):
    return JSONResponse(
        status_code=400,
        content={"error": {"code": "VALIDATION_ERROR", "message": str(exc.errors()[0]["msg"])}},
    )


@app.get("/health")
def health():
    db_ok = False
    db_error = None
    repository = getattr(app.state, "repository", None)
    if repository is not None:
        try:
            db_ok = bool(repository.healthcheck())
        except Exception as exc:
            db_error = str(exc)

    if settings.chat_pipeline_mode == "supabase_v2":
        kb_ok = True
        kb_error = None
    else:
        kb_ok = False
        kb_error = None
        try:
            with open_kb_connection(settings.kb_path) as conn:
                conn.execute("select 1").fetchone()
                kb_ok = True
        except Exception as exc:
            kb_error = str(exc)

    hybrid_enabled = (
        settings.chat_pipeline_mode == "supabase_v2"
        or settings.hybrid_retrieval_enabled
        or settings.hybrid_retrieval_shadow_enabled
    )
    hybrid_health = {"ok": True, "enabled": False}
    if hybrid_enabled:
        if settings.chat_pipeline_mode == "supabase_v2":
            build_key = settings.retrieval_build_key
            expected_status = settings.retrieval_build_status
        else:
            build_key = settings.hybrid_retrieval_build_key
            expected_status = "active" if settings.hybrid_retrieval_enabled else "shadow"
        if repository is None:
            hybrid_health = {
                "ok": False,
                "enabled": True,
                "buildKey": build_key,
                "expectedStatus": expected_status,
                "error": "DATABASE_URL is not configured",
            }
        else:
            hybrid_health = {
                "enabled": True,
                **repository.hybrid.build_health(
                    build_key,
                    expected_status=expected_status,
                ),
            }

    overlay_count = repository.hybrid.curated_overlay_count() if repository is not None else 0

    return {
        "ok": db_ok and kb_ok and bool(hybrid_health["ok"]),
        "pipelineVersion": settings.chat_pipeline_mode,
        "database": {"ok": db_ok, "error": db_error},
        "kb": {
            "ok": kb_ok,
            "runtimeEnabled": settings.chat_pipeline_mode != "supabase_v2",
            "path": str(settings.kb_path) if settings.chat_pipeline_mode != "supabase_v2" else None,
            "error": kb_error,
        },
        "retrieval": hybrid_health,
        "hybridRetrieval": hybrid_health,
        "curatedOverlayCount": overlay_count,
    }


app.include_router(chat_router)
app.include_router(admin_router)
