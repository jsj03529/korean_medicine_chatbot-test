from __future__ import annotations

from fastapi import Request

from app.config import Settings, get_settings
from app.errors import api_error


def get_repository(request: Request):
    repository = getattr(request.app.state, "repository", None)
    if repository is None:
        raise api_error(500, "DATABASE_CONFIG_ERROR", "DATABASE_URL is not configured")
    return repository


def get_app_settings() -> Settings:
    return get_settings()
