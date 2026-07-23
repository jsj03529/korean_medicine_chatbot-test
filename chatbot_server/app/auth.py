from __future__ import annotations

from typing import Any

import requests
from fastapi import Depends, Request

from app.config import Settings
from app.dependencies import get_app_settings, get_repository
from app.errors import api_error
from app.schemas import AdminUser


def bearer_token(request: Request) -> str:
    header = request.headers.get("authorization") or ""
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise api_error(401, "UNAUTHORIZED", "Authorization bearer token is required")
    return token.strip()


def fetch_supabase_user(token: str, settings: Settings) -> dict[str, Any]:
    if not settings.supabase_url or not settings.supabase_anon_key:
        raise api_error(500, "AUTH_CONFIG_ERROR", "Supabase auth environment variables are not configured")
    response = requests.get(
        f"{settings.supabase_url.rstrip('/')}/auth/v1/user",
        headers={
            "apikey": settings.supabase_anon_key,
            "Authorization": f"Bearer {token}",
        },
        timeout=10,
    )
    if response.status_code != 200:
        raise api_error(401, "UNAUTHORIZED", "Invalid Supabase access token")
    payload = response.json()
    if not payload.get("id"):
        raise api_error(401, "UNAUTHORIZED", "Invalid Supabase access token")
    return payload


def require_admin(
    request: Request,
    settings: Settings = Depends(get_app_settings),
    repository=Depends(get_repository),
) -> AdminUser:
    token = bearer_token(request)
    user = fetch_supabase_user(token, settings)
    admin = repository.find_active_admin(str(user["id"]))
    if admin is None:
        raise api_error(403, "FORBIDDEN", "Admin permission is required")
    return AdminUser(user_id=admin["user_id"], email=admin.get("email") or user.get("email"))
