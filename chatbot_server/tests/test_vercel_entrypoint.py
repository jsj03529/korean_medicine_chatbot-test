from __future__ import annotations

import json
from pathlib import Path

from api.index import app as vercel_app
from app.main import app


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_vercel_entrypoint_exports_fastapi_app() -> None:
    assert vercel_app is app


def test_vercel_function_configuration_matches_entrypoint() -> None:
    config = json.loads((PROJECT_ROOT / "vercel.json").read_text(encoding="utf-8"))

    assert config["functions"] == {"api/index.py": {"maxDuration": 60}}
