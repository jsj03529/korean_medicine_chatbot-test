from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for import_path in (PROJECT_ROOT, SRC_ROOT):
    path = str(import_path)
    if path not in sys.path:
        sys.path.insert(0, path)

from app.main import app  # noqa: E402,F401


__all__ = ["app"]
