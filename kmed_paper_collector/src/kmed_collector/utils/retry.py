from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def retry_call(func: Callable[[], T], max_retries: int, base_sleep: float = 0.5) -> tuple[T, int]:
    attempts = 0
    while True:
        try:
            return func(), attempts
        except Exception:
            if attempts >= max_retries:
                raise
            attempts += 1
            time.sleep(base_sleep * (2 ** (attempts - 1)))
