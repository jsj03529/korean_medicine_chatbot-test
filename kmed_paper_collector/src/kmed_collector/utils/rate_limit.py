from __future__ import annotations

import time


class RequestPacer:
    def __init__(self, sleep_seconds: float) -> None:
        self.sleep_seconds = max(0.0, sleep_seconds)

    def wait(self) -> None:
        if self.sleep_seconds:
            time.sleep(self.sleep_seconds)
