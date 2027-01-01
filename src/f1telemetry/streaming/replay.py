"""Replay recorded samples at race speed, or faster."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator

from f1telemetry.schema import CarSample


def replay(
    samples: Iterable[CarSample],
    speed: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[CarSample]:
    """Yield samples in session-time order, paced so they arrive as they did on track.

    speed=2.0 replays twice as fast; speed=0 yields everything at once.
    """
    if speed < 0:
        raise ValueError("speed must be 0 or more")
    ordered = sorted(samples, key=lambda s: s.session_time_ms)
    if not ordered:
        return
    start_wall = clock()
    start_session = ordered[0].session_time_ms
    for sample in ordered:
        if speed > 0:
            due = start_wall + (sample.session_time_ms - start_session) / 1000 / speed
            wait = due - clock()
            if wait > 0:
                sleep(wait)
        yield sample
