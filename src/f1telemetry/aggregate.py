"""Roll raw samples up into fixed time windows per driver."""

from __future__ import annotations

from dataclasses import dataclass, field

from f1telemetry.models import CarSample


@dataclass(frozen=True, slots=True)
class WindowStats:
    session_key: str
    driver: str
    window_start_ms: int
    samples: int
    avg_speed_kph: float
    max_speed_kph: float
    avg_throttle_pct: float
    brake_pct: float


@dataclass
class _Acc:
    session_key: str
    count: int = 0
    speed_sum: float = 0.0
    speed_max: float = 0.0
    throttle_sum: float = 0.0
    brake_count: int = 0

    def add(self, s: CarSample) -> None:
        self.count += 1
        self.speed_sum += s.speed_kph
        self.speed_max = max(self.speed_max, s.speed_kph)
        self.throttle_sum += s.throttle_pct
        self.brake_count += int(s.brake)


@dataclass
class WindowAggregator:
    """Tumbling windows keyed by driver.

    add() returns the windows that a new sample closes, so a stream consumer can
    write each window exactly once. flush() returns whatever is still open.
    """

    window_ms: int = 10_000
    _open: dict[tuple[str, int], _Acc] = field(default_factory=dict)

    def _window(self, t_ms: int) -> int:
        return t_ms - t_ms % self.window_ms

    def add(self, sample: CarSample) -> list[WindowStats]:
        start = self._window(sample.session_time_ms)
        closed = [key for key in self._open if key[0] == sample.driver and key[1] < start]
        done = [self._finish(key) for key in sorted(closed, key=lambda k: k[1])]
        self._open.setdefault((sample.driver, start), _Acc(sample.session_key)).add(sample)
        return done

    def flush(self) -> list[WindowStats]:
        keys = sorted(self._open, key=lambda k: (k[1], k[0]))
        return [self._finish(key) for key in keys]

    def _finish(self, key: tuple[str, int]) -> WindowStats:
        acc = self._open.pop(key)
        return WindowStats(
            session_key=acc.session_key,
            driver=key[0],
            window_start_ms=key[1],
            samples=acc.count,
            avg_speed_kph=round(acc.speed_sum / acc.count, 2),
            max_speed_kph=acc.speed_max,
            avg_throttle_pct=round(acc.throttle_sum / acc.count, 2),
            brake_pct=round(100 * acc.brake_count / acc.count, 2),
        )
