"""Plain data types shared by every part of the platform."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class SessionRef:
    """Identifies one session, for example the 2024 Italian GP race."""

    year: int
    event: str
    session: str  # FastF1 session code: FP1, FP2, FP3, Q, S, SQ or R

    @property
    def key(self) -> str:
        event = self.event.lower().replace(" ", "-")
        return f"{self.year}-{event}-{self.session.upper()}"

    @classmethod
    def parse(cls, text: str) -> SessionRef:
        """Parse "2024:Monza:R" into a SessionRef."""
        try:
            year, event, session = text.split(":")
            return cls(int(year), event, session)
        except ValueError as exc:
            raise ValueError(f"expected YEAR:EVENT:SESSION, got {text!r}") from exc


@dataclass(frozen=True, slots=True)
class CarSample:
    """One car-data sample for one driver."""

    session_key: str
    driver: str
    session_time_ms: int
    speed_kph: float
    rpm: int
    gear: int
    throttle_pct: float
    brake: bool
    drs: int

    def to_json(self) -> bytes:
        return json.dumps(asdict(self), separators=(",", ":")).encode()

    @classmethod
    def from_json(cls, raw: bytes | str) -> CarSample:
        return cls(**json.loads(raw))
