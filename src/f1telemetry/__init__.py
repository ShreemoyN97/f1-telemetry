"""f1telemetry: replay historical F1 telemetry as a stream.

The core modules (models, replay, aggregate) have no third-party dependencies,
so the library can be published on its own later. FastF1, Kafka and
PostgreSQL support live behind optional extras.
"""

from f1telemetry.schema import CarSample, DriverInfo, SessionRef
from f1telemetry.streaming.aggregate import WindowAggregator, WindowStats
from f1telemetry.streaming.replay import replay

__all__ = ["CarSample", "DriverInfo", "SessionRef", "WindowAggregator", "WindowStats", "replay"]
__version__ = "0.1.0"
