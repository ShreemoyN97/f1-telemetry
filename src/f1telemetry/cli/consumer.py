"""Read car data from Kafka and write raw samples, 10-second windows and drivers to TimescaleDB.

KAFKA_BOOTSTRAP  e.g. telemetry-kafka-bootstrap:9092
DATABASE_URL     e.g. postgresql://telemetry:...@timescaledb:5432/telemetry
WINDOW_MS        window size in milliseconds (default 10000)
"""

from __future__ import annotations

import logging
import os

from f1telemetry.schema import DriverInfo
from f1telemetry.streaming.aggregate import WindowAggregator
from f1telemetry.streaming.kafka_io import consume
from f1telemetry.streaming.storage import TimescaleWriter

log = logging.getLogger("f1t.consumer")
BATCH = 500


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    writer = TimescaleWriter(os.environ["DATABASE_URL"])
    writer.init_schema()
    agg = WindowAggregator(window_ms=int(os.environ.get("WINDOW_MS", "10000")))
    batch = []
    try:
        for record in consume(os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092"), "f1t-consumer"):
            if isinstance(record, DriverInfo):
                writer.write_drivers([record])
                continue
            sample = record
            batch.append(sample)
            writer.write_windows(agg.add(sample))
            if len(batch) >= BATCH:
                writer.write_samples(batch)
                batch.clear()
    finally:
        writer.write_samples(batch)
        writer.write_windows(agg.flush())
        writer.close()


if __name__ == "__main__":
    main()
