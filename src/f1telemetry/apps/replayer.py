"""Replay a cached session into Kafka.

Settings come from environment variables so the same image runs anywhere:
  SESSION_FILE     Parquet file written by f1t-fetch (required)
  KAFKA_BOOTSTRAP  e.g. telemetry-kafka-bootstrap:9092
  REPLAY_SPEED     1 = race speed (default), 10 = ten times faster, 0 = no pacing
"""

from __future__ import annotations

import logging
import os

from f1telemetry.kafka_io import produce
from f1telemetry.replay import replay
from f1telemetry.source import read_parquet

log = logging.getLogger("f1t.replayer")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    path = os.environ["SESSION_FILE"]
    bootstrap = os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")
    speed = float(os.environ.get("REPLAY_SPEED", "1"))
    log.info("replaying %s at %sx into %s", path, speed, bootstrap)
    sent = produce(replay(read_parquet(path), speed=speed), bootstrap)
    log.info("done: %d samples sent", sent)


if __name__ == "__main__":
    main()
