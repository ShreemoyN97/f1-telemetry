"""Thin Kafka helpers. Needs the "stream" extra."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from f1telemetry.models import CarSample, DriverInfo

CAR_DATA_TOPIC = "f1.car-data"
DRIVERS_TOPIC = "f1.drivers"


def produce(
    samples: Iterable[CarSample],
    bootstrap: str,
    topic: str = CAR_DATA_TOPIC,
    drivers: Iterable[DriverInfo] = (),
) -> int:
    """Send the session's drivers, then its samples. Returns how many samples were sent."""
    from confluent_kafka import Producer

    producer = Producer({"bootstrap.servers": bootstrap, "linger.ms": 20})
    for driver in drivers:
        key = f"{driver.session_key}:{driver.driver}".encode()
        producer.produce(DRIVERS_TOPIC, key=key, value=driver.to_json())
    sent = 0
    for sample in samples:
        # Key by session and driver so one driver's samples stay in order.
        key = f"{sample.session_key}:{sample.driver}".encode()
        producer.produce(topic, key=key, value=sample.to_json())
        producer.poll(0)
        sent += 1
    producer.flush()
    return sent


def consume(
    bootstrap: str,
    group: str,
    topics: tuple[str, ...] = (CAR_DATA_TOPIC, DRIVERS_TOPIC),
    idle_timeout_s: float | None = None,
) -> Iterator[CarSample | DriverInfo]:
    """Yield car samples and driver records from the given topics."""
    from confluent_kafka import Consumer

    consumer = Consumer(
        {"bootstrap.servers": bootstrap, "group.id": group, "auto.offset.reset": "earliest"}
    )
    consumer.subscribe(list(topics))
    idle = 0.0
    try:
        while True:
            msg = consumer.poll(1.0)
            if msg is None:
                idle += 1.0
                if idle_timeout_s is not None and idle >= idle_timeout_s:
                    return
                continue
            idle = 0.0
            if msg.error():
                raise RuntimeError(msg.error())
            if msg.topic() == DRIVERS_TOPIC:
                yield DriverInfo.from_json(msg.value())
            else:
                yield CarSample.from_json(msg.value())
    finally:
        consumer.close()
