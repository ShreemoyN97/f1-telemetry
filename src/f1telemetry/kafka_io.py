"""Thin Kafka helpers. Needs the "stream" extra."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from f1telemetry.models import CarSample

CAR_DATA_TOPIC = "f1.car-data"


def produce(samples: Iterable[CarSample], bootstrap: str, topic: str = CAR_DATA_TOPIC) -> int:
    from confluent_kafka import Producer

    producer = Producer({"bootstrap.servers": bootstrap, "linger.ms": 20})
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
    bootstrap: str, group: str, topic: str = CAR_DATA_TOPIC, idle_timeout_s: float | None = None
) -> Iterator[CarSample]:
    from confluent_kafka import Consumer

    consumer = Consumer(
        {"bootstrap.servers": bootstrap, "group.id": group, "auto.offset.reset": "earliest"}
    )
    consumer.subscribe([topic])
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
            yield CarSample.from_json(msg.value())
    finally:
        consumer.close()
