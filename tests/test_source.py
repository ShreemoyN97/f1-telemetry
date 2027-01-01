import pytest

from f1telemetry import CarSample, DriverInfo

pytest.importorskip("pyarrow")

from f1telemetry.ingestion.source import read_drivers, read_parquet, write_parquet  # noqa: E402

SAMPLES = [CarSample("2024-monza-R", "16", 0, 300.0, 11000, 7, 100.0, False, 0)]
DRIVERS = [DriverInfo("2024-monza-R", "16", "LEC", "Charles Leclerc", "Ferrari", "#E8002D")]


def test_parquet_keeps_samples_and_drivers(tmp_path):
    path = tmp_path / "s.parquet"
    assert write_parquet(SAMPLES, path, DRIVERS) == 1
    assert list(read_parquet(path)) == SAMPLES
    assert read_drivers(path) == DRIVERS


def test_parquet_without_drivers(tmp_path):
    path = tmp_path / "s.parquet"
    write_parquet(SAMPLES, path)
    assert read_drivers(path) == []
