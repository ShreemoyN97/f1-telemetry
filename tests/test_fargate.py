from datetime import UTC, datetime, timedelta

import pytest

from f1telemetry.apps import fargate


def stopped(exit_code=0, stop_code="EssentialContainerExited", reason=""):
    start = datetime(2026, 12, 30, tzinfo=UTC)
    return {
        "containers": [{"exitCode": exit_code}],
        "stopCode": stop_code,
        "stoppedReason": reason,
        "startedAt": start,
        "stoppedAt": start + timedelta(minutes=4),
    }


def test_outcomes():
    assert fargate.outcome(stopped())[:2] == (True, False)
    # Spot tasks taken back are worth starting again; a crash is not.
    assert fargate.outcome(stopped(None, "SpotInterruption"))[:2] == (False, True)
    ok, again, why = fargate.outcome(stopped(1))
    assert (ok, again) == (False, False) and "exit code 1" in why
    assert fargate.seconds(stopped()) == 240


def test_s3_parts():
    assert fargate._s3_parts("s3://b/jobs/x/output/") == ("b", "jobs/x/output/")
    with pytest.raises(ValueError):
        fargate._s3_parts("/local/path")
