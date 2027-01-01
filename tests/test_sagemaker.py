from argparse import Namespace
from datetime import UTC, datetime

from f1telemetry.apps.sagemaker import job_name, training_job


class FakeAws:
    account = "123456789012"
    region = "us-east-1"
    bucket = "f1-telemetry-ml-123456789012"
    role_arn = "arn:aws:iam::123456789012:role/f1-telemetry-sagemaker"
    repository = "123456789012.dkr.ecr.us-east-1.amazonaws.com/f1-telemetry-train"


def args(**overrides):
    values = {
        "features": "pre_race_anchored",
        "test_seasons": "2022,2023",
        "image_tag": "abc1234",
        "instance_type": "ml.m5.xlarge",
        "on_demand": False,
        "max_minutes": 60,
        "max_iter": None,
        "learning_rate": 0.1,
        "max_leaf_nodes": None,
        "l2_regularization": None,
    }
    return Namespace(**{**values, **overrides})


def test_job_names_fit_sagemaker_and_the_iam_pattern():
    name = job_name("pre_race_anchored", datetime(2026, 12, 29, 17, 5, 9, tzinfo=UTC))
    assert name == "f1t-pace-pre-race-anchored-20261229-170509"
    assert len(name) <= 63 and "_" not in name


def test_training_job_request():
    request = training_job(args(), FakeAws(), "s3://bucket/features/pace/abc/")
    assert request["AlgorithmSpecification"]["TrainingImage"].endswith(":abc1234")
    # SageMaker passes hyperparameters as strings, and train reads them that way.
    assert request["HyperParameters"] == {
        "features": "pre_race_anchored",
        "test_seasons": "2022,2023",
        "learning_rate": "0.1",
    }
    channel = request["InputDataConfig"][0]
    assert channel["ChannelName"] == "train"
    assert channel["DataSource"]["S3DataSource"]["S3Uri"] == "s3://bucket/features/pace/abc/"
    assert request["OutputDataConfig"]["S3OutputPath"] == "s3://f1-telemetry-ml-123456789012/jobs/"
    assert request["EnableManagedSpotTraining"] is True
    assert request["StoppingCondition"] == {
        "MaxRuntimeInSeconds": 3600,
        "MaxWaitTimeInSeconds": 7200,
    }
    regexes = {
        m["Name"]: m["Regex"] for m in request["AlgorithmSpecification"]["MetricDefinitions"]
    }
    assert regexes["model_mae_s"] == "^model_mae_s=([0-9.]+)"


def test_on_demand_jobs_have_no_spot_wait():
    request = training_job(args(on_demand=True), FakeAws(), "s3://bucket/features/pace/abc/")
    assert request["EnableManagedSpotTraining"] is False
    assert "MaxWaitTimeInSeconds" not in request["StoppingCondition"]


def test_archive_entries_outside_the_folder_are_refused(tmp_path):
    import io
    import tarfile

    import pytest

    from f1telemetry.apps.sagemaker import safe_members

    good, bad = tmp_path / "good.tar", tmp_path / "bad.tar"
    with tarfile.open(good, "w") as tar:
        info = tarfile.TarInfo("model.json")
        info.size = 2
        tar.addfile(info, io.BytesIO(b"{}"))
    with tarfile.open(good) as tar:
        assert [m.name for m in safe_members(tar)] == ["model.json"]
    with tarfile.open(bad, "w") as tar:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    with tarfile.open(bad) as tar, pytest.raises(ValueError):
        safe_members(tar)


def test_several_instance_types_become_a_preference_list():
    from f1telemetry.apps.sagemaker import DEFAULT_INSTANCES

    two = "ml.g6.2xlarge, ml.g5.xlarge"
    request = training_job(args(instance_type=two, on_demand=True), FakeAws(), "s3://b/f/a/")
    resources = request["ResourceConfig"]
    assert "InstanceType" not in resources
    assert resources["InstancePreferences"] == [
        {"InstanceType": "ml.g6.2xlarge", "InstanceCount": 1},
        {"InstanceType": "ml.g5.xlarge", "InstanceCount": 1},
    ]
    assert len(DEFAULT_INSTANCES.split(",")) <= 5
    # Spot jobs cannot take a preference list: they use the first type.
    spot = training_job(args(instance_type=two), FakeAws(), "s3://b/f/a/")["ResourceConfig"]
    assert spot["InstanceType"] == "ml.g6.2xlarge"
