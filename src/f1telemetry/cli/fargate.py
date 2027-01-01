"""Training runs on ECS Fargate: the training image on CPU, run like a SageMaker job.

SageMaker's CPU training quota on this account is zero, while Fargate allows 30 vCPU
(deploy/aws/terraform/fargate.tf). A run reads its table from s3://<ml bucket>/features/... and
leaves model.tar.gz and output.tar.gz under s3://<ml bucket>/jobs/<name>/output/, the
same layout a SageMaker job leaves, so the laptop collects both the same way.

In the task (the image's command):

    python -m f1telemetry.cli.fargate task      TABLE_S3, OUTPUT_S3, HYPERPARAMETERS

From the laptop, `run_job` registers the image's task definition, starts a task, waits
for it and returns once its output is in S3 (scripts/decision_ladder.py uses it).
"""

import json
import os
import sys
import tarfile
import threading
import time
from pathlib import Path

CLUSTER = "f1-telemetry-train"
FAMILY = "f1-telemetry-train"
LOG_GROUP = "/ecs/f1-telemetry-train"
SECURITY_GROUP = "f1-telemetry-train"
EXECUTION_ROLE = "f1-telemetry-fargate-execution"
TASK_ROLE = "f1-telemetry-fargate-task"
# 4 vCPU and 16 GB a task: 7 tasks fit in the account's 30 vCPU. The walk-forward fits
# one model per race on all earlier laps, so more cores mostly shorten each fit.
CPU, MEMORY = "4096", "16384"
OPT_ML = Path("/opt/ml")


def _s3_parts(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"not an s3:// address: {uri}")
    bucket, _, key = uri[5:].partition("/")
    return bucket, key


def task() -> None:
    """Inside the container: fetch the table, train, and upload the two archives."""
    import boto3

    from f1telemetry.cli import pace

    s3 = boto3.client("s3")
    data = OPT_ML / "input/data/train"
    config = OPT_ML / "input/config"
    data.mkdir(parents=True, exist_ok=True)
    config.mkdir(parents=True, exist_ok=True)
    bucket, key = _s3_parts(os.environ["TABLE_S3"])
    settings = json.loads(os.environ["HYPERPARAMETERS"])
    if settings.get("job") == "trackgeo":
        _trackgeo(s3, bucket, key, settings["layouts"])
    elif settings.get("job") == "synth":
        _synth(s3, bucket, key, int(settings.get("minutes", 30)))
    else:
        s3.download_file(bucket, key, str(data / pace.TABLE))
        (config / "hyperparameters.json").write_text(os.environ["HYPERPARAMETERS"])
        pace.main(["train"])  # its defaults are the folders above

    out_bucket, prefix = _s3_parts(os.environ["OUTPUT_S3"].rstrip("/") + "/")
    for archive, folder in (("model.tar.gz", "model"), ("output.tar.gz", "output/data")):
        path = OPT_ML / archive
        with tarfile.open(path, "w:gz") as tar:
            for item in sorted((OPT_ML / folder).iterdir()):
                tar.add(item, arcname=item.name)
        s3.upload_file(str(path), out_bucket, prefix + archive)
    print("uploaded", f"s3://{out_bucket}/{prefix}", flush=True)


def _trackgeo(s3, bucket: str, key: str, layouts: list[str]) -> None:
    """Fit these layouts onto the map (f1telemetry.processing.trackgeo), from the prepared jobs
    in TABLE_S3, leaving track_geo and layout_fits where the archives are made from."""
    import pickle

    from f1telemetry.processing.trackgeo import fit_layouts

    local = OPT_ML / "input/data/train/trackgeo.pkl"
    s3.download_file(bucket, key, str(local))
    jobs = [j for j in pickle.loads(local.read_bytes()) if j["layout_id"] in layouts]
    points, fits = fit_layouts(jobs)
    for folder in (OPT_ML / "model", OPT_ML / "output/data"):
        folder.mkdir(parents=True, exist_ok=True)
    points.to_parquet(OPT_ML / "output/data/track_geo.parquet", index=False)
    fits.to_parquet(OPT_ML / "model/layout_fits.parquet", index=False)


def _synth(s3, bucket: str, key: str, minutes: int) -> None:
    """Train a MOSTLY AI generator (local mode, in this task) on the real runs and laps
    next to TABLE_S3 (runs.parquet, laps.parquet) and write the planned runs
    (plan.parquet): syn_runs.parquet, syn_laps.parquet and the accuracy figures."""
    import pandas as pd

    from f1telemetry.models import synthetic

    folder = OPT_ML / "input/data/train"
    folder.mkdir(parents=True, exist_ok=True)
    prefix = key.rsplit("/", 1)[0]
    tables = {}
    for name in ("runs", "laps", "plan"):
        s3.download_file(bucket, f"{prefix}/{name}.parquet", str(folder / f"{name}.parquet"))
        tables[name] = pd.read_parquet(folder / f"{name}.parquet")
    runs, laps, accuracy = synthetic.train_generate(
        tables["runs"], tables["laps"], tables["plan"], minutes
    )
    for out in (OPT_ML / "model", OPT_ML / "output/data"):
        out.mkdir(parents=True, exist_ok=True)
    runs.to_parquet(OPT_ML / "output/data/syn_runs.parquet", index=False)
    laps.to_parquet(OPT_ML / "output/data/syn_laps.parquet", index=False)
    (OPT_ML / "model/accuracy.json").write_text(json.dumps(accuracy, default=str))


class Fargate:
    """This account's cluster, network and task definitions, found once and shared."""

    def __init__(self, aws):
        self.aws = aws
        self.ecs = aws.client("ecs")
        ec2 = aws.client("ec2")
        vpc = ec2.describe_vpcs(Filters=[{"Name": "is-default", "Values": ["true"]}])["Vpcs"][0]
        vpc_filter = [{"Name": "vpc-id", "Values": [vpc["VpcId"]]}]
        self.subnets = [
            s["SubnetId"]
            for s in ec2.describe_subnets(Filters=vpc_filter)["Subnets"]
            if s.get("MapPublicIpOnLaunch") or s.get("DefaultForAz")
        ]
        groups = ec2.describe_security_groups(
            Filters=[*vpc_filter, {"Name": "group-name", "Values": [SECURITY_GROUP]}]
        )["SecurityGroups"]
        if not groups:
            raise RuntimeError(
                f"no security group {SECURITY_GROUP}: apply deploy/aws/terraform/fargate.tf"
            )
        self.security_group = groups[0]["GroupId"]
        self._definitions: dict[str, str] = {}
        self._lock = threading.Lock()

    def definition(self, image_tag: str) -> str:
        """The task definition for this image tag, registered once per process."""
        with self._lock:
            if image_tag not in self._definitions:
                role = f"arn:aws:iam::{self.aws.account}:role/"
                response = self.ecs.register_task_definition(
                    family=FAMILY,
                    networkMode="awsvpc",
                    requiresCompatibilities=["FARGATE"],
                    runtimePlatform={"cpuArchitecture": "X86_64", "operatingSystemFamily": "LINUX"},
                    cpu=CPU,
                    memory=MEMORY,
                    executionRoleArn=role + EXECUTION_ROLE,
                    taskRoleArn=role + TASK_ROLE,
                    containerDefinitions=[
                        {
                            "name": "train",
                            "image": f"{self.aws.repository}:{image_tag}",
                            "command": ["python", "-m", "f1telemetry.cli.fargate", "task"],
                            "essential": True,
                            "logConfiguration": {
                                "logDriver": "awslogs",
                                "options": {
                                    "awslogs-group": LOG_GROUP,
                                    "awslogs-region": self.aws.region,
                                    "awslogs-stream-prefix": "train",
                                },
                            },
                        }
                    ],
                    tags=[{"key": "project", "value": "f1-telemetry"}],
                )
                self._definitions[image_tag] = response["taskDefinition"]["taskDefinitionArn"]
            return self._definitions[image_tag]

    def start(self, name, image_tag, table_s3, settings, spot=True) -> str:
        """Start one task; returns its ARN. Retries while Fargate has no capacity."""
        for attempt in range(30):
            response = self.ecs.run_task(
                cluster=CLUSTER,
                taskDefinition=self.definition(image_tag),
                capacityProviderStrategy=[
                    {"capacityProvider": "FARGATE_SPOT" if spot else "FARGATE", "weight": 1}
                ],
                networkConfiguration={
                    "awsvpcConfiguration": {
                        "subnets": self.subnets,
                        "securityGroups": [self.security_group],
                        "assignPublicIp": "ENABLED",  # to reach ECR and S3 without a NAT
                    }
                },
                overrides={
                    "containerOverrides": [
                        {
                            "name": "train",
                            "environment": [
                                {"name": "TABLE_S3", "value": table_s3},
                                {
                                    "name": "OUTPUT_S3",
                                    "value": f"s3://{self.aws.bucket}/jobs/{name}/output/",
                                },
                                {"name": "HYPERPARAMETERS", "value": json.dumps(settings)},
                            ],
                        }
                    ]
                },
                startedBy=name[:36],
                tags=[{"key": "run", "value": name}],
                propagateTags="TASK_DEFINITION",
            )
            if response["tasks"]:
                return response["tasks"][0]["taskArn"]
            reasons = [f.get("reason", "") for f in response.get("failures", [])]
            if attempt == 29 or not any("capacity" in r.lower() for r in reasons):
                raise RuntimeError(f"{name}: could not start: {reasons}")
            time.sleep(30)
        raise AssertionError("unreachable")

    def wait(self, task_arn: str, poll_s: int = 20) -> dict:
        """Wait until the task stops; return it. Its container's exit code says how it went."""
        while True:
            found = self.ecs.describe_tasks(cluster=CLUSTER, tasks=[task_arn])["tasks"]
            if found and found[0]["lastStatus"] == "STOPPED":
                return found[0]
            time.sleep(poll_s)


def outcome(stopped: dict) -> tuple[bool, bool, str]:
    """(succeeded, worth retrying, why) for a stopped task."""
    container = stopped["containers"][0]
    why = stopped.get("stoppedReason") or container.get("reason") or ""
    if container.get("exitCode") == 0:
        return True, False, why
    # Spot tasks can be taken back; the run is then simply started again.
    interrupted = stopped.get("stopCode") == "SpotInterruption" or "capacity" in why.lower()
    return False, interrupted, why or f"exit code {container.get('exitCode')}"


def seconds(stopped: dict) -> int:
    start = stopped.get("startedAt") or stopped.get("createdAt")
    end = stopped.get("stoppedAt")
    return int((end - start).total_seconds()) if start and end else 0


if __name__ == "__main__":
    if sys.argv[1:] != ["task"]:
        raise SystemExit("usage: python -m f1telemetry.cli.fargate task")
    task()
