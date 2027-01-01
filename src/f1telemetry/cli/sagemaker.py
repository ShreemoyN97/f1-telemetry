"""Run the pace model's training container on SageMaker.

    f1t-sagemaker train --image-tag <tag> --features pre_race_anchored --test-seasons 2022,2023
    f1t-sagemaker wait <job name>
    f1t-sagemaker fetch <job name>

Data prep stays on this laptop. train uploads only the training table, to
s3://f1-telemetry-ml-<account>/features/pace/<content hash>/ (skipped when that exact
table is already there), then starts a training job with the image pushed by
`make train-push`. SageMaker runs it as `docker run <image> train`, the same as
`make train-docker` does here. Jobs run on spot capacity unless --on-demand is given.

Uses the AWS profile in AWS_PROFILE, like the aws command. Needs the f1-telemetry-ml-operator
policy from deploy/aws/terraform/ml.tf, or broader rights.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

from f1telemetry.cli.pace import FEATURE_NAMES, MODEL_PARAMS  # standard library only

TABLE = "pace_laps.parquet"
REPO = "f1-telemetry-train"
ROLE = "f1-telemetry-sagemaker"
METRICS = ("model_mae_s", "median_mae_s", "last_lap_mae_s", "scored_laps")
DONE = {"Completed", "Failed", "Stopped"}
# The training types this account has quota for, best value first. The model trains on
# CPU, so more vCPUs per dollar wins: g6.2xlarge gives 8 for $1.22 an hour on demand in
# us-east-1, against 4 for $1.41 on g5.xlarge. The GPU sits idle for now.
# The account allows one spot instance of each type and four in all, so four jobs at
# once each take a different type from this list.
DEFAULT_INSTANCES = "ml.g6.2xlarge,ml.g5.2xlarge,ml.g5.4xlarge,ml.g5.xlarge"


class Aws:
    """This account's names for the project's bucket, role and image repository."""

    def __init__(self, region: str | None = None):
        import boto3

        self.session = boto3.Session(region_name=region)
        self.region = self.session.region_name or "us-east-1"
        self.account = self.session.client("sts").get_caller_identity()["Account"]
        self.bucket = f"f1-telemetry-ml-{self.account}"
        self.role_arn = f"arn:aws:iam::{self.account}:role/{ROLE}"
        self.repository = f"{self.account}.dkr.ecr.{self.region}.amazonaws.com/{REPO}"

    def client(self, name: str):
        return self.session.client(name)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def upload_table(aws: Aws, table: Path) -> str:
    """Upload the training table under its content hash and return the S3 prefix."""
    prefix = f"features/pace/{_sha256(table)[:16]}/"
    key = prefix + TABLE
    s3 = aws.client("s3")
    found = s3.list_objects_v2(Bucket=aws.bucket, Prefix=key).get("KeyCount", 0)
    if found:
        print(f"s3://{aws.bucket}/{key} is already there")
    else:
        s3.upload_file(str(table), aws.bucket, key)
        print(f"uploaded {table} to s3://{aws.bucket}/{key}")
    return f"s3://{aws.bucket}/{prefix}"


def job_name(features: str, now: datetime | None = None) -> str:
    """f1t-pace-<feature set>-<UTC time>: within SageMaker's 63 characters, f1t-* for IAM.
    A long feature set is cut, never the time, so two jobs never share a name."""
    now = now or datetime.now(UTC)
    stamp = f"{now:%Y%m%d-%H%M%S}"
    head = f"f1t-pace-{features.replace('_', '-')}"[: 63 - len(stamp) - 1].rstrip("-")
    return f"{head}-{stamp}"


def hyperparameters(args: argparse.Namespace) -> dict[str, str]:
    """The run's settings as strings, as SageMaker passes them (and Fargate tasks too)."""
    values = {"features": args.features, "test_seasons": args.test_seasons or ""}
    if getattr(args, "train_on", None):
        values["train_on"] = args.train_on
    if getattr(args, "target", None):
        values["target"] = args.target  # "sectors": predict each sector and add them up
    if getattr(args, "era_weight", None):
        values["era_weight"] = str(args.era_weight)
    if getattr(args, "anchor", None):
        values["anchor"] = args.anchor  # M4's estimate as the anchor
    if getattr(args, "model_kind", None):
        values["model_kind"] = args.model_kind  # an experiment: f1telemetry.models.foundation
    if getattr(args, "synthetic_share", None):
        values["synthetic_share"] = str(args.synthetic_share)  # synthetic laps' total weight
    if getattr(args, "test_rounds", None):
        values["test_rounds"] = str(args.test_rounds)  # only these rounds of the seasons
    for key in MODEL_PARAMS:
        value = getattr(args, key, None)
        if value is not None:
            values[key] = str(value)
    return values


def training_job(args: argparse.Namespace, aws: Aws, data_uri: str) -> dict:
    """The CreateTrainingJob request."""
    settings = hyperparameters(args)
    stopping = {"MaxRuntimeInSeconds": args.max_minutes * 60}
    if not args.on_demand:
        stopping["MaxWaitTimeInSeconds"] = args.max_minutes * 60 * 2
    return {
        "TrainingJobName": getattr(args, "job_name", None) or job_name(args.features),
        "AlgorithmSpecification": {
            "TrainingImage": f"{aws.repository}:{args.image_tag}",
            "TrainingInputMode": "File",
            # train prints one "name=value" line per metric.
            "MetricDefinitions": [{"Name": m, "Regex": f"^{m}=([0-9.]+)"} for m in METRICS],
        },
        "RoleArn": aws.role_arn,
        "HyperParameters": settings,
        "InputDataConfig": [
            {
                "ChannelName": "train",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": data_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            }
        ],
        "OutputDataConfig": {"S3OutputPath": f"s3://{aws.bucket}/jobs/"},
        "ResourceConfig": _resources(args.instance_type, spot=not args.on_demand),
        "StoppingCondition": stopping,
        "EnableManagedSpotTraining": not args.on_demand,
        "Tags": [{"Key": "project", "Value": "f1-telemetry"}],
    }


def _resources(instance_types: str, spot: bool = False) -> dict:
    """One instance of the first type in the comma-separated list that has capacity.

    With more than one type on demand, SageMaker tries them in order (an instance
    preference list), so a job doesn't sit waiting for one type while another is free.
    Spot jobs cannot take a preference list, so they use the first type.
    """
    types = [t.strip() for t in instance_types.split(",") if t.strip()]
    if not 1 <= len(types) <= 5:
        raise ValueError("give one to five instance types")
    if len(types) == 1 or spot:
        return {"InstanceType": types[0], "InstanceCount": 1, "VolumeSizeInGB": 10}
    return {
        "InstancePreferences": [{"InstanceType": t, "InstanceCount": 1} for t in types],
        "VolumeSizeInGB": 10,
    }


def train(args: argparse.Namespace) -> None:
    aws = Aws(args.region)
    table = Path(args.data)
    table = table / TABLE if table.is_dir() else table
    request = training_job(args, aws, upload_table(aws, table))
    aws.client("sagemaker").create_training_job(**request)
    name = request["TrainingJobName"]
    print(f"started {name} on {args.instance_type}{'' if args.on_demand else ' (spot)'}")
    if args.wait:
        wait(argparse.Namespace(job=name, region=args.region), aws)


def wait(args: argparse.Namespace, aws: Aws | None = None) -> None:
    """Follow a job until it ends, printing each status change, then its metrics."""
    aws = aws or Aws(args.region)
    sagemaker = aws.client("sagemaker")
    last = shown = None
    while True:
        job = sagemaker.describe_training_job(TrainingJobName=args.job)
        state = (job["TrainingJobStatus"], job.get("SecondaryStatus"))
        if state != last:
            message = job.get("SecondaryStatusTransitions", [{}])[-1].get("StatusMessage", "")
            print(f"{datetime.now():%H:%M:%S} {state[0]} / {state[1]} {message}".rstrip())
            last = state
        selected = job.get("ResourceConfig", {}).get("SelectedInstanceType")
        if selected and selected != shown:
            print(f"running on {selected}")
            shown = selected
        if state[0] in DONE:
            break
        time.sleep(30)
    for metric in job.get("FinalMetricDataList", []):
        print(f"{metric['MetricName']}={metric['Value']:g}")
    if "BillableTimeInSeconds" in job:
        print(f"billable time {job['BillableTimeInSeconds']} s")
    if job["TrainingJobStatus"] != "Completed":
        sys.exit(f"{args.job}: {job.get('FailureReason', job['TrainingJobStatus'])}")
    print(f"output in {job['ModelArtifacts']['S3ModelArtifacts'].rsplit('/', 1)[0]}/")


def safe_members(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    """The archive's plain files and folders, refusing any that would land outside it.

    Python before 3.11.4 has no extraction filter, so this does its job: no absolute
    paths, no "..", no links or devices.
    """
    members = []
    for member in tar.getmembers():
        path = Path(member.name)
        if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
            raise ValueError(f"refusing archive entry {member.name!r}")
        members.append(member)
    return members


def fetch(args: argparse.Namespace) -> None:
    """Download a job's model and scores into <out>/<job name>/."""
    aws = Aws(args.region)
    s3 = aws.client("s3")
    out = Path(args.out) / args.job
    out.mkdir(parents=True, exist_ok=True)
    for name, folder in (("model.tar.gz", "model"), ("output.tar.gz", "output")):
        archive = out / name
        try:
            s3.download_file(aws.bucket, f"jobs/{args.job}/output/{name}", str(archive))
        except Exception as exc:  # output.tar.gz is absent when a job wrote no scores
            print(f"no {name}: {exc}")
            continue
        with tarfile.open(archive) as tar:
            tar.extractall(out / folder, members=safe_members(tar))
        archive.unlink()
        print(f"{out / folder}: {', '.join(sorted(p.name for p in (out / folder).iterdir()))}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--region", help="default: the AWS profile's region")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="upload the training table and start a training job")
    t.add_argument("--image-tag", required=True, help="tag pushed by make train-push")
    t.add_argument("--data", default=f"data/features/{TABLE}")
    t.add_argument(
        "--features",
        default="in_race_context_shape_rel_street_upg_mate_field",
        choices=FEATURE_NAMES,
    )
    t.add_argument("--train-on", choices=["clean", "clean_racing"])
    t.add_argument("--job-name", help="default: f1t-pace-<feature set>-<UTC time>")
    t.add_argument("--test-seasons", help="seasons to score race by race, e.g. 2022,2023")
    t.add_argument(
        "--instance-type",
        default=DEFAULT_INSTANCES,
        help="one type, or up to five in order of preference, comma-separated",
    )
    t.add_argument("--on-demand", action="store_true", help="skip spot capacity")
    t.add_argument("--max-minutes", type=int, default=60, help="stop the job after this long")
    t.add_argument("--wait", action="store_true", help="follow the job until it ends")
    t.add_argument("--max-iter", type=int)
    t.add_argument("--learning-rate", type=float)
    t.add_argument("--max-leaf-nodes", type=int)
    t.add_argument("--l2-regularization", type=float)
    t.add_argument("--random-state", type=int)
    t.add_argument("--min-samples-leaf", type=int)
    t.add_argument("--max-features", type=float)

    w = sub.add_parser("wait", help="follow a job until it ends")
    w.add_argument("job")

    f = sub.add_parser("fetch", help="download a job's model and scores")
    f.add_argument("job")
    f.add_argument("--out", default="models/sagemaker")

    args = parser.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # status lines show up at once in a log
    {"train": train, "wait": wait, "fetch": fetch}[args.command](args)


if __name__ == "__main__":
    main(sys.argv[1:])
