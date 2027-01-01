"""Place every layout on the map, with the heavy fitting on Fargate.

    IMAGE_TAG=<tag> AWS_PROFILE=... .venv/bin/python scripts/trackgeo_cloud.py

On the laptop: read each layout's reference lap and fetch its mapped track (light),
pack them into one file and upload it under features/trackgeo/. On Fargate: TASKS tasks
fit a share of the layouts each (f1telemetry.processing.trackgeo.fit_layouts). Back on the laptop:
write curated/track_geo and curated/layout_fits.
"""

import hashlib
import logging
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import decision_ladder as ladder  # noqa: E402

from f1telemetry.cli import fargate as fg  # noqa: E402
from f1telemetry.cli import sagemaker as sm  # noqa: E402
from f1telemetry.processing import trackgeo  # noqa: E402

TASKS = 7
WORK = Path("output/trackgeo")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    jobs = trackgeo.prepare("data/raw", "data/curated")
    blob = pickle.dumps(jobs)
    digest = hashlib.sha256(blob).hexdigest()[:16]
    aws = sm.Aws()
    key = f"features/trackgeo/{digest}/trackgeo.pkl"
    aws.client("s3").put_object(Bucket=aws.bucket, Key=key, Body=blob)
    print(f"uploaded {len(jobs)} layouts, {len(blob) // 1024} KB", flush=True)

    # Spread the big mapped areas (slow fits) across the tasks.
    order = sorted(jobs, key=lambda j: -len(j["track"]))
    groups = [[j["layout_id"] for j in order[i::TASKS]] for i in range(TASKS)]
    cluster = fg.Fargate(aws)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")

    def run(i):
        name = f"f1t-trackgeo-{i}-{stamp}"
        settings = {"job": "trackgeo", "layouts": groups[i]}
        for attempt in range(4):
            task = ladder._retry(
                lambda: cluster.start(
                    name, ladder.os.environ["IMAGE_TAG"], f"s3://{aws.bucket}/{key}", settings
                )
            )
            stopped = ladder._retry(lambda t=task: cluster.wait(t))
            ok, again, why = fg.outcome(stopped)
            if ok:
                break
            if not again or attempt == 3:
                raise RuntimeError(f"{name}: {why} (logs: {fg.LOG_GROUP})")
        ladder._collect(aws, name, WORK / name)
        print("done", name, fg.seconds(stopped), "s", flush=True)
        return WORK / name

    with ThreadPoolExecutor(TASKS) as pool:
        folders = list(pool.map(run, range(TASKS)))
    points = pd.concat(pd.read_parquet(f / "output" / "track_geo.parquet") for f in folders)
    fits = pd.concat(pd.read_parquet(f / "model" / "layout_fits.parquet") for f in folders)
    for name, frame in (("track_geo", points), ("layout_fits", fits)):
        folder = Path("data/curated") / name
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(folder / "part-0.parquet", index=False)
    print(fits.sort_values("median_gap_m").round(1).to_string(index=False))
    print(
        f"{len(fits)} layouts placed, {int(fits['good_fit'].sum())} within {trackgeo.GOOD_FIT_M} m"
    )


if __name__ == "__main__":
    main()
