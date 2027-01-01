"""Live correction: each prediction moved by the model's own recent miss on that driver.

After each lap a driver finishes, the model's error on it is known. The next prediction
for that driver is moved by a share (SHRINK) of the mean miss over their last WINDOW
clean laps in this race (at least MIN_LAPS), so a car the model has wrong on the day is
put right within a few laps. Uses only finished laps; needs no retraining.
"""

import sys

import pandas as pd

WINDOW, MIN_LAPS, SHRINK = 5, 3, 0.5


def correct(p: pd.DataFrame, window=WINDOW, min_laps=MIN_LAPS, shrink=SHRINK) -> pd.Series:
    p = p.sort_values(["season", "round", "driver", "lap_number"])
    miss = (p["lap_time_ms"] - p["model_ms"]).where(p["clean"])
    by = miss.groupby([p["season"], p["round"], p["driver"]])
    recent = by.transform(lambda m: m.shift(1).rolling(window, min_periods=min_laps).mean())
    # carry the last known correction over laps that are not clean
    recent = recent.groupby([p["season"], p["round"], p["driver"]]).ffill()
    return (p["model_ms"] + shrink * recent.fillna(0)).reindex(p.index)


def mae(p, col):
    c = p[p["clean"]]
    return ((c[col] - c["lap_time_ms"]).abs() / 1000).mean()


if __name__ == "__main__":
    for path in sys.argv[1:]:
        p = pd.read_parquet(path)
        row = [path.split("/")[-3]]
        for shrink in (0.3, 0.5, 0.7):
            for window in (3, 5, 10):
                p["fix"] = correct(p, window=window, shrink=shrink)
                row.append(f"s{shrink}w{window}={mae(p, 'fix'):.4f}")
        print(f"{row[0]} model={mae(p, 'model_ms'):.4f}", " ".join(row[1:]))
