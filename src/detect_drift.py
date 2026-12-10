import argparse
import math
import statistics
from pathlib import Path

from data_files import NUMERIC, REPORTS, ROOT, V1, read_table, write_json


def average(rows, key):
    values = []
    for row in rows:
        raw = row.get(key)
        if raw is None or not raw.strip():
            continue
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"Invalid value in {key}")
        values.append(value)
    return statistics.mean(values) if values else None


def detect(reference, current, threshold=.2):
    _, baseline = read_table(reference)
    _, sample = read_table(current)
    features = {}
    for key in NUMERIC:
        ref, new = average(baseline, key), average(sample, key)
        change = None
        if ref is not None and new is not None:
            if ref != 0:
                change = abs(new-ref) / abs(ref)
            elif new == 0:
                change = 0.
        features[key] = dict(reference=ref, sample=new, relative_change=change,
                             drift=None if change is None else change > threshold)
    flags = [value["drift"] for value in features.values()]
    status = "drift_detected" if True in flags else "insufficient_data" if None in flags else "no_drift"
    return dict(status=status, sample_size=len(sample), threshold=threshold, features=features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=V1)
    parser.add_argument("--current", type=Path, default=ROOT / "data/monitoring/production_sample.csv")
    parser.add_argument("--output", type=Path, default=REPORTS / "drift_report.json")
    args = parser.parse_args()
    result = detect(args.reference, args.current)
    write_json(args.output, result)
    print(result)
