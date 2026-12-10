import argparse
import math
from collections import Counter
from pathlib import Path

import yaml

from data_files import RAW, REPORTS, ROOT, read_table, write_json


def validate(path):
    schema = yaml.safe_load((ROOT / "configs/data_schema.yaml").read_text())
    errors, warnings = [], []
    fields, rows = read_table(path)
    missing = Counter()
    invalid = Counter()
    labels = Counter()
    seen = set()
    duplicates = 0
    if not rows:
        errors.append("Empty dataset")
    if len(fields) != len(set(fields)):
        errors.append("Duplicate column names")
    for key in schema["required_columns"]:
        if key not in fields:
            errors.append(f"Missing column: {key}")
    for row in rows:
        if None in row or None in row.values():
            errors.append("Unexpected column count")
            continue
        record = tuple(row[k] for k in fields)
        duplicates += record in seen
        seen.add(record)
        labels[row.get(schema["target_column"], "")] += 1
        for key, raw in row.items():
            if not raw.strip():
                missing[key] += 1
            elif key in schema["numeric_columns"]:
                try:
                    if not math.isfinite(float(raw)):
                        invalid[key] += 1
                except ValueError:
                    invalid[key] += 1
    for key, count in missing.items():
        critical = key in ("tenure", "MonthlyCharges") or count / len(rows) > schema["max_missing_share"]
        (errors if critical else warnings).append(f"{key}: {count} missing")
    for key, count in invalid.items():
        errors.append(f"{key}: {count} invalid numerical values")
    if set(labels) != set(schema["allowed_target_values"]):
        errors.append("Expected both Churn classes: Yes and No")
    if duplicates:
        warnings.append(f"{duplicates} duplicate rows")
    return dict(status="failed" if errors else "passed", rows=len(rows), columns=len(fields),
                labels=labels, duplicates=duplicates, missing=missing, errors=errors, warnings=warnings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--report", type=Path, default=REPORTS / "data_validation_report.json")
    args = parser.parse_args()
    result = validate(args.input)
    write_json(args.report, result)
    print(result)
    raise SystemExit(int(bool(result["errors"])))
