import argparse
import csv
import fcntl
import io
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from data_files import RAW, V1, digest, read_table, write_json, write_text
from validate_data import validate


def version(path, tag, directory):
    if not re.fullmatch(r"v[1-9][0-9]*", tag):
        raise ValueError("Expected a version such as v1 or v2")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".versions.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source_hash = digest(path)
        report = validate(path)
        if report["errors"]:
            raise ValueError(report["errors"])
        fields, rows = read_table(path)
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        seen = set()
        for row in rows:
            row["TotalCharges"] = str(float(row["TotalCharges"].strip() or 0))
            key = tuple(row.values())
            if key not in seen:
                writer.writerow(row)
                seen.add(key)
        content = stream.getvalue()
        output_hash = hashlib.sha256(content.encode()).hexdigest()
        if source_hash != digest(path):
            raise ValueError("Input changed during versioning")
        out = directory / f"churn_{tag}.csv"
        meta = directory / f"churn_{tag}_metadata.json"
        if out.exists() and digest(out) != output_hash:
            raise ValueError(f"{out} already contains different data. Choose a new version.")
        if meta.exists():
            previous = json.loads(meta.read_text())
            if (previous["raw_sha256"], previous["processed_sha256"]) != (source_hash, output_hash):
                raise ValueError("Version already assigned to different data")
        if not out.exists():
            write_text(out, content)
        if not meta.exists():
            write_json(meta, dict(version=tag, rows=len(seen), columns=fields,
                       timestamp=datetime.now(timezone.utc).isoformat(), raw_sha256=source_hash,
                       processed_sha256=output_hash))
        print(tag, len(seen), output_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--output-dir", type=Path, default=V1.parent)
    args = parser.parse_args()
    version(args.input, args.version, args.output_dir)
