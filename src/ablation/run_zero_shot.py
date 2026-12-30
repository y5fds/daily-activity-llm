"""Run the zero-shot LLM ablation without distributing survey data.

The input CSV is supplied by an authorized user and is never bundled with this
repository. The script generates independent feasible candidates for each
target person-day, stores resumable API results in a local SQLite cache, and
writes candidate rows to a user-selected output directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from proposed.pilot_api import FORECAST, Job, OnlineClient, RunCache  # noqa: E402

MODEL = "glm-5.3-flash"
CANDIDATES_PER_PERSON_DAY = 64
MAX_TOKENS = 768
TARGET_FIELDS = [
    "age_years", "gender", "employment", "education",
    "household_income_category", "household_children",
    "household_vehicle_count", "household_size", "can_drive", "day_of_week",
]
REQUIRED_FIELDS = {"day_id", "person_id", "household_id", *TARGET_FIELDS}
ZERO_SHOT_SYSTEM = FORECAST.replace(
    " The supplied optional donor profile is soft evidence, the target attributes "
    "and weekday take precedence.", ""
)


def native(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def load_targets(path: Path, limit_days: int | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype={
        "day_id": str, "person_id": str, "household_id": str,
    })
    missing = sorted(REQUIRED_FIELDS - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    frame = frame.sort_values("day_id", kind="stable").reset_index(drop=True)
    if frame["day_id"].duplicated().any():
        raise ValueError("day_id must be unique")
    if limit_days is not None:
        frame = frame.iloc[:limit_days].copy()
    return frame


def make_jobs(targets: pd.DataFrame):
    jobs, manifest = [], []
    for _, row in targets.iterrows():
        payload = {field: native(row[field]) for field in TARGET_FIELDS}
        for candidate_id in range(1, CANDIDATES_PER_PERSON_DAY + 1):
            name = f"zero_shot:day:{row.day_id}:candidate:{candidate_id}"
            jobs.append(Job(name, ZERO_SHOT_SYSTEM, {"target": payload}, "forecast", MAX_TOKENS))
            manifest.append({
                "person_day_id": str(row.day_id),
                "person_id": str(row.person_id),
                "household_id": str(row.household_id),
                "candidate_id": candidate_id,
            })
    return jobs, pd.DataFrame(manifest)


def write_candidate_rows(jobs, outputs, manifest: pd.DataFrame, path: Path):
    rows = []
    for meta, job in zip(manifest.to_dict("records"), jobs):
        value = outputs.get(job.name)
        if value is None:
            continue
        row = dict(meta)
        row["participation"] = json.dumps(value["participation"], separators=(",", ":"))
        row["minutes"] = json.dumps(value["minutes"], separators=(",", ":"))
        rows.append(row)
    result = pd.DataFrame(rows).sort_values(["person_day_id", "candidate_id"], kind="stable")
    result.to_csv(path, index=False, encoding="utf-8-sig")
    return result


def run(input_csv: Path, output_dir: Path, workers: int, limit_days: int | None):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "cache").mkdir(exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)
    targets = load_targets(input_csv, limit_days)
    jobs, manifest = make_jobs(targets)
    manifest.to_csv(output_dir / "candidate_manifest.csv", index=False, encoding="utf-8-sig")
    config = {
        "model": MODEL,
        "candidate_count_per_person_day": CANDIDATES_PER_PERSON_DAY,
        "max_output_tokens": MAX_TOKENS,
        "workers": workers,
        "target_person_days": len(targets),
        "total_jobs": len(jobs),
        "input_sha256": hashlib.sha256(input_csv.read_bytes()).hexdigest(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    key_present = bool(__import__("os").environ.get("ZHIPUAI_API_KEY") or __import__("os").environ.get("ZAI_API_KEY"))
    if not key_present:
        raise RuntimeError("Set ZHIPUAI_API_KEY or ZAI_API_KEY in the local environment")
    progress = output_dir / "logs" / "progress.jsonl"

    def report(stage, done, expected, stats, **details):
        record = {
            "stage": stage,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "completed_jobs": done,
            "total_jobs": expected,
            **stats,
            **details,
        }
        with progress.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    cache = RunCache(output_dir / "cache" / "zero_shot.sqlite3", report, OnlineClient(
        __import__("os").environ.get("ZHIPUAI_API_KEY") or __import__("os").environ.get("ZAI_API_KEY")
    ), workers=workers)
    try:
        outputs = cache.run(jobs, "zero_shot")
        table = write_candidate_rows(jobs, outputs, manifest, output_dir / "zero_shot_candidates.csv")
        summary = {
            "status": "completed",
            "completed_jobs": len(outputs),
            "expected_jobs": len(jobs),
            "candidate_rows_written": len(table),
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        (output_dir / "run_status.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    finally:
        cache.conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Authorized target CSV")
    parser.add_argument("--output-dir", type=Path, required=True, help="Local output directory")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit-days", type=int, default=None)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    run(args.input, args.output_dir, args.workers, args.limit_days)


if __name__ == "__main__":
    main()
