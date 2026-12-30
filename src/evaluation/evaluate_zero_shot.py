"""Evaluate zero-shot candidate distributions without exposing person-level data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUTSIDE = ["work_study", "maintenance", "dining", "leisure", "escort", "other"]
TIME = ["home", *OUTSIDE, "travel"]
BUDGET = 1440.0


def evaluate(targets_path: Path, candidates_path: Path, output_dir: Path, write_person_day: bool):
    targets = pd.read_csv(targets_path, encoding="utf-8-sig", dtype={"day_id": str})
    candidates = pd.read_csv(candidates_path, encoding="utf-8-sig", dtype={"person_day_id": str})
    if candidates.empty:
        raise ValueError("No candidate rows were found")
    if candidates.groupby("person_day_id").size().nunique() != 1:
        raise ValueError("Each person-day must have the same number of candidates")
    if int(candidates.groupby("person_day_id").size().iloc[0]) != 64:
        raise ValueError("This evaluator expects 64 candidates per person-day")

    observed_flags = targets.set_index("day_id")[[f"target_{a}_participation" for a in OUTSIDE]]
    observed_time = targets.set_index("day_id")[[f"target_{a}_minutes" for a in TIME]]
    rows = []
    for day_id, group in candidates.groupby("person_day_id", sort=False):
        if day_id not in observed_flags.index:
            raise ValueError(f"Candidate day_id not found in target table: {day_id}")
        group = group.sort_values("candidate_id")
        flags = np.asarray([json.loads(value) for value in group["participation"]], dtype=int)[:, 1:]
        minutes = np.asarray([json.loads(value) for value in group["minutes"]], dtype=float)
        observed_f = observed_flags.loc[day_id].to_numpy(int)
        observed_t = observed_time.loc[day_id].to_numpy(float)
        intersection = (flags[:, None, :] & flags[None, :, :]).sum(axis=2)
        union = (flags[:, None, :] | flags[None, :, :]).sum(axis=2)
        jaccard = np.divide(intersection, union, out=np.ones_like(intersection, dtype=float), where=union > 0)
        time_distance = np.abs(minutes[:, None, :] - minutes[None, :, :]).sum(axis=2) / (2 * BUDGET)
        selected = int(np.argmin((0.5 * ((1 - jaccard) + time_distance)).mean(axis=1)))
        point_flags, point_minutes = flags[selected], minutes[selected]
        probabilities, expected = flags.mean(axis=0), minutes.mean(axis=0)
        observed_union = int((point_flags | observed_f).sum())
        observed_intersection = int((point_flags & observed_f).sum())
        set_similarity = 1.0 if observed_union == 0 else observed_intersection / observed_union
        rows.append({
            "day_id": day_id,
            "jaccard_similarity": set_similarity,
            "exact_match_rate": float(np.array_equal(point_flags, observed_f)),
            "brier_score": float(np.mean((probabilities - observed_f) ** 2)),
            "duration_mae_minutes": float(np.abs(point_minutes - observed_t).mean()),
            "travel_mae_minutes": float(abs(point_minutes[-1] - observed_t[-1])),
            **{f"expected_{a}_minutes": expected[i] for i, a in enumerate(TIME)},
            **{f"observed_{a}_minutes": observed_t[i] for i, a in enumerate(TIME)},
            **{f"predicted_{a}_participation_rate": probabilities[i] for i, a in enumerate(OUTSIDE)},
            **{f"observed_{a}_participation_rate": observed_f[i] for i, a in enumerate(OUTSIDE)},
        })

    person_day = pd.DataFrame(rows)
    metrics = person_day[[
        "jaccard_similarity", "exact_match_rate", "brier_score",
        "duration_mae_minutes", "travel_mae_minutes",
    ]].mean().to_frame("value").reset_index(names="metric")
    aggregate = []
    for activity in TIME:
        predicted = person_day[f"expected_{activity}_minutes"].mean()
        observed = person_day[f"observed_{activity}_minutes"].mean()
        row = {
            "activity": activity,
            "predicted_mean_daily_minutes": predicted,
            "observed_mean_daily_minutes": observed,
            "duration_bias_minutes": predicted - observed,
        }
        if activity in OUTSIDE:
            predicted_rate = person_day[f"predicted_{activity}_participation_rate"].mean()
            observed_rate = person_day[f"observed_{activity}_participation_rate"].mean()
            row.update({
                "predicted_participation_rate": predicted_rate,
                "observed_participation_rate": observed_rate,
                "participation_bias_percentage_points": 100 * (predicted_rate - observed_rate),
            })
        aggregate.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "individual_metrics.csv", index=False, float_format="%.10g")
    pd.DataFrame(aggregate).to_csv(output_dir / "aggregate_metrics.csv", index=False, float_format="%.10g")
    if write_person_day:
        person_day.to_csv(output_dir / "person_day_metrics.csv", index=False, float_format="%.10g")
    summary = {
        "person_days": int(len(person_day)),
        "candidates_per_person_day": 64,
        "individual_metrics": {row.metric: float(row.value) for row in metrics.itertuples()},
        "person_level_output_written": bool(write_person_day),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--write-person-day", action="store_true")
    args = parser.parse_args()
    evaluate(args.targets, args.candidates, args.output_dir, args.write_person_day)


if __name__ == "__main__":
    main()
