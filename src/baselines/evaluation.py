"""Score daily predictions using the same point and aggregate definitions as the GLM run."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from mdcev import BUDGET


ACTIVITIES = ["home", "work_study", "maintenance", "dining", "leisure", "escort", "other"]
TIME = ACTIVITIES + ["travel"]
PART_COLS = [f"target_{name}_participation" for name in ACTIVITIES[1:]]
TIME_COLS = [f"target_{name}_minutes" for name in TIME]
IDS = ["day_id", "person_id", "household_id"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def targets(frame):
    return frame[PART_COLS].to_numpy(bool), frame[TIME_COLS].to_numpy(float)


def representative_indices(flags, minutes):
    selected = np.empty(len(flags), dtype=int)
    for i, (flags_i, minutes_i) in enumerate(zip(flags, minutes, strict=True)):
        activity = cdist(flags_i, flags_i, metric="jaccard")
        time = cdist(minutes_i, minutes_i, metric="cityblock") / (2 * BUDGET)
        selected[i] = np.argmin((activity + time).mean(axis=1))
    return selected


def jaccard(flags, observed):
    intersection = (flags & observed).sum(axis=-1)
    union = (flags | observed).sum(axis=-1)
    return np.divide(intersection, union, out=np.ones(len(union)), where=union > 0)


def metrics_for_points(predicted_flags, point, observed_flags, observed_time):
    return {
        "activity_set_jaccard": jaccard(predicted_flags, observed_flags),
        "activity_set_exact_match": (predicted_flags == observed_flags).all(axis=1),
        "time_mae_minutes": np.abs(point - observed_time).mean(axis=1),
        "travel_abs_error_minutes": np.abs(point[:, -1] - observed_time[:, -1]),
    }


def prediction_table(frame, flags, minutes, draws_used):
    observed_flags, observed_time = targets(frame)
    selected = representative_indices(flags, minutes)
    rows = np.arange(len(frame))
    point_flags = flags[rows, selected]
    point = minutes[rows, selected]
    probabilities = flags.mean(axis=1)
    expectation = minutes.mean(axis=1)

    result = frame[[*IDS, "day_of_week", "age_years", "gender"]].copy()
    result["selected_candidate_rank"] = selected + 1
    result["simulation_draws_used"] = draws_used
    for name, values in metrics_for_points(point_flags, point, observed_flags, observed_time).items():
        result[name] = values
    result["participation_brier"] = ((probabilities - observed_flags) ** 2).mean(axis=1)
    for k, activity in enumerate(ACTIVITIES[1:]):
        result[f"predicted_{activity}_participation"] = point_flags[:, k].astype(int)
        result[f"predicted_{activity}_probability"] = probabilities[:, k]
        result[f"observed_{activity}_participation"] = observed_flags[:, k].astype(int)
    for k, activity in enumerate(TIME):
        result[f"predicted_{activity}_minutes"] = point[:, k]
        result[f"expected_{activity}_minutes"] = expectation[:, k]
        result[f"observed_{activity}_minutes"] = observed_time[:, k]
    result["original_split"] = frame["original_split"]
    return result


def summary_tables(predictions):
    groups = {
        "all": pd.Series("all", index=predictions.index),
        "gender": predictions["gender"],
        "age_group": pd.cut(
            predictions["age_years"], [18, 35, 55, np.inf], labels=["18-34", "35-54", "55+"], right=False
        ),
        "day_type": pd.Series(
            np.where(predictions["day_of_week"].isin(DAYS[-2:]), "weekend", "weekday"),
            index=predictions.index,
        ),
    }
    metrics = [
        "activity_set_jaccard", "activity_set_exact_match", "time_mae_minutes",
        "travel_abs_error_minutes", "participation_brier",
    ]
    overall, components = [], []
    for dimension, values in groups.items():
        for group, rows in predictions.groupby(values, observed=True, sort=True):
            prefix = {
                "dimension": dimension,
                "group": str(group),
                "person_days": len(rows),
                "people": rows["person_id"].nunique(),
                "households": rows["household_id"].nunique(),
            }
            overall.append({**prefix, **rows[metrics].mean().to_dict()})
            for activity in TIME:
                expected = rows[f"expected_{activity}_minutes"]
                observed = rows[f"observed_{activity}_minutes"]
                point = rows[f"predicted_{activity}_minutes"]
                if activity in ACTIVITIES[1:]:
                    predicted_rate = rows[f"predicted_{activity}_probability"].mean()
                    observed_rate = rows[f"observed_{activity}_participation"].mean()
                else:
                    predicted_rate = observed_rate = np.nan
                components.append({
                    **prefix,
                    "activity": activity,
                    "predicted_participation_rate": predicted_rate,
                    "observed_participation_rate": observed_rate,
                    "participation_bias_pp": 100 * (predicted_rate - observed_rate),
                    "expected_mean_minutes": expected.mean(),
                    "observed_mean_minutes": observed.mean(),
                    "duration_bias_minutes": (expected - observed).mean(),
                    "individual_duration_mae_minutes": (point - observed).abs().mean(),
                })
    return pd.DataFrame(overall), pd.DataFrame(components)
