"""Gower-weighted whole-diary KNN on the frozen PSRC 2025 benchmark."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax


ROOT = Path(__file__).resolve().parent
GLM_SETTINGS = ROOT.parent / "GLM正式实验_Gower_4383" / "实验设置.json"
# Reuse the checked sample loader, output writers, and evaluation from the adjacent benchmark.
sys.path.append(str(ROOT.parent / "MDCEV正式实验_1147训练_4383测试"))

from evaluation import ACTIVITIES, DAYS, IDS, TIME, metrics_for_points, summary_tables, targets
from mdcev import BUDGET, round_minutes
from run_mdcev import REFERENCE_DIR, atomic_write, checked_csv, load_data, load_json


def match_references(test, donors, fields, bounds, k, temperature):
    numeric = [field for field in fields if field in bounds]
    lower, upper = np.array([bounds[field] for field in numeric]).T
    scale = upper - lower
    test_scaled = ((test[numeric].to_numpy(float) - lower) / scale).clip(0, 1)
    donor_scaled = ((donors[numeric].to_numpy(float) - lower) / scale).clip(0, 1)
    distance = np.abs(test_scaled[:, None] - donor_scaled[None, :]).sum(axis=2)
    for field in fields:
        if field not in bounds:
            distance += np.not_equal.outer(
                test[field].astype(str).to_numpy(), donors[field].astype(str).to_numpy()
            )
    distance /= len(fields)
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :k]
    nearest_distance = np.take_along_axis(distance, nearest, axis=1)
    return nearest, nearest_distance, softmax(-nearest_distance / temperature, axis=1)


def diary_choices(reference, donor_ids):
    """Index each donor's eligible diaries by weekday using the fixed fallback order."""
    reference_days = reference["day_of_week"].to_numpy()
    weekend = np.isin(reference_days, DAYS[-2:])
    by_donor = reference.groupby("person_id", sort=False).indices
    by_weekday = {}
    for day in DAYS:
        same_day_type = weekend == (day in DAYS[-2:])
        eligible = []
        for donor_id in donor_ids:
            rows = by_donor[donor_id]
            exact = rows[reference_days[rows] == day]
            same_type = rows[same_day_type[rows]]
            if exact.size:
                eligible.append(exact)
            elif same_type.size:
                eligible.append(same_type)
            else:
                eligible.append(rows)
        by_weekday[day] = eligible
    return by_weekday


def predict(test, reference, donors, indices, distances, weights):
    reference_flags, reference_minutes = targets(reference)
    reference_minutes = round_minutes(reference_minutes)
    if (
        not (reference_minutes.sum(axis=1) == BUDGET).all()
        or (reference_minutes[:, [0, -1]] <= 0).any()
        or ((reference_minutes[:, 1:-1] > 0) & ~reference_flags).any()
    ):
        raise ValueError("A reference diary violates the integer-minute candidate definition.")
    reference_loss = 0.5 * (
        cdist(reference_flags, reference_flags, metric="jaccard")
        + cdist(reference_minutes, reference_minutes, metric="cityblock") / (2 * BUDGET)
    )
    eligible = diary_choices(reference, donors["person_id"])
    n_rows = len(test)
    selected = np.empty(n_rows, dtype=int)
    selected_ranks = np.empty(n_rows, dtype=int)
    selected_distances = np.empty(n_rows)
    selected_weights = np.empty(n_rows)
    counts = np.empty(n_rows, dtype=int)
    probabilities = np.empty((n_rows, reference_flags.shape[1]))
    expectations = np.empty((n_rows, reference_minutes.shape[1]))
    for i, day in enumerate(test["day_of_week"]):
        donor_diaries = [eligible[day][j] for j in indices[i]]
        n_diaries = np.array([len(rows) for rows in donor_diaries])
        candidates = np.concatenate(donor_diaries)
        diary_weights = np.repeat(weights[i] / n_diaries, n_diaries)
        total_loss = np.einsum("ij,j->i", reference_loss[np.ix_(candidates, candidates)], diary_weights)
        ranking = int(np.argmin(total_loss))
        donor_rank = np.searchsorted(n_diaries.cumsum(), ranking, side="right")
        selected[i] = candidates[ranking]
        selected_ranks[i] = ranking + 1
        selected_distances[i] = distances[i, donor_rank]
        selected_weights[i] = diary_weights[ranking]
        counts[i] = candidates.size
        probabilities[i] = diary_weights @ reference_flags[candidates]
        expectations[i] = diary_weights @ reference_minutes[candidates]

    if not np.allclose(expectations.sum(axis=1), BUDGET, rtol=0, atol=1e-7):
        raise RuntimeError("Weighted predictions violate the daily time budget.")
    return selected, selected_ranks, selected_distances, selected_weights, counts, probabilities, expectations


def main():
    reference, test, fields, source = load_data()
    glm = load_json(GLM_SETTINGS)
    if fields != glm["target_inputs"] or source["test_sha256"] != glm["inputs_sha256"]["测试集_4383个人日.csv"]:
        raise ValueError("KNN and GLM must use the same test data and input fields.")
    manifest = load_json(REFERENCE_DIR / "处理清单.json")
    donors, donor_hash = checked_csv(REFERENCE_DIR / "recommended_donors.csv", manifest)
    donors = donors.sort_values("person_id").reset_index(drop=True)
    static_fields = fields[:-1]
    donor_lookup = donors.set_index("person_id")
    if (
        not donor_lookup.index.is_unique
        or len(donors) != glm["profile_donors"]
        or set(donor_lookup.index) != set(reference["person_id"])
    ):
        raise ValueError("The reference diary and donor pools differ.")
    pd.testing.assert_frame_equal(
        reference[static_fields].reset_index(drop=True),
        donor_lookup.loc[reference["person_id"], static_fields].reset_index(drop=True),
        check_dtype=False,
    )
    k = glm["candidates_per_day"]
    temperature = glm["gower_temperature"]
    bounds = glm["gower_training_numeric_ranges"]
    indices, distances, weights = match_references(test, donors, static_fields, bounds, k, temperature)
    print(f"Matching {len(test):,} test days to the same {k} Gower neighbors per day as GLM.", flush=True)
    selected, ranks, chosen_distances, chosen_weights, counts, probabilities, expectations = predict(
        test, reference, donors, indices, distances, weights
    )

    observed_flags, observed_minutes = targets(test)
    chosen = reference.iloc[selected].reset_index(drop=True)
    chosen_flags, chosen_minutes = targets(chosen)
    chosen_minutes = round_minutes(chosen_minutes)
    predictions = test[[*IDS, "day_of_week", "age_years", "gender"]].copy()
    predictions["selected_donor_id"] = chosen["person_id"]
    predictions["selected_reference_day_id"] = chosen["day_id"]
    predictions["selected_candidate_rank"] = ranks
    predictions["selected_gower_distance"] = chosen_distances
    predictions["selected_candidate_weight"] = chosen_weights
    predictions["reference_diary_candidates"] = counts
    for name, values in metrics_for_points(
        chosen_flags, chosen_minutes, observed_flags, observed_minutes
    ).items():
        predictions[name] = values
    predictions["participation_brier"] = ((probabilities - observed_flags) ** 2).mean(axis=1)
    for k_activity, activity in enumerate(ACTIVITIES[1:]):
        predictions[f"predicted_{activity}_participation"] = chosen_flags[:, k_activity].astype(int)
        predictions[f"predicted_{activity}_probability"] = probabilities[:, k_activity]
        predictions[f"observed_{activity}_participation"] = observed_flags[:, k_activity].astype(int)
    for k_time, activity in enumerate(TIME):
        predictions[f"predicted_{activity}_minutes"] = chosen_minutes[:, k_time]
        predictions[f"expected_{activity}_minutes"] = expectations[:, k_time]
        predictions[f"observed_{activity}_minutes"] = observed_minutes[:, k_time]
    predictions["original_split"] = test["original_split"]
    overall, activities = summary_tables(predictions)

    output = ROOT / "实验结果"
    output.mkdir(exist_ok=True)
    atomic_write(output / "个人日预测.csv", predictions)
    atomic_write(output / "总体与分组误差.csv", overall)
    atomic_write(output / "总体与分组活动统计.csv", activities)
    atomic_write(ROOT / "实验设置.json", {
        "method": "Gower-weighted whole-diary KNN",
        "data": source,
        "donor_sha256": donor_hash,
        "neighbors": k,
        "temperature": temperature,
        "numeric_bounds": bounds,
        "gower_features": static_fields,
        "diary_date_matching": ["same weekday", "same weekday/weekend type", "all days for donor"],
        "within_donor_diary_weights": "uniform within first nonempty tier",
        "candidate_rounding": "largest remainders; retain positive home and travel",
        "budget_minutes": BUDGET,
        "individual_selector": "weighted medoid; equal weights on Jaccard loss and normalized L1 time loss",
        "tie_order": "person_id for equal Gower distances, then diary day_id within donor",
        "mean_diary_candidates_per_target": float(counts.mean()),
        "min_diary_candidates_per_target": int(counts.min()),
        "max_diary_candidates_per_target": int(counts.max()),
    })
    print(overall.loc[overall["dimension"] == "all"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
