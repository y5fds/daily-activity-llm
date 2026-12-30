"""Run the frozen Gower-matched GLM experiment on the PSRC travel-day test set."""

import argparse
from datetime import datetime, timezone
import json
import msvcrt
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import softmax


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parent
SOURCE = EXPERIMENTS.parent / "处理后数据" / "正式实验数据_10项输入_仅有出行日"
PILOT = EXPERIMENTS / "GLM小样本实验"
PROFILE_FILE = PILOT / "03_画像" / "revised_profiles.json"
PROFILE_IDS = PILOT / "02_样本与抽取" / "pilot_ids.json"
EXPANDED_SOURCE = SOURCE.with_name("正式实验数据_4383测试个人日")
EXPANDED_ROOT = ROOT.with_name("GLM正式实验_Gower_4383")
sys.path[:0] = [str(PILOT / "01_代码与配置"), str(EXPERIMENTS / "02_代码与配置")]

from experiment_core import AttributeEncoder, BUDGET, IDS, NUMERIC, PART_COLS, TIME, TIME_COLS, day_index, read_csv, sha256
from pilot_api import FORECAST, MODEL, Job, OnlineClient, RequestFailure, RunCache
from pilot_data import get_key


CANDIDATES = 64
TEMPERATURE = 0.12
ORIGINAL_TEST_DAYS = 952
EXPANDED_TEST_DAYS = 4383
BATCH_DAYS = 8
PROMPT = FORECAST.replace(
    "time physically traveling.", "time traveling, including transfer waiting."
).replace(
    "Account for uncertain activity choices and permit a stay-at-home day.",
    "Assume the target day includes at least one trip. Predict the minutes spent traveling "
    "and waiting for transfers. Travel minutes must be a strictly positive integer."
)


class TravelJob(Job):
    def validate(self, value):
        result = super().validate(value)
        if result["minutes"][-1] <= 0:
            raise ValueError("Travel minutes must be strictly positive")
        return result


def atomic_json(path, value):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path, frame):
    temporary = path.with_suffix(".pending")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig", float_format="%.10g")
    temporary.replace(path)


def prepare(expanded=False):
    manifest = json.loads((SOURCE / "处理清单.json").read_text(encoding="utf-8"))
    schema = json.loads((SOURCE / "feature_sets.json").read_text(encoding="utf-8"))
    fields = schema["static_persona_inputs"]
    prompt_inputs = schema["prediction_inputs"]
    assert len(fields) == 9 and prompt_inputs == fields + ["day_of_week"]
    assert not schema["travel_cost_inputs"] and schema["time_budget_minutes"] == BUDGET
    assert "permit a stay-at-home day" not in PROMPT and "including transfer waiting" in PROMPT
    source_names = ("person_day_model.csv", "alignment_training_days.csv", "donor_days.csv", "recommended_donors.csv", "feature_sets.json")
    hashes = {name: sha256(SOURCE / name) for name in source_names}
    for name, digest in hashes.items():
        assert manifest["output_sha256"][name] == digest, name

    main, matching, donor_days, donors = (read_csv(SOURCE / name) for name in source_names[:4])
    partitions = {key: main.loc[main["split"] == key].copy() for key in ("train", "validation", "test")}
    test = partitions["test"].sort_values("day_id").reset_index(drop=True)
    fit = donor_days.loc[donor_days["persona_role"] == "persona_fit"]
    held_back = donor_days.loc[donor_days["persona_role"] == "persona_internal_check"]
    donors = donors.sort_values("person_id").reset_index(drop=True)
    donor_ids = donors["person_id"].tolist()
    profile_ids = json.loads(PROFILE_IDS.read_text(encoding="utf-8"))["donor_person_ids_in_index_order"]
    profiles = json.loads(PROFILE_FILE.read_text(encoding="utf-8"))
    assert len(profiles) == len(set(donor_ids)) == 200 and profile_ids == donor_ids
    assert all(set(profile) == {"regular_patterns", "variability", "limits"} for profile in profiles)
    assert (len(main), len(test), len(fit), len(held_back), len(matching)) == (5774, ORIGINAL_TEST_DAYS, 947, 200, 2660)
    assert main["day_id"].is_unique and main["target_travel_minutes"].gt(0).all()
    assert tuple(len(frame) for frame in partitions.values()) == (4051, 771, ORIGINAL_TEST_DAYS)
    groups = [set(frame["household_id"]) for frame in (fit, matching, partitions["validation"], test)]
    assert all(not group.intersection(other) for i, group in enumerate(groups) for other in groups[i + 1:])
    assert set(donor_ids) == set(fit["person_id"]) == set(held_back["person_id"])
    training_ids = set(partitions["train"]["day_id"])
    assert set(donor_days["day_id"]) | set(matching["day_id"]) <= training_ids

    if expanded:
        test_file = EXPANDED_SOURCE / "测试集_4383个人日.csv"
        split_manifest = json.loads((EXPANDED_SOURCE / "测试集处理清单.json").read_text("utf-8"))
        digest = sha256(test_file)
        assert split_manifest["output_sha256"][test_file.name] == digest
        assert all(hashes[name] == value for name, value in split_manifest["source_sha256"].items())
        hashes[test_file.name] = digest
        test = read_csv(test_file).sort_values("day_id").reset_index(drop=True)
        eligible = main.loc[~main["household_id"].isin(donors["household_id"])]
        assert len(test) == EXPANDED_TEST_DAYS and test["day_id"].is_unique and test["split"].eq("test").all()
        assert (test["person_id"].nunique(), test["household_id"].nunique()) == (2938, 1965)
        pd.testing.assert_frame_equal(
            test.drop(columns="split").rename(columns={"original_split": "split"})[eligible.columns],
            eligible.sort_values("day_id").reset_index(drop=True),
            check_dtype=False,
        )

    observed_flags = test[PART_COLS].to_numpy()
    observed_minutes = test[TIME_COLS].to_numpy(float)
    assert np.isin(observed_flags, [0, 1]).all()
    assert np.isfinite(observed_minutes).all() and (observed_minutes >= 0).all()
    assert np.allclose(observed_minutes.sum(axis=1), BUDGET)
    assert (observed_minutes[:, 1:-1][observed_flags == 0] == 0).all()
    day_index(test)
    for table in (fit, matching, donors, test):
        assert table[fields].notna().all().all() and table[fields].ne("").all().all()

    # The training partition supplies attribute ranges only. Its activity labels do not enter Gower matching.
    encoder = AttributeEncoder(fields).fit(pd.concat([fit[fields], matching[fields]], ignore_index=True))
    distances = encoder.gower(test, donors)
    indices = np.argsort(distances, axis=1, kind="stable")[:, :CANDIDATES]
    nearest = np.take_along_axis(distances, indices, axis=1)
    weights = softmax(-nearest / TEMPERATURE, axis=1)
    payloads = test[prompt_inputs].to_dict("records")
    plan = {
        "method": "gower_revised_diary_conditioned_glm",
        "model": MODEL, "training_rounds": 0, "profile_donors": 200,
        "diaries_used_to_create_profiles": 947, "test_person_days": len(test),
        "test_people": test["person_id"].nunique(), "test_households": test["household_id"].nunique(),
        "candidates_per_day": CANDIDATES, "expected_valid_predictions": CANDIDATES * len(test),
        "gower_temperature": TEMPERATURE,
        "gower_training_numeric_ranges": {
            name: [float(low), float(low + span)]
            for name, low, span in zip(encoder.num, encoder.low, encoder.span)
        },
        "target_inputs": prompt_inputs,
        "travel_target": "strictly positive minutes, including transfer waiting",
        "recipient_day_budget_minutes": int(BUDGET),
        "individual_selector": "minimize weighted mean of equally scaled Jaccard distance and time share distance",
        "time_share_distance_denominator": int(2 * BUDGET),
        "reproducible_ties": "donor person ID order for equal Gower distances, then candidate rank for equal selector scores",
        "age_groups": ["18-34", "35-54", "55+"],
        "day_type_groups": ["weekday", "weekend"],
        "profile_sha256": sha256(PROFILE_FILE), "profile_mapping_sha256": sha256(PROFILE_IDS),
        "inputs_sha256": hashes,
        "example_api_settings": {key: value for key, value in TravelJob("plan", PROMPT, {}, "forecast", 768).payload().items() if key != "messages"},
        "system_prompt": PROMPT,
    }
    if expanded:
        plan["evaluation_sample"] = "all adult positive-travel person-days outside the donor households"
        plan["test_person_days_by_original_split"] = test["original_split"].value_counts().to_dict()
        plan["gower_scale_source"] = "original training-partition covariate ranges, held fixed for both test cohorts"
    return test, donors, profiles, indices, nearest, weights, payloads, plan


def jaccard(flags, reference):
    intersection = np.logical_and(flags, reference).sum(axis=-1)
    union = np.logical_or(flags, reference).sum(axis=-1)
    return np.divide(intersection, union, out=np.ones(intersection.shape, float), where=union > 0)


def representative(flags, minutes, weights):
    diff_labels = 1.0 - jaccard(flags[:, None, :], flags[None, :, :])
    diff_time = np.abs(minutes[:, None, :] - minutes[None, :, :]).sum(axis=2) / (2 * BUDGET)
    return int(np.argmin((0.5 * (diff_labels + diff_time)) @ weights))


def result_row(row, candidate_values, weights, donor_ids, distances):
    flags = np.array([value["participation"][1:] for value in candidate_values], dtype=bool)
    minutes = np.array([value["minutes"] for value in candidate_values], dtype=float)
    assert (minutes[:, -1] > 0).all() and (minutes.sum(axis=1) == BUDGET).all()
    chosen = representative(flags, minutes, weights)
    point = minutes[chosen]
    actual_time = row[TIME_COLS].to_numpy(float)
    actual_flags = row[PART_COLS].to_numpy(bool)
    predicted_probability = weights @ flags
    expected_minutes = weights @ minutes
    assert np.isclose(expected_minutes.sum(), BUDGET)
    out = {
        **{key: row[key] for key in [*IDS, "day_of_week", "age_years", "gender"]},
        "selected_donor_id": donor_ids[chosen],
        "selected_candidate_rank": chosen + 1,
        "selected_gower_distance": distances[chosen],
        "selected_candidate_weight": weights[chosen],
        "activity_set_jaccard": float(jaccard(flags[chosen], actual_flags)),
        "time_mae_minutes": np.abs(point - actual_time).mean(),
        "travel_abs_error_minutes": abs(point[-1] - actual_time[-1]),
        "participation_brier": ((predicted_probability - actual_flags) ** 2).mean(),
    }
    for k, column in enumerate(PART_COLS):
        activity = column.removeprefix("target_").removesuffix("_participation")
        out[f"predicted_{activity}_participation"] = int(flags[chosen, k])
        out[f"predicted_{activity}_probability"] = predicted_probability[k]
        out[f"observed_{activity}_participation"] = int(actual_flags[k])
    for k, activity in enumerate(TIME):
        out[f"predicted_{activity}_minutes"] = point[k]
        out[f"expected_{activity}_minutes"] = expected_minutes[k]
        out[f"observed_{activity}_minutes"] = actual_time[k]
    if "original_split" in row:
        out["original_split"] = row["original_split"]
    return out


def write_group_results(predictions, directory):
    groups = {
        "all": pd.Series("all", index=predictions.index),
        "gender": predictions["gender"],
        "age_group": pd.cut(predictions["age_years"], [18, 35, 55, np.inf], labels=["18-34", "35-54", "55+"], right=False),
        "day_type": pd.Series(np.where(day_index(predictions) >= 5, "weekend", "weekday"), index=predictions.index),
    }
    overall, components = [], []
    for dimension, values in groups.items():
        for group, day_rows in predictions.groupby(values, observed=True, sort=True):
            prefix = {"dimension": dimension, "group": str(group), "person_days": len(day_rows),
                      "people": day_rows["person_id"].nunique(), "households": day_rows["household_id"].nunique()}
            metrics = ["activity_set_jaccard", "time_mae_minutes", "travel_abs_error_minutes", "participation_brier"]
            overall.append({**prefix, **{key: day_rows[key].mean() for key in metrics}})
            for activity in TIME:
                expected = day_rows[f"expected_{activity}_minutes"]
                actual = day_rows[f"observed_{activity}_minutes"]
                point = day_rows[f"predicted_{activity}_minutes"]
                probability = f"predicted_{activity}_probability"
                p = day_rows[probability].mean() if probability in day_rows else None
                z = day_rows[f"observed_{activity}_participation"].mean() if p is not None else None
                components.append({
                    **prefix, "activity": activity,
                    "predicted_participation_rate": p, "observed_participation_rate": z,
                    "participation_bias_pp": None if p is None else 100 * (p - z),
                    "expected_mean_minutes": expected.mean(), "observed_mean_minutes": actual.mean(),
                    "duration_bias_minutes": (expected - actual).mean(),
                    "individual_duration_mae_minutes": (point - actual).abs().mean(),
                })
    atomic_csv(directory / "总体与分组误差.csv", pd.DataFrame(overall))
    atomic_csv(directory / "总体与分组活动统计.csv", pd.DataFrame(components))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the frozen inputs and local forecast calculations")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--expanded", action="store_true", help="Use the frozen 4,383-day test set")
    args = parser.parse_args()
    test, donors, profiles, indices, distances, weights, payloads, plan = prepare(args.expanded)
    profile_keys = donors["person_id"].tolist()
    run_dir = EXPANDED_ROOT if args.expanded else ROOT
    run_dir.mkdir(exist_ok=True)
    logs = run_dir / "运行记录"
    results = run_dir / "实验结果"
    total = plan["expected_valid_predictions"]
    test_days = len(test)
    reuse_path = logs / "缓存复用.json"
    reused = json.loads(reuse_path.read_text("utf-8"))["reused_predictions"] if reuse_path.exists() else 0
    plan_path = run_dir / "实验设置.json"
    if plan_path.exists():
        assert json.loads(plan_path.read_text(encoding="utf-8")) == plan, "The frozen configuration changed"
    else:
        atomic_json(plan_path, plan)

    if args.check:
        sample = [{"participation": [1, 1, 0, 0, 0, 0, 0], "minutes": [900, 480, 0, 0, 0, 0, 0, 60]},
                  {"participation": [1, 0, 1, 0, 0, 0, 0], "minutes": [1350, 0, 60, 0, 0, 0, 0, 30]}]
        forecast = result_row(test.iloc[0], sample, np.array([0.75, 0.25]), ["example_a", "example_b"], [0.1, 0.2])
        assert forecast["predicted_work_study_minutes"] == 480
        assert forecast["predicted_work_study_probability"] == 0.75
        assert forecast["expected_work_study_minutes"] == 360
        assert forecast["expected_travel_minutes"] == 52.5
        job = TravelJob("check", PROMPT, {}, "forecast", 768)
        try:
            job.validate({"participation": [0]*6, "away_minutes": [0]*7})
        except ValueError as error:
            assert "strictly positive" in str(error)
        else:
            raise AssertionError("Zero travel was accepted")
        print(f"Verified {len(test)} days, {len(profiles)} reference profiles and {total:,} planned calls.", flush=True)
        return

    logs.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    with (logs / "formal.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        started = datetime.now(timezone.utc).isoformat()
        finished_days = 0

        def status(stage, done, expected, stats, **details):
            state = {
                "stage": stage, "pid": os.getpid(), "started_utc": started,
                "updated_utc": datetime.now(timezone.utc).isoformat(), "target_days": test_days,
                "completed_person_days": finished_days, "expected_valid_predictions": total,
                "reused_valid_predictions": reused,
                "batch_completed": done, "batch_total": expected, **stats, **details,
            }
            atomic_json(logs / "进度.json", state)
            print(json.dumps(state, ensure_ascii=False), flush=True)

        cache = RunCache(logs / "候选方案.sqlite3", status, OnlineClient(get_key()), args.workers)
        predictions = []
        try:
            for start in range(0, test_days, BATCH_DAYS):
                stop = min(start + BATCH_DAYS, test_days)
                rows = []
                for i in range(start, stop):
                    jobs = [
                        TravelJob(f"test:{test.at[i, 'day_id']}:{profile_keys[j]}", PROMPT,
                                  {"target": payloads[i], "behavioral_reference": profiles[j]}, "forecast", 768)
                        for j in indices[i]
                    ]
                    rows.append(jobs)
                all_jobs = [job for jobs in rows for job in jobs]
                stage = f"test_days_{start+1:04d}_{stop:04d}"
                for attempt in range(4):
                    try:
                        outputs = cache.run(all_jobs, stage)
                        break
                    except RequestFailure as error:
                        permanent_codes = {"1113", "1308", "1309", "1310", "1311", "1313", "1314", "1315", "1316"}
                        unrecoverable = any(
                            reason in permanent_codes or (http is not None and http not in {200, 408, 429, 500, 502, 503, 504})
                            for http, reason, _ in error.attempts
                        )
                        if unrecoverable or attempt == 3:
                            raise
                        status("retry_wait", 0, len(all_jobs), cache.statistics(), reason=str(error), batch=stage)
                        time.sleep(min(15 * (attempt + 1), 45))
                for i, jobs in zip(range(start, stop), rows):
                    candidates = [outputs[job.name] for job in jobs]
                    predictions.append(result_row(test.iloc[i], candidates, weights[i],
                                                  [profile_keys[j] for j in indices[i]], distances[i]))
                finished_days = stop
                atomic_csv(results / "个人日预测.csv", pd.DataFrame(predictions))
                status("person_days_saved", len(all_jobs), len(all_jobs), cache.statistics())
            stats = cache.statistics()
            assert stats["completed_jobs"] == total
            write_group_results(pd.DataFrame(predictions), results)
            status("completed", total, total, stats)
        except Exception as error:
            status("stopped", 0, 0, cache.statistics(), reason=str(error))
            raise
        finally:
            cache.conn.close()


if __name__ == "__main__":
    main()
