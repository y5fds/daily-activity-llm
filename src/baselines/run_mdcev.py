"""Fit and evaluate the PSRC 2025 MDCEV benchmark using 1,147 reference and 4,383 test days."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

from evaluation import (
    ACTIVITIES, DAYS, IDS, PART_COLS, TIME, TIME_COLS, metrics_for_points,
    prediction_table, representative_indices, summary_tables, targets,
)
from mdcev import BUDGET, fit, simulate


ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT.parent.parent / "处理后数据"
REFERENCE_DIR = PROCESSED / "正式实验数据_10项输入_仅有出行日"
TEST_DIR = PROCESSED / "正式实验数据_4383测试个人日"
OUTPUT = ROOT / "实验结果"
CONTINUOUS = ["age_years", "household_children", "household_vehicle_count", "household_size"]
PENALTIES = (0.0003, 0.003, 0.015)
FOLDS = 4
CANDIDATES = 64
SEED = 2718


class Design:
    def __init__(self, frame, fields):
        self.categorical = [field for field in fields if field not in CONTINUOUS]
        continuous = frame[CONTINUOUS].to_numpy(float)
        self.lower = continuous.min(axis=0)
        self.span = np.ptp(continuous, axis=0)
        self.span[self.span == 0] = 1
        self.onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.onehot.fit(frame[self.categorical].astype(str))
        self.terms = [
            "intercept", *CONTINUOUS, *self.onehot.get_feature_names_out(self.categorical)
        ]

    def transform(self, frame):
        continuous = frame[CONTINUOUS].to_numpy(float)
        scaled = ((continuous - self.lower) / self.span).clip(0, 1)
        categorical = self.onehot.transform(frame[self.categorical].astype(str))
        return np.column_stack([np.ones(len(frame)), scaled, categorical])

    def settings(self):
        return {
            "continuous_fields": CONTINUOUS,
            "lower": self.lower.tolist(),
            "span": self.span.tolist(),
            "categorical_fields": self.categorical,
            "categories": [levels.tolist() for levels in self.onehot.categories_],
            "terms": self.terms,
        }


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def checked_csv(path, manifest):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if manifest["output_sha256"][path.name] != actual:
        raise ValueError(f"Input digest differs from the frozen manifest: {path.name}")
    return pd.read_csv(path, dtype=dict.fromkeys(IDS, str), keep_default_na=False), actual


def load_data():
    reference_manifest = load_json(REFERENCE_DIR / "处理清单.json")
    test_manifest = load_json(TEST_DIR / "测试集处理清单.json")
    train, train_hash = checked_csv(REFERENCE_DIR / "donor_days.csv", reference_manifest)
    test, test_hash = checked_csv(TEST_DIR / "测试集_4383个人日.csv", test_manifest)
    schema = load_json(REFERENCE_DIR / "feature_sets.json")
    fields = schema["prediction_inputs"]
    if len(fields) != 10 or fields[-1] != "day_of_week" or schema["time_budget_minutes"] != BUDGET:
        raise ValueError("The frozen input schema does not match the ten-input daily task.")

    for frame, expected in ((train, (1147, 200, 155)), (test, (4383, 2938, 1965))):
        counts = (len(frame), frame["person_id"].nunique(), frame["household_id"].nunique())
        if counts != expected or not frame["day_id"].is_unique:
            raise ValueError(f"Unexpected person-day, adult or household counts: {counts}")
        raw_flags = frame[PART_COLS].to_numpy()
        flags, minutes = targets(frame)
        if (
            not np.isin(raw_flags, [0, 1]).all()
            or not np.isfinite(minutes).all()
            or (minutes < 0).any()
            or (minutes[:, [0, -1]] <= 0).any()
            or (minutes[:, 1:-1][~flags] != 0).any()
            or not np.allclose(minutes.sum(axis=1), BUDGET, rtol=0, atol=1e-7)
        ):
            raise ValueError("The observed participation or minutes violate the task definitions.")
        if (frame[fields] == "").any().any() or not frame["day_of_week"].isin(DAYS).all():
            raise ValueError("An input is blank or the day of the week is invalid.")
    if any(set(train[key]).intersection(test[key]) for key in IDS):
        raise ValueError("The fitting and test data overlap.")

    roles = train["persona_role"].value_counts().to_dict()
    if roles != {"persona_fit": 947, "persona_internal_check": 200}:
        raise ValueError(f"Unexpected reference diary roles: {roles}")
    if not test["split"].eq("test").all():
        raise ValueError("The evaluation file must contain only test rows.")
    data_settings = {
        "inputs": fields,
        "reference_file": str((REFERENCE_DIR / "donor_days.csv").relative_to(PROCESSED)),
        "reference_sha256": train_hash,
        "test_file": str((TEST_DIR / "测试集_4383个人日.csv").relative_to(PROCESSED)),
        "test_sha256": test_hash,
        "training_roles": roles,
        "training_counts": {"person_days": 1147, "people": 200, "households": 155},
        "test_counts": {"person_days": 4383, "people": 2938, "households": 1965},
    }
    return (
        train.sort_values("day_id", kind="stable").reset_index(drop=True),
        test.sort_values("day_id", kind="stable").reset_index(drop=True),
        fields,
        data_settings,
    )


def select_penalty(train, fields):
    folders = GroupKFold(n_splits=FOLDS).split(train, groups=train["household_id"])
    records = []
    for fold, (fitting_rows, validation_rows) in enumerate(folders, start=1):
        fitting = train.iloc[fitting_rows]
        validation = train.iloc[validation_rows]
        encoder = Design(fitting, fields)
        x_fit = encoder.transform(fitting)
        x_valid = encoder.transform(validation)
        fit_flags, fit_minutes = targets(fitting)
        obs_flags, obs_minutes = targets(validation)
        for penalty in PENALTIES:
            model = fit(x_fit, fit_minutes, fit_flags, penalty)
            flags, minutes, _ = simulate(model, x_valid, CANDIDATES, seed=SEED)
            selected = representative_indices(flags, minutes)
            rows = np.arange(len(validation))
            metrics = metrics_for_points(flags[rows, selected], minutes[rows, selected], obs_flags, obs_minutes)
            joint_loss = 0.5 * (
                1 - metrics["activity_set_jaccard"]
                + len(TIME) * metrics["time_mae_minutes"] / (2 * BUDGET)
            )
            records.append({
                "fold": fold, "ridge": penalty, "person_days": len(validation),
                "households": validation["household_id"].nunique(),
                "mean_joint_loss": joint_loss.mean(),
                "mean_jaccard": metrics["activity_set_jaccard"].mean(),
                "mean_duration_mae": metrics["time_mae_minutes"].mean(),
            })
            print(f"Fold {fold}/{FOLDS}, ridge={penalty:g}, joint loss={joint_loss.mean():.5f}", flush=True)
    scores = pd.DataFrame(records)
    weighted_loss = (scores["mean_joint_loss"] * scores["person_days"]).groupby(scores["ridge"]).sum()
    penalty = float(weighted_loss.idxmin())
    return penalty, scores


def atomic_write(path, value):
    temporary = path.with_name(f".{path.name}.tmp")
    if isinstance(value, pd.DataFrame):
        value.to_csv(temporary, index=False, encoding="utf-8-sig", float_format="%.10g")
    else:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    temporary.replace(path)


def main():
    train, test, fields, data_settings = load_data()
    print("Verified 1,147 fitting days and 4,383 household-disjoint test days.", flush=True)
    penalty, validation = select_penalty(train, fields)
    encoder = Design(train, fields)
    fit_flags, fit_minutes = targets(train)
    model = fit(encoder.transform(train), fit_minutes, fit_flags, penalty)
    print(f"Refitted MDCEV with ridge={penalty:g}. Simulating {len(test) * CANDIDATES:,} feasible days.", flush=True)
    flags, minutes, draws_used = simulate(model, encoder.transform(test), CANDIDATES, seed=SEED)
    predictions = prediction_table(test, flags, minutes, draws_used)
    overall, activities = summary_tables(predictions)

    OUTPUT.mkdir(exist_ok=True)
    atomic_write(OUTPUT / "个人日预测.csv", predictions)
    atomic_write(OUTPUT / "总体与分组误差.csv", overall)
    atomic_write(OUTPUT / "总体与分组活动统计.csv", activities)
    atomic_write(OUTPUT / "训练内交叉验证.csv", validation)
    atomic_write(ROOT / "拟合参数.json", {
        "data": data_settings,
        "specification": "log-utility gamma-profile MDCEV; home outside good",
        "time_components": TIME,
        "participation_labels": ACTIVITIES[1:],
        "budget_minutes": BUDGET,
        "estimation": "penalized standard MDCEV likelihood fitted on observed positive-travel days",
        "prediction": "retain only positive-home and positive-travel draws; round to integer minutes",
        "design": encoder.settings(),
        "ridge": penalty,
        "ridge_candidates": PENALTIES,
        "cross_validation_folds": FOLDS,
        "cross_validation_group": "household_id",
        "candidates_per_person_day": CANDIDATES,
        "accepted_test_candidates": int(len(test) * CANDIDATES),
        "simulation_seed": SEED,
        "max_draws_used_for_one_test_day": int(draws_used.max()),
        "mean_draws_used_per_test_day": float(draws_used.mean()),
        "model": {key: value.tolist() if isinstance(value, np.ndarray) else value
                  for key, value in asdict(model).items()},
    })
    print(overall.loc[overall["dimension"] == "all"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
