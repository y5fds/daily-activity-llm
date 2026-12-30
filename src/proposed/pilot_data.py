"""Frozen pilot cohorts, identical candidate draws and donor-profile preparation."""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
import getpass
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from pilot_api import ACT, TIMES, FORECAST, PROFILE, CRITIQUE, Job, MODEL, RunCache, OnlineClient

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "01_实验输入"
sys.path.insert(0, str(ROOT.parent / "02_代码与配置"))
from experiment_core import load_inputs, sha256

DATA = ROOT / "02_样本与抽取"
PORTRAITS = ROOT / "03_画像"
LOGS = ROOT / "04_调用缓存与日志"
RESULTS = ROOT / "05_结果"
SEED = 20261127
ROUNDS, M, C = 10, 12, 48
PAIR_REPS, PLAIN_REPS = 1, 32
FIT_N, EVAL_N = 200, 100


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Windows can briefly prevent replacement while a status reader has the file open.
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.02 * min(2**attempt, 16))


def sample_cohorts(pool, fields):
    # Score candidate household draws on the ten input marginals only.
    rng = np.random.default_rng(SEED)
    groups, group_id = np.unique(pool["household_id"], return_inverse=True)
    sizes = np.bincount(group_id)
    binned = pool[fields + ["day_of_week"]].astype(str).copy()
    binned["age_years"] = (pool["age_years"] // 10).astype(str)
    blocks = []
    for field in binned:
        _, code = np.unique(binned[field], return_inverse=True)
        block = np.zeros((len(groups), int(code.max()) + 1), dtype=int)
        np.add.at(block, (group_id, code), 1)
        blocks.append(block)
    population = [a.sum(0) / len(pool) for a in blocks]
    best = None
    for _ in range(1600):
        order = rng.permutation(len(groups))
        ending = sizes[order].cumsum()
        first = int(np.searchsorted(ending, FIT_N)) + 1
        if first > 1 and abs(ending[first - 2] - FIT_N) < abs(ending[first - 1] - FIT_N):
            first -= 1
        second = int(np.searchsorted(ending, ending[first - 1] + EVAL_N)) + 1
        if second > first + 1 and abs(ending[second - 2] - ending[first - 1] - EVAL_N) < abs(ending[second - 1] - ending[first - 1] - EVAL_N):
            second -= 1
        a, b = order[:first], order[first:second]
        na, nb = int(sizes[a].sum()), int(sizes[b].sum())
        error = (abs(na - FIT_N) + abs(nb - EVAL_N)) / 30
        for block, truth in zip(blocks, population):
            error += (abs(block[a].sum(0) / na - truth).sum() + abs(block[b].sum(0) / nb - truth).sum()) / (2 * len(blocks))
        if best is None or error < best[0]:
            best = error, a, b
    a, b = best[1:]
    return tuple(pool[pool["household_id"].isin(groups[j])].sort_values("day_id").reset_index(drop=True) for j in (a, b))


def draw_schedule(n_days, n_personas):
    rng = np.random.default_rng(SEED + 1)
    buffers = [[] for _ in range(n_days)]
    population = np.arange(n_personas)
    rounds = []
    for _ in range(ROUNDS):
        added, current = [], []
        for i, cache in enumerate(buffers):
            available = np.setdiff1d(population, cache, assume_unique=True)
            new = rng.choice(available, M, replace=False).tolist()
            buffers[i] = (cache + new)[-C:]
            added.append(new)
            current.append(buffers[i])
        rounds.append({"draws": added, "buffers": current})
    return rounds


def summary(df):
    return {
        "person_days": len(df), "people": int(df["person_id"].nunique()),
        "households": int(df["household_id"].nunique()),
        "by_day": dict(Counter(df["day_of_week"])),
        "by_employment": dict(Counter(df["employment"])),
    }


def prepare():
    fields, donors, fit, check, pool, _, val, test = load_inputs(SOURCE)
    train, evaluate = sample_cohorts(pool, fields)
    groups = [set(t["household_id"]) for t in (fit, train, evaluate, val, test)]
    assert all(not a.intersection(b) for i, a in enumerate(groups) for b in groups[i + 1:])
    rounds = draw_schedule(len(train), len(donors))
    unique = sum(len({j for r in rounds for j in r["draws"][i]}) for i in range(len(train)))
    plan = {
        "seed": SEED, "model": MODEL, "reasoning_effort": "low",
        "candidate_personas": len(donors), "training_rounds": ROUNDS, "M": M, "C": C,
        "repetitions_per_portrait_pair": PAIR_REPS, "plain_llm_repetitions_per_evaluation_day": PLAIN_REPS,
        "pilot_training": summary(train), "pilot_evaluation": summary(evaluate),
        "initial_profile_fit_days": len(fit), "reserved_donor_check_days": len(check),
        "draw_positions_per_profile_version": len(train) * M * ROUNDS,
        "distinct_training_pairs_per_profile_version": unique,
        "evaluation_pairs_per_profile_version": len(evaluate) * len(donors),
        "planned_persona_revision_passes": 1,
        "planned_jobs": 3 * len(donors) + len(fit) + 2 * len(check)
                        + 2 * (unique + len(evaluate) * len(donors)) * PAIR_REPS
                        + len(evaluate) * PLAIN_REPS,
        "formal_validation_days": len(val), "formal_test_days": len(test),
        "all_household_intersections_zero": True,
        "source_sha256": {p.name: sha256(p) for p in SOURCE.iterdir() if p.is_file()},
    }
    if (DATA / "plan.json").is_file():
        old_plan = json.loads((DATA / "plan.json").read_text(encoding="utf-8"))
        if old_plan != plan:
            raise RuntimeError("Pilot plan changed. Use a separate run directory.")
    save_json(DATA / "plan.json", plan)
    save_json(DATA / "pilot_ids.json", {
        "training_day_ids": train["day_id"].tolist(),
        "evaluation_day_ids": evaluate["day_id"].tolist(),
        "donor_person_ids_in_index_order": donors["person_id"].tolist(),
    })
    save_json(DATA / "candidate_draws.json", rounds)
    return fields, donors, fit, check, train, evaluate, rounds, plan


def report(stage, done, total, stats):
    status = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage, "stage_completed": done, "stage_total": total, **stats,
    }
    save_json(LOGS / "status.json", status)
    print(json.dumps(status, ensure_ascii=False), flush=True)


def attributes(row, fields, weekday=False):
    keys = fields + (["day_of_week"] if weekday else [])
    return {k: row[k] for k in keys}


def record(row):
    return {
        "weekday": row["day_of_week"],
        "participation": [int(row[f"target_{a}_participation"]) for a in ACT],
        "minutes": [round(float(row[f"target_{a}_minutes"]), 2) for a in TIMES],
    }


def forecast_job(name, row, fields, profile=None):
    user = {"target": attributes(row, fields, weekday=True)}
    if profile is not None:
        user["behavioral_reference"] = profile
    return Job(name, FORECAST, user, "forecast", 768)


def donor_jobs(donors, fit, fields):
    grouped = {k: g.to_dict("records") for k, g in fit.groupby("person_id", sort=False)}
    donors = donors.to_dict("records")
    info = [{
        "attributes": attributes(donor, fields),
        "participation_order": ACT, "minute_order": TIMES,
        "diary": [record(row) for row in grouped[donor["person_id"]]],
    } for donor in donors]
    return donors, grouped, info


def initial_profiles(cache, donors, fit, fields):
    donor_rows, grouped, info = donor_jobs(donors, fit, fields)
    jobs = [Job(f"initial:{j}", PROFILE, item, "profile", 1280) for j, item in enumerate(info)]
    results = cache.run(jobs, "initial_profiles")
    profiles = [results[job.name] for job in jobs]
    save_json(PORTRAITS / "initial_profiles.json", profiles)
    return donor_rows, grouped, info, profiles


def revise_profiles(cache, donor_rows, grouped, info, profiles, fields):
    simulations = []
    for j, donor in enumerate(donor_rows):
        simulations.extend(
            forecast_job(f"donor_fit:{j}:{i}", row, fields, profiles[j])
            for i, row in enumerate(grouped[donor["person_id"]])
        )
    simulated = cache.run(simulations, "donor_fit_simulations")
    feedback_jobs = []
    for j, inputs in enumerate(info):
        compared = [dict(obs, predicted=simulated[f"donor_fit:{j}:{i}"])
                    for i, obs in enumerate(inputs["diary"])]
        payload = {"initial_profile": profiles[j], "minute_order": TIMES,
                   "participation_order": ACT, "observed_vs_simulated": compared}
        feedback_jobs.append(Job(f"feedback:{j}", CRITIQUE, payload, "critique", 1280))
    critiques = cache.run(feedback_jobs, "donor_feedback")
    save_json(PORTRAITS / "donor_feedback.json", [critiques[j.name] for j in feedback_jobs])
    revision_jobs = [
        Job(f"revised:{j}", PROFILE + " Revise the initial profile using the feedback only where supported by the original diary.",
            dict(item, initial_profile=profiles[j], feedback=critiques[f"feedback:{j}"]["feedback"]), "profile", 1440)
        for j, item in enumerate(info)
    ]
    revised = cache.run(revision_jobs, "revised_profiles")
    profiles_revised = [revised[job.name] for job in revision_jobs]
    save_json(PORTRAITS / "revised_profiles.json", profiles_revised)
    return profiles_revised


def get_key():
    key = os.getenv("ZHIPUAI_API_KEY") or os.getenv("ZAI_API_KEY")
    if not key:
        key = getpass.getpass("Zhipu API key (hidden): ") if sys.stdin.isatty() else sys.stdin.readline()
    if not key.strip():
        raise RuntimeError("Zhipu API key is unavailable")
    return key.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    fields, donors, fit, _, _, _, _, plan = prepare()
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if not args.prepare_only:
        cache = RunCache(LOGS / "responses.sqlite3", report, OnlineClient(get_key()), args.workers)
        try:
            initial_profiles(cache, donors, fit, fields)
        except Exception:
            report("stopped_initial_profiles", 0, len(donors), cache.statistics())
            raise
        finally:
            cache.conn.close()


if __name__ == "__main__":
    main()
