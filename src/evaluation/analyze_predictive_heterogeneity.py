"""Recompute point-prediction heterogeneity and audit the saved GLM candidates offline."""

import importlib.util
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
MODEL_DIRS = {
    "MDCEV": "MDCEV正式实验_1147训练_4383测试",
    "KNN": "KNN正式实验_1147参考_4383测试",
    "MLP": "MLP正式实验_1147训练_4383测试",
    "CVAE": "CVAE正式实验_1147训练_4383测试",
    "Our method": "GLM正式实验_Gower_4383",
}
IDS = ["day_id", "person_id", "household_id"]
ACTIVITIES = {
    "work_study": "Work and education",
    "maintenance": "Maintenance",
    "dining": "Dining",
    "leisure": "Leisure and social activities",
    "escort": "Escort",
    "other": "Other out-of-home activities",
}
TIME = {"home": "Home", **ACTIVITIES, "travel": "Travel"}
METRICS = ["hit_rate_pct", "jaccard_similarity", "exact_match_rate_pct", "brier_score",
           "duration_mae_min", "travel_mae_min"]
GROUPS = {
    "Age": ["18–34", "35–54", "55 or older"],
    "Gender": ["Male", "Female", "Nonbinary or other"],
    "Employment status": ["Full-time employee", "Part-time employee", "Self-employed",
                          "No paid employment"],
    "Day type": ["Weekday", "Weekend"],
}
N = 4383
M = 64
BUDGET = 1440
TOL = 2e-6
STD_MIN_CELL = 20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cols(prefix, suffix, keys=ACTIVITIES):
    return [f"{prefix}_{key}_{suffix}" for key in keys]


def read_models(test):
    predictions, daily, activity = {}, {}, []
    obs_z = test[cols("target", "participation")].to_numpy(int)
    obs_t = test[cols("target", "minutes", TIME)].to_numpy(float)
    saved_overall = pd.read_csv(
        ROOT / "bhat2005_additional_metrics" / "expanded_individual_metrics.csv"
    ).set_index("method")
    expected_metrics = [
        "hit_rate_pct", "jaccard_similarity", "exact_match_rate_pct", "brier_score",
        "duration_mae_minutes", "travel_mae_minutes",
    ]
    common_time = None
    for model, directory in MODEL_DIRS.items():
        source = ROOT / directory / "实验结果" / "个人日预测.csv"
        p = pd.read_csv(source, dtype=dict.fromkeys(IDS, str), encoding="utf-8-sig",
                        float_precision="round_trip").set_index("day_id").sort_index()
        require(len(p) == N and p.index.is_unique and p.index.equals(test.index),
                f"{model}: evaluation day IDs differ.")
        require(p[IDS[1:]].equals(test[IDS[1:]]), f"{model}: participant keys differ.")
        z, pred_z, prob, t, pred_t = [
            p[fields].to_numpy(float)
            for fields in (cols("observed", "participation"), cols("predicted", "participation"),
                           cols("predicted", "probability"), cols("observed", "minutes", TIME),
                           cols("predicted", "minutes", TIME))
        ]
        if common_time is None:
            common_time = t
        require(np.array_equal(z, obs_z) and np.array_equal(t, common_time)
                and np.allclose(t, obs_t, atol=TOL, rtol=0), f"{model}: observed outcomes differ.")
        require(np.isin(pred_z, (0, 1)).all() and ((prob >= 0) & (prob <= 1)).all(),
                f"{model}: invalid predicted participation.")
        require((t >= 0).all() and (pred_t >= 0).all()
                and np.allclose(t.sum(1), BUDGET, rtol=0, atol=TOL)
                and (pred_t.sum(1) == BUDGET).all(), f"{model}: invalid minutes.")
        z, pred_z = z.astype(bool), pred_z.astype(bool)
        union = (z | pred_z).sum(axis=1)
        jaccard = np.divide((z & pred_z).sum(axis=1), union, out=np.ones(N), where=union > 0)
        abs_t = np.abs(pred_t - t)
        values = pd.DataFrame({
            "hit_rate_pct": 100 * (z == pred_z).mean(axis=1),
            "jaccard_similarity": jaccard,
            "exact_match_rate_pct": 100 * (z == pred_z).all(axis=1),
            "brier_score": np.square(prob - z).mean(axis=1),
            "duration_mae_min": abs_t.mean(axis=1),
            "travel_mae_min": abs_t[:, -1],
        }, index=test.index)
        require(np.allclose(values[METRICS].mean(), saved_overall.loc[model, expected_metrics],
                            atol=1e-8, rtol=0), f"{model}: six overall metrics differ from Section 6.2.")
        for i, key in enumerate(TIME):
            result = {"model": model, "component": key, "activity": TIME[key],
                      "duration_mae_min": abs_t[:, i].mean()}
            if key in ACTIVITIES:
                observed, predicted = z[:, i-1], pred_z[:, i-1]
                tp = int((observed & predicted).sum())
                fp = int((~observed & predicted).sum())
                fn = int((observed & ~predicted).sum())
                tn = int((~observed & ~predicted).sum())
                require(tp + tn + fp + fn == N, "Confusion counts do not cover the sample.")
                result.update(tp=tp, fp=fp, fn=fn, tn=tn, observed_positive=tp+fn,
                              predicted_positive=tp+fp,
                              precision_pct=100*tp/(tp+fp) if tp+fp else np.nan,
                              recall_pct=100*tp/(tp+fn) if tp+fn else np.nan,
                              f1_pct=200*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan)
            activity.append(result)
        per_model = activity[-len(TIME):]
        require(np.isclose(np.mean([r["duration_mae_min"] for r in per_model]),
                           values.duration_mae_min.mean(), atol=1e-10, rtol=0)
                and np.isclose(per_model[-1]["duration_mae_min"], values.travel_mae_min.mean(),
                               atol=1e-10, rtol=0), f"{model}: component MAEs do not reconcile.")
        predictions[model] = p
        daily[model] = values
    return predictions, daily, pd.DataFrame(activity), obs_z.astype(bool), common_time


def group_attributes(frame):
    result = pd.DataFrame(index=frame.index)
    result["Age"] = pd.cut(frame["age_years"].astype(int), [17, 34, 54, np.inf],
                           labels=GROUPS["Age"]).astype("string")
    result["Gender"] = frame["gender"].map({
        "Boy/Man (cisgender or transgender)": "Male",
        "Girl/Woman (cisgender or transgender)": "Female",
        "Non-binary/Something else fits better": "Nonbinary or other",
    })
    result["Employment status"] = frame["employment"].map({
        "Employed full time (35+ hours/week, paid)": "Full-time employee",
        "Employed part time (fewer than 35 hours/week, paid)": "Part-time employee",
        "Self-employed": "Self-employed",
        "Self-employed (fewer than 35 hours/week, paid)": "Self-employed",
        "Unpaid volunteer or intern": "No paid employment",
        "Not employed for pay (e.g., unpaid furlough, looking for work, retired, stay-at-home parent, student)":
            "No paid employment",
    })
    if "day_of_week" in frame:
        result["Day type"] = frame["day_of_week"].map({
            "Monday": "Weekday", "Tuesday": "Weekday", "Wednesday": "Weekday",
            "Thursday": "Weekday", "Friday": "Weekday", "Saturday": "Weekend", "Sunday": "Weekend",
        })
    require(not result.isna().any().any(), "Unmapped age, gender, employment or day type.")
    return result


def group_performance(daily, masks):
    records = [
        {"dimension": dimension, "group": group, "model": model, "person_days": int(mask.sum()),
         **values.loc[mask, METRICS].mean().to_dict()}
        for dimension, group, mask in masks if mask.any()
        for model, values in daily.items()
    ]
    scores = pd.DataFrame(records)
    for (model, dimension), result in scores.groupby(["model", "dimension"], sort=False):
        require(result.person_days.sum() == N, f"{model}/{dimension}: incomplete grouping.")
        means = np.average(result[METRICS], axis=0, weights=result.person_days)
        require(np.allclose(means, daily[model][METRICS].mean(), rtol=0, atol=1e-10),
                f"{model}/{dimension}: six weighted metrics do not reconcile.")
    return scores


def comparisons(activity, population, daily):
    overall = {model: values.duration_mae_min.mean() for model, values in daily.items()}
    bench = min((m for m in overall if m != "Our method"), key=overall.get)
    overall_gain = overall[bench] - overall["Our method"]
    activity_comparison, activity_contribution = [], []
    for component, frame in activity.groupby("component", sort=False):
        named = frame.set_index("model")
        baselines = named.drop(index="Our method")
        own = named.loc["Our method"]
        mae_model = baselines.duration_mae_min.idxmin()
        mae = baselines.at[mae_model, "duration_mae_min"]
        has_f1 = pd.notna(own.f1_pct)
        f1_model = baselines.f1_pct.idxmax() if has_f1 else None
        f1 = baselines.at[f1_model, "f1_pct"] if has_f1 else np.nan
        activity_comparison.append({
            "component": component, "activity": own.activity, "our_f1_pct": own.f1_pct,
            "best_f1_baseline": f1_model, "best_baseline_f1_pct": f1,
            "f1_gain_pp": own.f1_pct-f1, "our_mae_min": own.duration_mae_min,
            "best_mae_baseline": mae_model, "best_baseline_mae_min": mae,
            "mae_gain_min": mae-own.duration_mae_min,
            "mae_reduction_pct": 100*(mae-own.duration_mae_min)/mae if mae else np.nan,
        })
        gain = (named.at[bench, "duration_mae_min"] - own.duration_mae_min) / len(TIME)
        activity_contribution.append({
            "component": component, "activity": own.activity, "fixed_baseline": bench,
            "baseline_mae_min": named.at[bench, "duration_mae_min"],
            "our_mae_min": own.duration_mae_min, "contribution_min": gain,
            "contribution_pct": 100*gain/overall_gain if overall_gain > 1e-12 else np.nan,
        })
    require(np.isclose(sum(r["contribution_min"] for r in activity_contribution), overall_gain),
            "Fixed-baseline component contributions do not reconcile.")

    population_comparison, population_contribution = [], []
    for (dimension, group), frame in population.groupby(["dimension", "group"], sort=False):
        named = frame.set_index("model")
        own = named.loc["Our method"]
        baselines = named.drop(index="Our method")
        best_j_model = baselines.jaccard_similarity.idxmax()
        best_t_model = baselines.duration_mae_min.idxmin()
        best_j = baselines.at[best_j_model, "jaccard_similarity"]
        best_t = baselines.at[best_t_model, "duration_mae_min"]
        population_comparison.append({
            "dimension": dimension, "group": group, "person_days": own.person_days,
            "best_jaccard_baseline": best_j_model, "our_jaccard": own.jaccard_similarity,
            "best_baseline_jaccard": best_j, "jaccard_gain": own.jaccard_similarity-best_j,
            "best_mae_baseline": best_t_model, "our_duration_mae_min": own.duration_mae_min,
            "best_baseline_mae_min": best_t, "mae_gain_min": best_t-own.duration_mae_min,
            "mae_reduction_pct": 100*(best_t-own.duration_mae_min)/best_t if best_t else np.nan,
            **{f"jaccard_gain_vs_{m.lower()}": own.jaccard_similarity-v.jaccard_similarity
               for m,v in baselines.iterrows()},
            **{f"mae_gain_min_vs_{m.lower()}": v.duration_mae_min-own.duration_mae_min
               for m,v in baselines.iterrows()},
        })
        if dimension != "All":
            base = named.loc[bench]
            share = own.person_days / N
            population_contribution.append({
                "dimension": dimension, "group": group, "person_days": own.person_days,
                "fixed_baseline": bench,
                "mae_contribution_min": share*(base.duration_mae_min-own.duration_mae_min),
                "jaccard_contribution": share*(own.jaccard_similarity-base.jaccard_similarity),
            })
    contrib = pd.DataFrame(population_contribution)
    require(np.allclose(contrib.groupby("dimension").mae_contribution_min.sum(), overall_gain)
            and np.allclose(contrib.groupby("dimension").jaccard_contribution.sum(),
                            daily["Our method"].jaccard_similarity.mean()-daily[bench].jaccard_similarity.mean()),
            "Group contributions do not reconcile within the four dimensions.")
    return {
        "activity_relative_performance": pd.DataFrame(activity_comparison),
        "activity_mae_contributions": pd.DataFrame(activity_contribution),
        "population_relative_performance": pd.DataFrame(population_comparison),
        "population_mae_contributions": contrib,
    }


def formal_inputs():
    # The existing prepare() only reads frozen inputs and reversibly recomputes Gower matching.
    path = ROOT / "GLM正式实验_Gower" / "run_formal.py"
    spec = importlib.util.spec_from_file_location("psrc_saved_inference", path)
    formal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(formal)
    test, donors, profiles, indices, distances, weights, _, plan = formal.prepare(expanded=True)
    config = json.loads((ROOT / MODEL_DIRS["Our method"] / "实验设置.json").read_text("utf-8"))
    for key in ("inputs_sha256", "profile_sha256", "profile_mapping_sha256", "candidates_per_day",
                "gower_training_numeric_ranges", "gower_temperature", "time_share_distance_denominator"):
        require(config[key] == plan[key], f"Reconstructed matching configuration differs in {key}.")
    diaries = formal.read_csv(formal.SOURCE / "donor_days.csv")
    require(len(donors) == 200 and len(profiles) == 200 and len(diaries) == 1147
            and diaries.persona_role.eq("persona_fit").sum() == 947, "Unexpected reference sample.")
    require(set(donors["person_id"]) == set(diaries["person_id"]), "Reference IDs differ.")
    return test.set_index("day_id"), donors, diaries, indices, distances, weights


def read_candidates(test, donors, indices, d, weights, pred):
    path = ROOT / MODEL_DIRS["Our method"] / "运行记录" / "候选方案.sqlite3"
    donor_ids = donors["person_id"].to_numpy()
    keys = {f"test:{day_id}:{donor_ids[j]}": i*M+r
            for i, day_id in enumerate(test.index) for r, j in enumerate(indices[i])}
    flags = np.empty((N*M, 7), dtype=float)
    times = np.empty((N*M, 8), dtype=float)
    with sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True) as db:
        for job, value in db.execute("SELECT job,value FROM results"):
            require(job in keys, "An unexpected candidate key is present in the formal cache.")
            index = keys.pop(job)
            candidate = json.loads(value)
            flags[index] = candidate["participation"]
            times[index] = candidate["minutes"]
    require(not keys, f"{len(keys)} formal candidates missing from the cache.")
    require(np.isin(flags, (0,1)).all() and (flags[:,0] == 1).all()
            and (times >= 0).all() and (np.mod(times, 1) == 0).all()
            and (times.sum(axis=1) == BUDGET).all() and (times[:,[0,7]] > 0).all()
            and (times[:,:7][flags == 0] == 0).all(), "Formal cache contains an infeasible candidate.")
    flags = flags.reshape(N,M,7)[:,:,1:].astype(bool)
    times = times.reshape(N,M,8)
    rank = pred.selected_candidate_rank.to_numpy(int)-1
    i = np.arange(N)
    point_z = flags[i,rank]
    point_t = times[i,rank]
    require(np.array_equal(donor_ids[indices[i,rank]].astype(str), pred.selected_donor_id.astype(str))
            and np.allclose(d[i,rank], pred.selected_gower_distance, rtol=0, atol=1e-9)
            and np.allclose(weights[i,rank], pred.selected_candidate_weight, rtol=0, atol=1e-9)
            and np.array_equal(point_z, pred[cols("predicted", "participation")].to_numpy(bool))
            and np.array_equal(point_t, pred[cols("predicted", "minutes", TIME)].to_numpy(float)),
            "The cached candidates do not reproduce the saved selected outcomes.")
    p = np.einsum("ij,ijk->ik", weights, flags)
    t = np.einsum("ij,ijk->ik", weights, times)
    require(np.allclose(p, pred[cols("predicted", "probability")], rtol=0, atol=1e-9)
            and np.allclose(t, pred[cols("expected", "minutes", TIME)], rtol=0, atol=1e-6),
            "Candidate weights do not reproduce the saved predictive moments.")
    return flags, times, point_z, point_t, p, path


def joint_loss(left_z, left_t, right_z, right_t):
    inter = (left_z & right_z).sum(axis=-1)
    union = (left_z | right_z).sum(axis=-1)
    jaccard = np.divide(inter, union, out=np.ones(inter.shape), where=union > 0)
    duration = np.abs(left_t-right_t).sum(axis=-1)/(2*BUDGET)
    return .5*(1-jaccard+duration)


def activity_diagnostics(z, flags, times, point_z, point_t, p, weights, original):
    dispersion = np.einsum(
        "ij,ij->i", weights, joint_loss(point_z[:,None,:], point_t[:,None,:], flags, times)
    )
    records = []
    for j,key in enumerate(ACTIVITIES):
        observed = z[:,j]
        exists = flags[:,:,j].any(axis=1)
        missed = observed & ~point_z[:,j]
        not_generated = missed & ~exists
        not_selected = missed & exists
        n_pos = int(observed.sum())
        n_missed = int(missed.sum())
        require(not_generated.sum()+not_selected.sum()==n_missed,
                f"{key}: candidate-stage counts do not reconcile.")
        result = original.loc[original.component.eq(key)].iloc[0]
        gaps = []
        for i in np.flatnonzero(not_selected):
            available = flags[i,:,j]
            loss = joint_loss(flags[i,available,None,:], times[i,available,None,:],
                              flags[i,None,:,:], times[i,None,:,:]) @ weights[i]
            gaps.append(loss.min()-dispersion[i])
        item_weights = weights[observed[:,None] & flags[:,:,j]]
        records.append({
            "activity": key, "observed_positive": n_pos, "selected_positive": int(point_z[:,j].sum()),
            "tp": int(result.tp), "fp": int(result.fp), "fn": int(result.fn),
            "coverage_count": int((observed & exists).sum()),
            "candidate_coverage_pct": 100*(observed & exists).sum()/n_pos,
            "candidate_coverage_on_negative_pct": 100*exists[~observed].mean(),
            "mean_probability_pct": 100*p[:,j].mean(),
            "mean_probability_on_positive_pct": 100*p[observed,j].mean(),
            "mean_probability_on_negative_pct": 100*p[~observed,j].mean(),
            "point_precision_pct": result.precision_pct, "point_recall_pct": result.recall_pct,
            "false_positive_rate_pct": 100*point_z[~observed,j].mean(),
            "miss_without_candidate": int(not_generated.sum()),
            "miss_with_candidate": int(not_selected.sum()),
            "miss_without_candidate_pct_of_misses": 100*not_generated.sum()/n_missed if n_missed else np.nan,
            "miss_with_candidate_pct_of_misses": 100*not_selected.sum()/n_missed if n_missed else np.nan,
            "median_available_mass_on_positives_pct": (
                100*np.median(p[observed & exists,j]) if (observed & exists).any() else np.nan
            ),
            "median_individual_weight_on_positive_days_pct": (
                100*np.median(item_weights) if len(item_weights) else np.nan
            ),
            "median_best_containing_candidate_excess_joint_risk": np.median(gaps) if gaps else np.nan,
        })
    return pd.DataFrame(records), dispersion


def reference_coverage(diaries, z, t):
    cohorts = [
        ("Evaluation", z, t, None),
        *[(
            name, frame[cols("target","participation")].to_numpy(bool),
            frame[cols("target","minutes",TIME)].to_numpy(float), frame["person_id"].to_numpy()
        ) for name, frame in [
            ("All reference diaries", diaries),
            ("Persona fitting diaries", diaries.loc[diaries.persona_role.eq("persona_fit")]),
            ("Persona internal-check diaries", diaries.loc[diaries.persona_role.eq("persona_internal_check")]),
        ]],
    ]
    rows = []
    for name, flags, duration, people in cohorts:
        for j,key in enumerate(ACTIVITIES):
            positive = flags[:,j]
            outcome = duration[:,j+1]
            rows.append({
                "cohort": name, "activity": key, "person_days": len(flags),
                "observed_positive": int(positive.sum()), "participation_rate_pct": 100*positive.mean(),
                "people_with_diary_evidence": len(set(people[positive])) if people is not None else np.nan,
                "conditional_mean_min": outcome[positive].mean(),
                "conditional_sd_min": outcome[positive].std(ddof=1),
                "unconditional_mean_min": outcome.mean(),
            })
    return pd.DataFrame(rows)


def grouped_diagnostics(groups, masks, donors, diaries, count, obs_t, daily, d, dist_w, u):
    donor_group = group_attributes(donors)
    diary_group = group_attributes(diaries)
    fit = diaries.persona_role.eq("persona_fit")
    ref_rows, distances, dispersions, complexity, observed_time, stratified = [], [], [], [], [], []
    for dimension, group, mask in masks:
        if dimension == "All":
            dm = np.ones(len(diaries),dtype=bool)
            references = len(donors)
        else:
            dm = diary_group[dimension].eq(group).to_numpy(bool)
            references = (int(donor_group[dimension].eq(group).sum()) if dimension in donor_group
                          else np.nan)
        core = {"dimension": dimension, "group": group, "evaluation_person_days": int(mask.sum())}
        ref_rows.append({
            **core, "reference_individuals": references, "reference_person_days": int(dm.sum()),
            "fitting_person_days": int((dm & fit).sum()), "internal_check_person_days": int((dm & ~fit).sum()),
        })
        point = daily["Our method"].loc[mask]
        errors = {"jaccard_similarity": point.jaccard_similarity.mean(),
                  "duration_mae_min": point.duration_mae_min.mean()}
        wdist = dist_w[mask]
        ud = u[mask]
        distances.append({
            **core, **errors, "mean_gower": d[mask].mean(), "weighted_gower_mean": wdist.mean(),
            "weighted_gower_p25": np.quantile(wdist,.25), "weighted_gower_median": np.median(wdist),
            "weighted_gower_p75": np.quantile(wdist,.75),
            "gower_p25": np.quantile(d[mask],.25), "gower_median": np.median(d[mask]),
            "gower_p75": np.quantile(d[mask],.75),
        })
        dispersions.append({
            **core, **errors, "dispersion_mean": ud.mean(), "dispersion_p25": np.quantile(ud,.25),
            "dispersion_median": np.median(ud), "dispersion_p75": np.quantile(ud,.75),
        })
        dist = np.bincount(count[mask],minlength=7)
        complexity.append({
            **core, "mean_activity_count": count[mask].mean(),
            "median_activity_count": np.median(count[mask]),
            **{f"count_{i}":n for i,n in enumerate(dist)},
        })
        for i,key in enumerate(TIME):
            observed_time.append({
                **core,"component":key,"mean_observed_min":obs_t[mask,i].mean(),
                "sd_observed_min":obs_t[mask,i].std(ddof=1),
            })
        for c in range(7):
            selected = mask & (count==c)
            pairs = daily["Our method"].loc[selected]
            stratified.append({
                **core, "activity_count": c, "stratum_person_days":len(pairs),
                "jaccard_similarity":pairs.jaccard_similarity.mean(),
                "duration_mae_min":pairs.duration_mae_min.mean(),
            })

    stratum = pd.DataFrame(stratified)
    std = []
    for dim, frame in stratum.loc[stratum.dimension.ne("All")].groupby("dimension", sort=False):
        support = frame.groupby("activity_count").stratum_person_days.min()
        counts = support.index[support >= STD_MIN_CELL].tolist()
        kept = frame.loc[frame.activity_count.isin(counts)]
        pooled = kept.groupby("activity_count").stratum_person_days.sum()
        for name in groups[dim].unique():
            group = kept.loc[kept.group.eq(name)]
            result = {"dimension":dim,"group":name,"common_strata":",".join(map(str,counts)),
                      "min_days_per_group_stratum":STD_MIN_CELL}
            for metric in ("jaccard_similarity","duration_mae_min"):
                result[f"standardized_{metric}"] = (
                    np.average(group[metric], weights=group.activity_count.map(pooled)) if counts else np.nan
                )
            std.append(result)
    lookup = ["dimension","group","evaluation_person_days"]
    combined = pd.DataFrame(ref_rows).merge(pd.DataFrame(complexity)[lookup+["mean_activity_count"]],
                                            on=lookup, validate="one_to_one")
    combined = combined.merge(pd.DataFrame(distances)[lookup+["weighted_gower_mean","jaccard_similarity",
                                                              "duration_mae_min"]],
                              on=lookup, validate="one_to_one")
    combined = combined.merge(pd.DataFrame(dispersions)[lookup+["dispersion_mean"]], on=lookup,
                              validate="one_to_one")
    return {
        "population_reference_coverage":pd.DataFrame(ref_rows),
        "population_retrieval_diagnostics":pd.DataFrame(distances),
        "population_candidate_dispersion":pd.DataFrame(dispersions),
        "population_complexity_diagnostics":pd.DataFrame(complexity),
        "population_observed_time_distribution":pd.DataFrame(observed_time),
        "population_activity_count_stratified":stratum,
        "population_activity_count_standardized":pd.DataFrame(std),
        "population_joint_diagnostics":combined,
    }


def main():
    test, donors, diaries, indices, distances, weights = formal_inputs()
    preds, days, activity, z, t = read_models(test)
    flags, times, point_z, point_t, p, cache = read_candidates(
        test, donors, indices, distances, weights, preds["Our method"]
    )
    proposed_activity = activity.loc[activity.model.eq("Our method")]
    candidate, dispersion = activity_diagnostics(z, flags, times, point_z, point_t, p, weights,
                                                  proposed_activity)
    count = z.sum(axis=1)
    groups = group_attributes(test)
    masks = [("All", "All", np.ones(N,dtype=bool))]
    masks += [(dim,key,groups[dim].eq(key).to_numpy(bool)) for dim,names in GROUPS.items() for key in names]
    population = group_performance(days, masks)
    raw = [("Raw", str(i), count==i) for i in range(7)]
    display = [("Display", str(i), count==i) for i in range(5)] + [("Display", "5+", count>=5)]
    complex_metrics = group_performance(days, [*raw,*display])
    dist = complex_metrics[["dimension","group","person_days"]].drop_duplicates().assign(
        percentage_pct=lambda f: 100*f.person_days/N
    )
    pop_distribution = pd.DataFrame([
        {"dimension":dim,"group":name,"person_days":int(mask.sum()),
         "people":test.loc[mask,"person_id"].nunique(),"households":test.loc[mask,"household_id"].nunique()}
        for dim,name,mask in masks
    ])
    weighted_d = (distances*weights).sum(axis=1)
    other = grouped_diagnostics(groups, masks, donors, diaries, count, t, days, distances.mean(axis=1),
                                weighted_d, dispersion)
    correlation = pd.DataFrame({
        "weighted_gower":weighted_d, "candidate_dispersion":dispersion,
        "observed_activity_count":count,
        "jaccard_similarity":days["Our method"].jaccard_similarity.to_numpy(),
        "duration_mae_min":days["Our method"].duration_mae_min.to_numpy(),
    }).corr(method="spearman").rename_axis("variable").reset_index()
    confusion = activity.loc[activity.component.isin(ACTIVITIES),
                             ["model","component","activity","tp","fp","tn","fn",
                              "observed_positive","predicted_positive"]].copy()
    confusion = confusion.astype(dict.fromkeys(
        ["tp","fp","tn","fn","observed_positive","predicted_positive"], "int64"
    ))
    files = {
        "activity_metrics_all_models":activity, "activity_confusion_counts":confusion,
        "activity_candidate_diagnostics":candidate, "activity_reference_coverage":reference_coverage(diaries,z,t),
        "activity_complexity_distribution":dist, "activity_complexity_metrics":complex_metrics,
        "population_group_distribution":pop_distribution,"population_metrics_all_models":population,
        "diagnostic_spearman":correlation,
        **comparisons(activity,population,days), **other,
    }
    for name,frame in files.items():
        frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", na_rep="NA")
    print(f"{N:,} verified person-days, {len(MODEL_DIRS)} models, {N*M:,} cached candidates, {len(files)} CSVs.")
    print(f"Cache checked read-only: {cache}")


if __name__ == "__main__":
    main()
