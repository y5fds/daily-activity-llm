"""Audit the frozen PSRC predictions and calculate population heterogeneity offline."""

import argparse
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent.parent.parent
PAPER = PROJECT / "主体文章" / "PSRC2025_Overleaf_Git" / "main.tex"
sys.dont_write_bytecode = True
sys.path.insert(0, str(OUT.parent / "predictive_heterogeneity_analysis"))
import analyze_predictive_heterogeneity as audit

MODELS = list(audit.MODEL_DIRS)
OURS = "Our method"
KNN = "KNN"
METRICS = {
    "hit_rate_pct": 1, "jaccard_similarity": 1, "brier_score": -1,
    "duration_mae_min": -1, "travel_mae_min": -1,
}
KEY = ["attribute", "group"]
GROUPS = {
    "Age": ["18–34", "35–54", "55 or older"],
    "Gender": ["Male", "Female"],
    "Employment status": audit.GROUPS["Employment status"],
    "Education level": ["Below bachelor's degree", "Bachelor's degree", "Graduate degree"],
    "Driving ability": ["Yes", "No"],
    "Annual household income": ["Under $50,000", "$50,000–99,999", "$100,000–199,999", "$200,000 or more"],
    "Number of children": ["0", "1", "2", "3 or more"],
    "Household vehicle ownership": ["0", "1", "2", "3 or more"],
    "Household size": ["1", "2", "3", "4", "5 or more"],
    "Day of week": ["Weekday", "Weekend"],
}
INCOME = [
    ["Under $10,000", "$10,000-$24,999", "Under $25,000", "$25,000-$34,999",
     "$35,000-$49,999", "$25,000-$49,999"],
    ["$50,000-$74,999", "$75,000-$99,999"],
    ["$100,000-$149,999", "$150,000-$199,999", "$100,000-$199,999"],
    ["$200,000-$249,999", "$250,000 or more", "$200,000 or more"],
]
EDUCATION = [
    ["Less than high school", "High school graduate", "Some college",
     "Vocational/technical training", "Associates degree"],
    ["Bachelor degree"],
    ["Graduate/post-graduate degree"],
]
BOOTSTRAPS = 2000
SEED = 20261211
MIN_HOUSEHOLDS = 20
EXPLORATORY_HOUSEHOLDS = 50
MIN_COMPLEXITY_CELL = 20


def mapped(series, attribute, raw_groups):
    mapping = {value: label for label, raw in zip(GROUPS[attribute], raw_groups) for value in raw}
    result = series.map(mapping)
    audit.require(not result.isna().any(), f"Unmapped values for {attribute}.")
    return result


def group_attributes(frame):
    labels = audit.group_attributes(frame)
    labels = labels.rename(columns={"Day type": "Day of week"})
    labels["Education level"] = mapped(frame.education, "Education level", EDUCATION)
    labels["Annual household income"] = mapped(frame.household_income_category, "Annual household income", INCOME)
    labels["Driving ability"] = frame.can_drive
    for attribute, column, lower, cap in (
        ("Number of children", "household_children", 0, 3),
        ("Household vehicle ownership", "household_vehicle_count", 0, 3),
        ("Household size", "household_size", 1, 5),
    ):
        value = pd.to_numeric(frame[column], errors="raise")
        audit.require(value.ge(lower).all() and value.mod(1).eq(0).all(), attribute)
        labels[attribute] = value.clip(upper=cap).astype(int).astype(str).replace({str(cap): GROUPS[attribute][-1]})
    for attribute in labels:
        allowed = GROUPS[attribute] + (["Nonbinary or other"] if attribute == "Gender" else [])
        audit.require(labels[attribute].isin(allowed).all(), f"Invalid group for {attribute}.")
    return labels


def verify_dates(test, predictions):
    key = ["person_id", "household_id", "date"]
    audit.require(test.index.is_unique and not test.duplicated(key).any(), "Duplicate person-day key.")
    date = pd.to_datetime(test.date, format="%Y-%m-%d", errors="raise")
    audit.require(date.dt.day_name().equals(test.day_of_week), "Diary dates and weekday labels differ.")
    audit.require(test.groupby("person_id").household_id.nunique().eq(1).all(), "A person maps to multiple households.")
    for name, frame in predictions.items():
        if "date" in frame:
            audit.require(frame.date.astype(str).equals(test.date.astype(str)), f"{name}: diary dates differ.")
        if "day_of_week" in frame:
            audit.require(frame.day_of_week.equals(test.day_of_week), f"{name}: weekday differs.")


def compare_table_4(overall, manuscript):
    body = manuscript.read_text(encoding="utf-8").split(r"\label{tab:individual_performance}", 1)[1]
    source = body.split(r"\end{tabular*}", 1)[0]
    numbers = re.findall(r"(?m)^& (?:\\textbf\{)?(\d+\.\d+)", source)
    precision = (2, 4, 4, 2, 2)
    computed = [[f"{overall.loc[model, key]:.{decimals}f}" for key, decimals in zip(METRICS, precision)] for model in MODELS]
    audit.require(numbers[5:] == [value for row in computed for value in row], "Recomputed metrics do not match Table 4.")
    return overall.reset_index(names="model")


def improvements(performance):
    best, knn = [], []
    for (attribute, group), group_scores in performance.groupby(KEY, sort=False):
        scores = group_scores.set_index("model")
        for metric, direction in METRICS.items():
            values = scores[metric]
            baseline = values.drop(OURS)
            preferred = baseline.max() if direction == 1 else baseline.min()
            ties = np.isclose(baseline.to_numpy(), preferred, atol=1e-12, rtol=0)
            baseline_names = " / ".join(baseline.index[ties])
            ours = values[OURS]
            rank_delta = direction * (values - ours)
            rank = 1 + int(rank_delta.gt(1e-12).sum())
            row = dict(attribute=attribute, group=group, metric=metric, person_days=int(scores.person_days.iloc[0]),
                       our_value=ours, our_rank=rank)
            for records, name, target in ((best, baseline_names, preferred), (knn, KNN, baseline[KNN])):
                gain = direction * (ours - target)
                records.append({**row, "baseline": name, "baseline_value": target, "absolute_improvement": gain,
                                "relative_improvement_pct": 100 * gain / abs(target) if target != 0 else np.nan})
    return pd.DataFrame(best), pd.DataFrame(knn)


def bootstrap_groups(test, masks, daily):
    rng = np.random.default_rng(SEED)
    records = []
    for attribute, group, mask in masks:
        cols = ["jaccard_similarity", "duration_mae_min"]
        paired = daily[OURS].loc[mask, cols].rename(columns=dict(zip(cols, ["our_j", "our_mae"])))
        paired = paired.join(daily[KNN].loc[mask, cols].rename(columns=dict(zip(cols, ["knn_j", "knn_mae"]))))
        paired["household"] = test.loc[mask, "household_id"]
        totals = paired.groupby("household", sort=True).agg(**{col: (col, "sum") for col in paired.columns[:4]},
                                                          person_days=("our_j", "size"))
        households = len(totals)
        j = (paired.our_j - paired.knn_j).mean()
        em = (paired.knn_mae - paired.our_mae).mean()
        reduction = 100 * em / paired.knn_mae.mean()
        intervals = np.full((2, 3), np.nan)
        repetitions = 0
        if households >= MIN_HOUSEHOLDS:
            counts = rng.multinomial(households, np.full(households, 1 / households), size=BOOTSTRAPS)
            draws = counts @ totals.to_numpy(dtype=float)
            error_gain = draws[:, 3] - draws[:, 1]
            bootstrap = np.column_stack(((draws[:, 0] - draws[:, 2])/draws[:, 4], error_gain/draws[:, 4],
                                        100*error_gain/draws[:, 3]))
            intervals = np.quantile(bootstrap, [.025, .975], axis=0)
            repetitions = BOOTSTRAPS
        status = ("CI omitted: fewer than 20 households" if repetitions == 0 else
                  "Exploratory: fewer than 50 households" if households < EXPLORATORY_HOUSEHOLDS else "Computed")
        records.append(dict(attribute=attribute, group=group, person_days=len(paired), households=households,
                            seed=SEED, repetitions=repetitions, status=status,
                            jaccard_gain=j, jaccard_ci_low=intervals[0, 0], jaccard_ci_high=intervals[1, 0],
                            duration_gain_min=em, duration_gain_ci_low=intervals[0, 1], duration_gain_ci_high=intervals[1, 1],
                            duration_reduction_pct=reduction, duration_reduction_ci_low=intervals[0, 2],
                            duration_reduction_ci_high=intervals[1, 2]))
    return pd.DataFrame(records)


def complexity_standardization(masks, count, daily):
    rows = []
    for attribute, group, mask in masks:
        for level in range(7):
            cell = mask & (count == level)
            record = dict(attribute=attribute, group=group, activity_count=level, person_days=int(cell.sum()))
            for model in (OURS, KNN):
                values = daily[model].loc[cell, ["jaccard_similarity", "duration_mae_min"]].mean()
                suffix = "our" if model == OURS else "knn"
                record[f"{suffix}_jaccard"] = values.jaccard_similarity
                record[f"{suffix}_mae_min"] = values.duration_mae_min
            rows.append(record)

    strata = pd.DataFrame(rows)
    standardized = []
    for attribute, tab in strata.groupby("attribute", sort=False):
        if attribute == "Overall":
            continue
        support = tab.groupby("activity_count").person_days.min()
        levels = support.index[support >= MIN_COMPLEXITY_CELL]
        kept = tab[tab.activity_count.isin(levels)]
        pooled = kept.groupby("activity_count").person_days.sum()
        for group, sub in tab.groupby("group", sort=False):
            matched = sub[sub.activity_count.isin(levels)]
            record = dict(attribute=attribute, group=group, common_strata=", ".join(map(str, levels)),
                          person_days_in_common_strata=int(matched.person_days.sum()),
                          share_in_common_strata_pct=100 * matched.person_days.sum()/sub.person_days.sum())
            for name in ("our_jaccard", "knn_jaccard", "our_mae_min", "knn_mae_min"):
                record[f"standardized_{name}"] = np.average(matched[name], weights=matched.activity_count.map(pooled)) if len(matched) else np.nan
            standardized.append(record)
    return strata, pd.DataFrame(standardized)


def workbook(tables):
    # Artifact Tool is unavailable in this Windows environment. Export the calculated values as typed cells.
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.table import Table, TableStyleInfo

    wb = Workbook()
    wb.remove(wb.active)
    for index, (title, (frame, note)) in enumerate(tables.items(), 1):
        ws = wb.create_sheet(title)
        last = get_column_letter(len(frame.columns))
        ws.merge_cells(f"A1:{last}1")
        ws["A1"] = title
        ws["A1"].font = Font(name="Calibri", size=16, bold=True, color="FFFFFF")
        ws["A1"].fill = PatternFill("solid", fgColor="24476A")
        ws.row_dimensions[1].height = 28
        ws.merge_cells(f"A2:{last}2")
        ws["A2"] = note
        ws["A2"].font = Font(name="Calibri", color="385571", italic=True, size=10)
        ws["A2"].alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[2].height = 29
        ws.append(list(frame.columns))
        # Row 3 is reserved for white space above the column labels.
        ws.insert_rows(3)
        ws.row_dimensions[4].height = 30
        for row in frame.itertuples(index=False, name=None):
            ws.append([None if pd.isna(value) else value for value in row])
        for i, col in enumerate(frame.columns, 1):
            heading = ws.cell(4, i)
            heading.fill = PatternFill("solid", fgColor="335B7B")
            heading.font = Font(name="Calibri", bold=True, color="FFFFFF")
            heading.alignment = Alignment(wrap_text=True, vertical="center")
            width = max(15, min(33, len(col)*.66+5))
            if frame[col].dtype == object:
                width = max(width, min(43, frame[col].fillna("").str.len().max()+3))
            ws.column_dimensions[get_column_letter(i)].width = width
            for cell in list(ws.columns)[i-1][4:]:
                if isinstance(cell.value, (float, int)) and not isinstance(cell.value, bool):
                    if pd.api.types.is_integer_dtype(frame[col]):
                        cell.number_format = "#,##0"
                    elif "jaccard" in col or "gower" in col or "spearman" in col or "dispersion" in col or "brier" in col:
                        cell.number_format = "0.0000"
                    elif col.endswith("_pct"):
                        cell.number_format = '0.00"%"'
                    else:
                        cell.number_format = "0.0000"
        ws.freeze_panes = "C5" if "group" in frame else "B5"
        ws.sheet_view.showGridLines = False
        ws.sheet_view.zoomScale = 85 if len(frame.columns) > 10 else 95
        tbl = Table(displayName=f"Results{index}", ref=f"A4:{last}{len(frame)+4}")
        tbl.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
        ws.add_table(tbl)
        if title == "Model performance":
            for _, sub in frame.groupby(KEY, sort=False):
                for metric, direction in METRICS.items():
                    value = (direction*sub[metric]).max()
                    for idx in sub.index[np.isclose(direction*sub[metric], value, atol=1e-12, rtol=0)]:
                        ws.cell(idx+5, 1+frame.columns.get_loc(metric)).font = Font(name="Calibri", color="163A60", bold=True)
    destination = OUT / "population_heterogeneity_results.xlsx"
    wb.save(destination)
    verified = load_workbook(destination, read_only=True, data_only=True)
    assert verified.sheetnames == list(tables)
    for title, (frame, _) in tables.items():
        ws = verified[title]
        assert ws.max_row == len(frame)+4 and ws.max_column == len(frame.columns)
        for cells, source in zip(ws.iter_rows(min_row=5, values_only=True), frame.itertuples(index=False, name=None)):
            for cell, value in zip(cells, source):
                if pd.isna(value) or value == "":
                    assert cell is None
                elif isinstance(value, (float, np.floating)):
                    assert np.isclose(cell, value, rtol=1e-14, atol=1e-15)
                else:
                    assert cell == value
    verified.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", type=Path, default=PAPER)
    args = parser.parse_args()
    test, donors, diaries, indices, distances, weights = audit.formal_inputs()
    predictions, legacy_daily, _, z, _ = audit.read_models(test)
    verify_dates(test, predictions)
    daily = {name: frame[list(METRICS)].copy() for name, frame in legacy_daily.items()}
    audit.require(all(np.isfinite(values.to_numpy()).all() for values in daily.values()), "An evaluation metric is missing.")
    overall = pd.DataFrame({name: frame.mean() for name, frame in daily.items()}).T
    full = compare_table_4(overall, args.manuscript)
    audit.require(weights.shape == (audit.N, audit.M) and np.isfinite(weights).all() and (weights > 0).all()
                  and np.allclose(weights.sum(1), 1, atol=1e-12, rtol=0), "Candidate weights are invalid.")
    flags, times, point_z, point_t, _, cache = audit.read_candidates(test, donors, indices, distances, weights, predictions[OURS])
    losses = audit.joint_loss(point_z[:, None, :], point_t[:, None, :], flags, times)
    dispersion = np.einsum("ij,ij->i", weights, losses)
    weighted_gower = np.einsum("ij,ij->i", weights, distances)
    obs_count, pred_count = z.sum(1), point_z.sum(1)
    our_mae = daily[OURS].duration_mae_min.to_numpy()
    rho = lambda a, b: float(spearmanr(a, b).statistic) if np.unique(a).size > 1 and np.unique(b).size > 1 else np.nan
    labels = group_attributes(test)
    donor_labels = group_attributes(donors)
    diary_labels = group_attributes(diaries)
    fit = diaries.persona_role.eq("persona_fit")
    n = len(test)
    assert labels.Gender.value_counts().to_dict() == {"Female": 2297, "Male": 2011, "Nonbinary or other": 75}
    masks = [(attribute, group, labels[attribute].eq(group).to_numpy(bool))
             for attribute, groups in GROUPS.items() for group in groups]
    assert len(masks) == 33 and all(mask.any() for _, _, mask in masks)
    sample, performance, diagnostics = [], [], []
    for attribute, group, mask in masks:
        targets = test.loc[mask]
        days = int(mask.sum())
        group_key = dict(attribute=attribute, group=group, person_days=days)
        sample.append({**group_key, "individuals": targets.person_id.nunique(), "households": targets.household_id.nunique(),
                       "evaluation_share_pct": 100 * days / n})
        for name, metrics in daily.items():
            performance.append({**group_key, "model": name, **metrics.loc[mask].mean().to_dict()})
        dmask = diary_labels[attribute].eq(group)
        ref = diaries.loc[dmask] if attribute == "Day of week" else donors.loc[donor_labels[attribute].eq(group)]
        if attribute == "Day of week":
            eligible_ids = set(diaries.loc[dmask & fit, "person_id"])
            matched = np.isin(donors.person_id.to_numpy()[indices[mask]], list(eligible_ids))
        else:
            matched = donor_labels[attribute].eq(group).to_numpy()[indices[mask]]
        matched_weight = weights[mask][matched].sum()/days
        lo, median, hi = np.quantile(dispersion[mask], [.25,.50,.75])
        diagnostics.append({**group_key, "observed_activity_count_mean": obs_count[mask].mean(),
                            "predicted_activity_count_mean": pred_count[mask].mean(),
                            "reference_individuals": ref.person_id.nunique(),
                            "reference_households": ref.household_id.nunique(),
                            "reference_person_days": int(dmask.sum()), "fitting_person_days": int((dmask & fit).sum()),
                            "reference_group_coverage_ratio": ((dmask & fit).sum()/947)/(days/n),
                            "matching_reference_weight_pct": 100*matched_weight,
                            "weighted_gower_mean": weighted_gower[mask].mean(),
                            "dispersion_mean": dispersion[mask].mean(),
                            "dispersion_median": median, "dispersion_p25": lo, "dispersion_p75": hi,
                            "dispersion_mae_spearman": rho(dispersion[mask], our_mae[mask]),
                            "gower_mae_spearman": rho(weighted_gower[mask], our_mae[mask]),
                            "activity_count_mae_spearman": rho(obs_count[mask], our_mae[mask]),
                            "our_duration_mae_min": our_mae[mask].mean()})
    sample = pd.DataFrame(sample)
    performance = pd.DataFrame(performance)
    diagnostics = pd.DataFrame(diagnostics)
    assert len(sample) == 33 and len(performance) == 165 and performance[list(METRICS)].count().sum() == 825
    for attribute, values in performance.groupby("attribute", sort=False):
        covered = 4308 if attribute == "Gender" else n
        for model, scored in values.groupby("model", sort=False):
            assert scored.person_days.sum() == covered
            included = labels.Gender.ne("Nonbinary or other") if attribute == "Gender" else np.ones(n, dtype=bool)
            assert np.allclose(np.average(scored[list(METRICS)], axis=0, weights=scored.person_days),
                               daily[model].loc[included].mean(), atol=1e-10, rtol=0)
    for attribute, rows in diagnostics.groupby("attribute", sort=False):
        if attribute not in ("Gender", "Day of week"):
            assert rows.reference_individuals.sum() == 200
        if attribute != "Gender":
            assert rows.reference_person_days.sum() == 1147 and rows.fitting_person_days.sum() == 947

    best, knn = improvements(performance)
    contributions = knn.loc[knn.metric.eq("duration_mae_min"), KEY+["person_days","our_value","baseline_value","absolute_improvement"]].copy()
    contributions = contributions.rename(columns={"our_value":"our_mae_min", "baseline_value":"knn_mae_min",
                                                   "absolute_improvement":"subgroup_mae_gain_min"})
    contributions["evaluation_share_pct"] = 100 * contributions.person_days/n
    contributions["overall_mae_contribution_min"] = contributions.person_days/n * contributions.subgroup_mae_gain_min
    overall_gain = overall.loc[KNN, "duration_mae_min"] - overall.loc[OURS, "duration_mae_min"]
    complete = contributions[contributions.attribute.ne("Gender")].groupby("attribute").overall_mae_contribution_min.sum()
    assert np.allclose(complete, overall_gain, atol=1e-10, rtol=0)

    all_masks = [("Overall", "All person-days", np.ones(n, dtype=bool)), *masks]
    boot = bootstrap_groups(test, all_masks, daily)
    strata, standardized = complexity_standardization(all_masks, obs_count, daily)
    diag_inputs = {"Weighted Gower distance": weighted_gower, "Candidate dispersion": dispersion, "Observed activity count": obs_count}
    correlations = pd.DataFrame([{"diagnostic": key, "spearman_with_duration_mae": rho(values, our_mae)}
                                 for key, values in diag_inputs.items()])
    binned = []
    for diagnostic, values in diag_inputs.items():
        if diagnostic == "Observed activity count":
            bins = np.minimum(values, 5)
        else:
            bins = pd.qcut(values, 5, labels=False)
        for i in np.unique(bins):
            active = bins == i
            binned.append(dict(diagnostic=diagnostic, bin=int(i), person_days=int(active.sum()), predictor_mean=values[active].mean(),
                               predictor_min=values[active].min(), predictor_max=values[active].max(),
                               mae_mean_min=our_mae[active].mean(), mae_median_min=np.median(our_mae[active]),
                               mae_p25_min=np.quantile(our_mae[active],.25), mae_p75_min=np.quantile(our_mae[active],.75)))
    binned = pd.DataFrame(binned)

    best_all = best.assign(comparison="Strongest baseline")
    knn_all = knn.assign(comparison="Fixed KNN")
    both = pd.concat([best_all, knn_all], ignore_index=True)
    tables = {
        "subgroup_sample_statistics": sample, "subgroup_performance_all_models": performance,
        "subgroup_relative_improvement": both,
        "subgroup_improvement_contributions": contributions, "subgroup_candidate_diagnostics": diagnostics,
        "subgroup_bootstrap_results": boot[boot.attribute.ne("Overall")],
        "overall_model_validation": full, "overall_bootstrap_results": boot[boot.attribute.eq("Overall")],
        "diagnostic_overall_correlations": correlations, "diagnostic_binned_relationships": binned,
        "activity_complexity_strata": strata, "activity_complexity_standardized": standardized,
    }
    for name, frame in tables.items():
        frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", na_rep="")
    workbook({
        "Sample statistics": (sample, "Shares use all 4,383 evaluation person-days. Male and female cover 4,308 days. Dates and households can recur across groups."),
        "Model performance": (performance, "Five models on identical days. All estimates use equal person-day weights. The best model per metric within a subgroup is bold."),
        "Best baseline comparison": (best, "Positive gains favor Our method. Relative gain divides the oriented absolute gain by the absolute baseline value. Rank uses five models."),
        "KNN comparison": (knn, "Positive gains favor Our method. Differences use each metric's original units. Hit rate differences are percentage points."),
        "Improvement contributions": (contributions, "Contribution = subgroup gain multiplied by the fraction of all 4,383 days. Sum within one complete attribute at a time."),
        "Candidate diagnostics": (diagnostics, "Weekday and weekend reference counts are diarists and households with diaries on those day types. Rank correlations are descriptive."),
        "Bootstrap results": (boot, "Paired household percentile 95% intervals, 2,000 resamples. Positive values favor Our method. Fixed predictions. No multiplicity adjustment."),
        "Overall validation": (full, "Full-precision metrics for the aligned 4,383 days. All values reproduced Table 4 at its displayed precision."),
        "Activity complexity": (standardized, "Direct standardization on observed activity count. Shared strata have at least 20 person-days per category. Applies only to common support."),
    })
    print(f"Reproduced Table 4. {n:,} days, {test.person_id.nunique():,} people, {test.household_id.nunique():,} households.")
    print(f"Checked {flags.shape[0]*flags.shape[1]:,} cached candidates, maximum weight-sum residual {np.max(np.abs(weights.sum(1)-1)):.3g}.")
    print(f"33 subgroups, 165 model rows, 825 metrics. Overall gain vs KNN {overall_gain:.9f} min.")
    print(correlations.to_string(index=False))
    print(diagnostics.loc[diagnostics.group.eq("Self-employed"), ["dispersion_mean"]].to_string(index=False))
    print(f"Read-only cache: {cache}")


if __name__ == "__main__":
    main()

