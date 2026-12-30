"""Paired household-cluster bootstrap for formal individual prediction metrics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent
MODELS={
    "Our method": DATA/"GLM正式实验_Gower_4383"/"实验结果"/"个人日预测.csv",
    "MDCEV": DATA/"MDCEV正式实验_1147训练_4383测试"/"实验结果"/"个人日预测.csv",
    "KNN": DATA/"KNN正式实验_1147参考_4383测试"/"实验结果"/"个人日预测.csv",
    "MLP": DATA/"MLP正式实验_1147训练_4383测试"/"实验结果"/"个人日预测.csv",
    "CVAE": DATA/"CVAE正式实验_1147训练_4383测试"/"实验结果"/"个人日预测.csv",
}
BASELINES=["MDCEV","KNN","MLP","CVAE"]
SEED=20261229
B=5000
KEYS=["day_id"]

def read_model(name,path):
    df=pd.read_csv(path,encoding="utf-8-sig",dtype={"day_id":str,"person_id":str,"household_id":str})
    required={"day_id","person_id","household_id","activity_set_jaccard","time_mae_minutes"}
    miss=required-set(df.columns)
    if miss: raise ValueError(f"{name} missing {sorted(miss)}")
    return df[["day_id","person_id","household_id","activity_set_jaccard","time_mae_minutes"]].rename(columns={"activity_set_jaccard":f"{name}__jaccard","time_mae_minutes":f"{name}__duration_mae"})

def main():
    merged=None
    paths=[]
    for name,path in MODELS.items():
        if not path.exists(): raise FileNotFoundError(path)
        d=read_model(name,path)
        paths.append((name,str(path)))
        if merged is None: merged=d
        else:
            ids=d[["day_id","person_id","household_id"]]
            if not ids.equals(merged[["day_id","person_id","household_id"]]):
                d=d.drop(columns=["person_id","household_id"])
                merged=merged.merge(d,on="day_id",how="outer",validate="one_to_one")
            else: merged=pd.concat([merged,d.drop(columns=["day_id","person_id","household_id"])],axis=1)
    merged=merged.sort_values("day_id",kind="stable").reset_index(drop=True)
    if len(merged)!=4383 or merged.day_id.nunique()!=4383:
        raise ValueError(f"Expected 4,383 unique evaluation person-days, got {len(merged)}")
    # Check identifiers and all metrics are complete.
    for c in merged.columns:
        if c.endswith("__jaccard") or c.endswith("__duration_mae"):
            if merged[c].isna().any(): raise ValueError(f"Missing values in {c}")
    if merged.household_id.nunique()!=1965 or merged.person_id.nunique()!=2938:
        raise ValueError(f"Unexpected counts households={merged.household_id.nunique()} persons={merged.person_id.nunique()}")
    merged.to_csv(ROOT/"data"/"aligned_person_day_metrics.csv",index=False,encoding="utf-8-sig",float_format="%.12g")
    overall=[]
    for name in MODELS:
        overall.append({"model":name,"person_days":len(merged),"households":int(merged.household_id.nunique()),"individuals":int(merged.person_id.nunique()),"jaccard_similarity":merged[f"{name}__jaccard"].mean(),"duration_mae_minutes":merged[f"{name}__duration_mae"].mean()})
    overall_df=pd.DataFrame(overall)
    overall_df.to_csv(ROOT/"results"/"original_metrics_check.csv",index=False,encoding="utf-8-sig",float_format="%.12g")
    hh=merged.groupby("household_id",sort=True)
    hh_n=hh.size().to_numpy(np.int64)
    hh_sums={}
    for name in MODELS:
        hh_sums[(name,"jaccard")]=hh[f"{name}__jaccard"].sum().to_numpy(float)
        hh_sums[(name,"duration")]=hh[f"{name}__duration_mae"].sum().to_numpy(float)
    rng=np.random.default_rng(SEED)
    rows=[]
    H=len(hh_n)
    for b in range(1,B+1):
        idx=rng.integers(0,H,size=H)
        n=float(hh_n[idx].sum())
        vals={}
        for name in MODELS:
            vals[(name,"jaccard")]=hh_sums[(name,"jaccard")][idx].sum()/n
            vals[(name,"duration")]=hh_sums[(name,"duration")][idx].sum()/n
        row={"replication":b,"person_days":int(n)}
        for baseline in BASELINES:
            row[f"delta_jaccard_vs_{baseline}"]=vals[("Our method","jaccard")]-vals[(baseline,"jaccard")]
            row[f"delta_duration_vs_{baseline}"]=vals[("Our method","duration")]-vals[(baseline,"duration")]
        rows.append(row)
    boot=pd.DataFrame(rows)
    boot.to_csv(ROOT/"results"/"bootstrap_replications.csv",index=False,encoding="utf-8-sig",float_format="%.12g")
    check=overall_df.set_index("model")
    out=[]
    for baseline in BASELINES:
        for metric,label in [("jaccard_similarity","Jaccard similarity"),("duration_mae_minutes","Duration MAE")]:
            col=f"delta_{'jaccard' if metric=='jaccard_similarity' else 'duration'}_vs_{baseline}"
            q=np.quantile(boot[col].to_numpy(float),[.025,.975])
            out.append({"baseline":baseline,"metric":label,"our_method_value":check.loc["Our method",metric],"baseline_value":check.loc[baseline,metric],"observed_difference":check.loc["Our method",metric]-check.loc[baseline,metric],"ci_lower":q[0],"ci_upper":q[1],"confidence_level":0.95,"bootstrap_replications":B})
    ci=pd.DataFrame(out)
    ci.to_csv(ROOT/"results"/"bootstrap_confidence_intervals.csv",index=False,encoding="utf-8-sig",float_format="%.12g")
    settings={"resampling_unit":"household","replications":B,"sampling":"with replacement","confidence_level":0.95,"ci_method":"percentile","random_seed":SEED,"person_days":len(merged),"households":int(merged.household_id.nunique()),"individuals":int(merged.person_id.nunique()),"model_files":paths}
    (ROOT/"results"/"bootstrap_settings.json").write_text(json.dumps(settings,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (ROOT/"bootstrap_report.txt").write_text("\n".join(["Paired household-level bootstrap completed",json.dumps(settings,ensure_ascii=False),"",overall_df.to_string(index=False),"",ci.to_string(index=False)])+"\n",encoding="utf-8")
    print(json.dumps({"status":"completed","person_days":len(merged),"households":int(merged.household_id.nunique()),"individuals":int(merged.person_id.nunique()),"metrics":overall,"intervals":out},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
