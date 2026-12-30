"""PSRC 数值画像、聚类和无语言模型的加权预测。"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.preprocessing import OneHotEncoder
import torch
from torch import nn
from torch.nn import functional as F


ACT = ["home", "work_study", "maintenance", "dining", "leisure", "escort", "other"]
SLICE = ACT[1:]
TIME = ACT + ["travel"]
PART_COLS = [f"target_{a}_participation" for a in SLICE]
TIME_COLS = [f"target_{a}_minutes" for a in TIME]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CONTEXT = ["工作日", "周末"]
NUMERIC = ["age_years", "household_children", "household_vehicle_count", "household_size"]
IDS = ["day_id", "person_id", "household_id"]
NPART, NTIME = len(SLICE), len(TIME)
BUDGET = 1440.0


def write_json(path, x):
    Path(path).write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, df):
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    return pd.read_csv(path, dtype={c: str for c in IDS}, encoding="utf-8-sig", keep_default_na=False)


def day_index(df):
    values = pd.Categorical(df["day_of_week"].astype(str).str.strip().str.title(), categories=DAYS).codes
    if (values < 0).any():
        raise ValueError(f"无法识别星期值：{df['day_of_week'].unique()}")
    return values.astype(int)


def context_index(df):
    return (day_index(df) >= 5).astype(int)


def target(df):
    return np.column_stack([df[PART_COLS].to_numpy(float), df[TIME_COLS].to_numpy(float) / BUDGET])


def load_inputs(path):
    schema = json.loads((path / "feature_sets.json").read_text(encoding="utf-8-sig"))
    fields = schema["static_persona_inputs"]
    assert len(fields) == 9 and schema["prediction_inputs"] == fields + ["day_of_week"]
    assert not schema["travel_cost_inputs"] and schema["time_budget_minutes"] == BUDGET
    assert set(schema["target_columns"]) == set(PART_COLS + TIME_COLS + ["target_home_participation"])
    main = read_csv(path / "person_day_model.csv")
    donors = read_csv(path / "recommended_donors.csv").sort_values("person_id").reset_index(drop=True)
    diary = read_csv(path / "donor_days.csv")
    learn = read_csv(path / "alignment_training_days.csv")
    assert main["day_id"].is_unique and donors["person_id"].is_unique and len(donors) == 200
    idx = main.set_index("day_id")
    for frame in (diary, learn):
        assert frame["day_id"].is_unique
        for c in main.columns.difference(["day_id"]):
            pd.testing.assert_series_equal(
                frame[c].reset_index(drop=True), idx.loc[frame["day_id"], c].reset_index(drop=True)
            )
    train = main[main["split"] == "train"]
    val = main[main["split"] == "validation"].reset_index(drop=True)
    if val.empty:
        val = main[main["split"] == "val"].reset_index(drop=True)
    test = main[main["split"] == "test"].reset_index(drop=True)
    fit = diary[diary["persona_role"] == "persona_fit"].sort_values(["person_id", "day_id"]).reset_index(drop=True)
    check = diary[diary["persona_role"] == "persona_internal_check"].sort_values("person_id").reset_index(drop=True)
    assert (len(main), len(train), len(val), len(test), len(fit), len(check), len(learn)) == (6103, 4291, 809, 1003, 947, 200, 2755)
    assert len(fit) + len(check) == len(diary)
    assert diary["is_observed_only"].eq(1).all() and diary["meta_activity_purpose_review"].eq(0).all()
    assert diary["split"].eq("train").all() and learn["split"].eq("train").all()
    assert learn["persona_role"].eq("alignment_training").all()
    assert fit.groupby("person_id").size().min() >= 3 and check["person_id"].is_unique
    assert set(fit["person_id"]) == set(check["person_id"]) == set(donors["person_id"])
    p_index = donors.set_index("person_id")
    for c in ["household_id"] + fields:
        pd.testing.assert_series_equal(
            diary[c].reset_index(drop=True), p_index.loc[diary["person_id"], c].reset_index(drop=True)
        )
    assert set(learn["day_id"]) == set(train.loc[~train["household_id"].isin(donors["household_id"]), "day_id"])
    subsets = [set(t["household_id"]) for t in (diary, learn, val, test)]
    assert all(not a.intersection(b) for i, a in enumerate(subsets) for b in subsets[i + 1:])
    pooled_train = pd.concat([fit, learn], ignore_index=True)
    assert pooled_train["day_id"].is_unique and not set(check["day_id"]).intersection(pooled_train["day_id"])
    for frame in (pooled_train, val, test, check):
        y = target(frame)
        assert np.isfinite(y).all() and (y[:, NPART:] >= 0).all()
        assert np.isin(y[:, :NPART], [0, 1]).all() and frame["target_home_participation"].eq(1).all()
        assert np.max(abs(y[:, NPART:].sum(1) - 1)) < 1e-8
        assert np.all(y[:, NPART + 1:NPART + 7][y[:, :NPART] == 0] == 0)
        assert (frame[fields + ["day_of_week"]].astype(str) != "").all().all()
        day_index(frame)
    return fields, donors, fit, check, learn, pooled_train, val, test


class AttributeEncoder:
    """九项静态属性的数值缩放和类别编码，适用于距离、嵌入和树模型。"""

    def __init__(self, fields):
        self.fields = list(fields)
        self.num = [c for c in fields if c in NUMERIC]
        self.cat = [c for c in fields if c not in NUMERIC]

    def fit(self, df):
        x = df[self.num].to_numpy(float)
        self.low = x.min(0)
        self.span = np.where(x.max(0) > self.low, x.max(0) - self.low, 1)
        self.onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df[self.cat].astype(str))
        return self

    def numeric(self, df):
        return ((df[self.num].to_numpy(float) - self.low) / self.span).clip(0, 1)

    def static(self, df):
        return np.column_stack([self.numeric(df), self.onehot.transform(df[self.cat].astype(str))])

    def direct(self, df):
        return np.column_stack([self.static(df), np.eye(7)[day_index(df)]])

    def gower(self, a, b):
        x, z = self.numeric(a), self.numeric(b)
        distance = np.abs(x[:, None, :] - z[None, :, :]).sum(2)
        for col in self.cat:
            distance += np.not_equal.outer(a[col].astype(str).to_numpy(), b[col].astype(str).to_numpy())
        return distance / len(self.fields)


def persona_distributions(donors, fit, settings):
    """每个数值画像保存工作日和周末的整日经验分布。"""
    ids = donors["person_id"].tolist()
    positions = {p: i for i, p in enumerate(ids)}
    donor_ix = fit["person_id"].map(positions).to_numpy(int)
    context = context_index(fit)
    n = len(ids)
    indicator = np.eye(n)[donor_ix].T
    counts = indicator.sum(1)
    all_day = indicator / counts[:, None]
    conditional_mask = np.stack([indicator * (context == c) for c in range(2)], axis=1)
    contextual_counts = conditional_mask.sum(2)
    context_global = np.stack([
        (conditional_mask[:, c] / contextual_counts[:, c, None].clip(1)).sum(0)
        for c in range(2)
    ])
    context_global /= context_global.sum(1, keepdims=True)
    pseudo = settings["profile_context_pseudo_days"]
    prop = settings["profile_context_fallback_own_weight"]
    backoff = prop * all_day[:, None, :] + (1 - prop) * context_global[None, :, :]
    profile = (conditional_mask + pseudo * backoff) / (contextual_counts[:, :, None] + pseudo)
    assert np.allclose(profile.sum(2), 1) and (profile >= 0).all()
    return all_day, profile, context_global, contextual_counts


def build_personas(donors, fit, settings):
    all_day, profile, global_profile, counts = persona_distributions(donors, fit, settings)
    y = target(fit)
    overall = all_day @ y
    moments = profile @ y
    difference = moments[:, 1] - moments[:, 0]
    sd = np.sqrt(np.maximum(all_day @ (y[:, NPART:] ** 2) - overall[:, NPART:] ** 2, 0))
    parts = [
        overall[:, :NPART], overall[:, NPART:], difference[:, :NPART], difference[:, NPART:], sd
    ]
    block_weights = settings["profile_feature_block_weights"]
    cluster_x = np.column_stack([
        np.sqrt(w / b.shape[1]) * (b - b.mean(0)) / np.maximum(b.std(0), 0.04)
        for w, b in zip(block_weights, parts, strict=True)
    ])
    table = donors[["person_id", "household_id"]].copy()
    table["fit_days"] = counts.sum(1).astype(int)
    for c, prefix in enumerate(("weekday", "weekend")):
        table[f"{prefix}_fit_days"] = counts[:, c].astype(int)
    for i, a in enumerate(SLICE):
        table[f"overall_participation_{a}"] = overall[:, i]
        table[f"weekday_participation_{a}"] = moments[:, 0, i]
        table[f"weekend_participation_{a}"] = moments[:, 1, i]
        numerator = all_day @ (y[:, i] * y[:, NPART + 1 + i])
        table[f"observed_conditional_minutes_{a}"] = np.divide(
            numerator * BUDGET, overall[:, i], out=np.full(len(donors), np.nan), where=overall[:, i] > 0
        )
    for i, a in enumerate(TIME):
        table[f"overall_mean_minutes_{a}"] = overall[:, NPART + i] * BUDGET
        table[f"overall_sd_minutes_{a}"] = sd[:, i] * BUDGET
        table[f"weekday_mean_minutes_{a}"] = moments[:, 0, NPART + i] * BUDGET
        table[f"weekend_mean_minutes_{a}"] = moments[:, 1, NPART + i] * BUDGET
    return table, cluster_x, profile, global_profile


def cluster_personas(donors, cluster_x, profile, y, k, seed):
    """代表供体用于属性匹配，簇内各供体等权形成行为分布。"""
    if k == len(donors):
        labels = np.arange(k)
        centers = cluster_x
    else:
        fitted = KMeans(n_clusters=k, random_state=seed, n_init=20).fit(cluster_x)
        labels, centers = fitted.labels_, fitted.cluster_centers_
    reps, probs, sizes, distances = [], [], [], np.empty(len(donors))
    for cid in range(k):
        members = np.where(labels == cid)[0]
        delta = np.linalg.norm(cluster_x[members] - centers[cid], axis=1)
        reps.append(int(members[delta.argmin()]))
        probs.append(profile[members].mean(0))
        sizes.append(len(members))
        distances[members] = delta
    return {
        "k": k, "labels": labels, "representative_idx": np.array(reps), "sizes": np.array(sizes),
        "distances": distances, "support_probs": np.stack(probs), "values": np.stack(probs) @ y
    }


def combine(expert, contexts, weights):
    result = np.empty((len(contexts), NPART + NTIME))
    for c in range(2):
        rows = contexts == c
        result[rows] = weights[rows] @ expert[:, c, :]
    return result


def fixed_weights(distance, temperature):
    return softmax(-distance / temperature, axis=1)


def learned_weights(x, anchors, distance, temperature, scale, states):
    weights = np.zeros_like(distance, dtype=float)
    base = -distance / temperature
    for state in states:
        coef, intercept = state["weight"], state["bias"]
        z = x @ coef.T + intercept
        z0 = anchors @ coef.T + intercept
        z /= np.linalg.norm(z, axis=1, keepdims=True).clip(1e-12)
        z0 /= np.linalg.norm(z0, axis=1, keepdims=True).clip(1e-12)
        weights += softmax(base + scale * (z @ z0.T), axis=1)
    return weights / len(states)


def train_embedding(x, anchors, distances, contexts, expert, y, temperature, scale, settings):
    """冻结画像的经验分布，只学习用于计算匹配权重的共享线性嵌入。"""
    xs = torch.tensor(x, dtype=torch.float32)
    zs = torch.tensor(anchors, dtype=torch.float32)
    base = torch.tensor(-distances / temperature, dtype=torch.float32)
    cx = torch.tensor(contexts, dtype=torch.long)
    expert_by_day = torch.tensor(expert.transpose(1, 0, 2), dtype=torch.float32)
    obs = torch.tensor(y, dtype=torch.float32)
    states, logs = [], []
    for seed in settings["embedding_seeds"]:
        torch.manual_seed(seed)
        model = nn.Linear(xs.shape[1], settings["embedding_dim"])
        optim = torch.optim.AdamW(
            model.parameters(), lr=settings["embedding_learning_rate"], weight_decay=settings["embedding_weight_decay"]
        )
        rng = np.random.default_rng(seed)
        epoch_losses = []
        for epoch in range(settings["embedding_epochs"]):
            perm = rng.permutation(len(xs))
            running = 0.0
            for group in np.array_split(perm, int(np.ceil(len(perm) / settings["embedding_batch_size"]))):
                j = torch.from_numpy(group)
                logits = base[j] + scale * (F.normalize(model(xs[j]), dim=-1) @ F.normalize(model(zs), dim=-1).T)
                w = F.softmax(logits, dim=-1)
                pred = torch.bmm(w[:, None, :], expert_by_day[cx[j]]).squeeze(1)
                dif = (pred - obs[j]).square()
                loss = dif[:, :NPART].mean() + settings["time_loss_weight"] * dif[:, NPART:].mean()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("非有限匹配损失")
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
                running += float(loss.detach()) * len(j)
            epoch_losses.append(running / len(xs))
        states.append({k: v.detach().numpy().copy() for k, v in model.state_dict().items()})
        logs.append({"seed": seed, "epoch_losses": epoch_losses})
    return states, logs


def prediction(bundle, df, method, with_weights=False):
    """模型保存后可用新数据直接预测，输入白名单由训练时的编码器定义。"""
    encode = bundle["encoder"]
    day = day_index(df)
    if method == "weekday_mean":
        return bundle["day_means"][day]
    if method in ("direct_tree", "direct_tree_match_only"):
        return bundle["trees"][method].predict(encode.direct(df)) / bundle["tree_scales"]
    if method == "hybrid":
        share = bundle["hybrid_share"]
        return (1 - share) * prediction(bundle, df, "direct_tree") + share * prediction(bundle, df, "persona_learned")
    config = bundle["chosen"][method]
    library = bundle["libraries"][config["k"]]
    anchors = bundle["donors"].iloc[library["representative_idx"]]
    if method == "persona_uniform":
        weight = np.full((len(df), config["k"]), 1 / config["k"])
    else:
        d = encode.gower(df, anchors)
        if method == "persona_gower":
            weight = fixed_weights(d, config["temperature"])
        else:
            weight = learned_weights(
                encode.static(df), encode.static(anchors), d, config["temperature"],
                config["scale"], bundle["embedding_states"][config["config_id"]]
            )
    result = combine(library["values"], (day >= 5).astype(int), weight)
    return (result, weight) if with_weights else result

