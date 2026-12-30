"""Fit a time-budget MLP and evaluate it on all 4,383 frozen PSRC 2025 test days."""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent / "MDCEV正式实验_1147训练_4383测试"))

from evaluation import (
    ACTIVITIES, TIME, metrics_for_points, prediction_table, representative_indices,
    summary_tables, targets,
)
from mdcev import BUDGET, round_minutes
from run_mdcev import Design, atomic_write, load_data


N_ACTIVITIES = len(ACTIVITIES) - 1
FOLDS = 4
WIDTHS = (24, 48)
TIME_WEIGHTS = (1.0, 2.0)
CHECKPOINT_EPOCHS = (30, 60, 100)
BATCH_SIZE = 64
LEARNING_RATE = 0.002
WEIGHT_DECAY = 0.01
DROPOUT = 0.10
SEED = 2718
DRAW_COUNT = 64


class TimeBudgetMLP(nn.Module):
    def __init__(self, input_size, width):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_size, width), nn.SiLU(), nn.Dropout(DROPOUT),
            nn.Linear(width, width), nn.SiLU(),
        )
        self.participation = nn.Linear(width, N_ACTIVITIES)
        self.duration = nn.Sequential(
            nn.Linear(width + N_ACTIVITIES, width), nn.SiLU(), nn.Linear(width, len(TIME))
        )

    def shares(self, context, activity_flags):
        logits = self.duration(torch.cat((context, activity_flags.to(context.dtype)), dim=-1))
        required = torch.ones_like(activity_flags[..., :1], dtype=torch.bool)
        eligible = torch.cat((required, activity_flags.bool(), required), dim=-1)
        return logits.masked_fill(~eligible, -torch.inf).softmax(dim=-1)


@dataclass
class Dataset:
    attributes: torch.Tensor
    flags: torch.Tensor
    shares: torch.Tensor

    @classmethod
    def from_frame(cls, frame, design):
        flags, minutes = targets(frame)
        return cls(
            torch.as_tensor(design.transform(frame), dtype=torch.float32),
            torch.as_tensor(flags, dtype=torch.float32),
            torch.as_tensor(minutes / BUDGET, dtype=torch.float32),
        )


def train_epochs(data, width, duration_weight, checkpoints, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = TimeBudgetMLP(data.attributes.shape[1], width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    rows = len(data.attributes)
    history = []
    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        loss_sums = np.zeros(3)
        for batch in torch.randperm(rows, generator=rng).split(BATCH_SIZE):
            actual_flags = data.flags[batch]
            context = model.shared(data.attributes[batch])
            predicted_shares = model.shares(context, actual_flags)
            participation_loss = F.binary_cross_entropy_with_logits(model.participation(context), actual_flags)
            duration_loss = 0.5 * (predicted_shares - data.shares[batch]).abs().sum(dim=1).mean()
            loss = participation_loss + duration_weight * duration_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sums += len(batch) * np.array((loss.item(), participation_loss.item(), duration_loss.item()))
        mean_loss, mean_participation, mean_duration = (loss_sums / rows).tolist()
        if not np.isfinite(mean_loss):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}.")
        history.append({
            "epoch": epoch, "training_loss": mean_loss, "participation_bce": mean_participation,
            "time_share_l1_half": mean_duration,
        })
        if epoch in checkpoints:
            yield model, history


@torch.inference_mode()
def candidates(model, attributes, uniforms):
    model.eval()
    flags_batches, minute_batches = [], []
    for features in attributes.split(128):
        context = model.shared(features)
        probabilities = model.participation(context).sigmoid()
        flags = uniforms[None, :, :] < probabilities[:, None, :]
        expanded = context[:, None, :].expand(-1, len(uniforms), -1)
        shares = model.shares(expanded, flags).to(torch.float64).numpy()
        minutes = round_minutes(BUDGET * shares / shares.sum(axis=-1, keepdims=True))
        flags_batches.append(flags.numpy())
        minute_batches.append(minutes)
    flags = np.concatenate(flags_batches)
    minutes = np.concatenate(minute_batches)
    if (
        not (minutes.sum(axis=-1) == BUDGET).all()
        or (minutes[:, :, [0, -1]] <= 0).any()
        or ((minutes[:, :, 1:-1] > 0) & ~flags).any()
    ):
        raise RuntimeError("The MLP produced an infeasible candidate.")
    return flags, minutes


def validate_configuration(reference, fields, uniforms):
    records = []
    folds = GroupKFold(n_splits=FOLDS).split(reference, groups=reference["household_id"])
    for fold, (train_rows, valid_rows) in enumerate(folds, start=1):
        train = reference.iloc[train_rows]
        valid = reference.iloc[valid_rows]
        encoder = Design(train, fields)
        training = Dataset.from_frame(train, encoder)
        valid_attributes = torch.as_tensor(encoder.transform(valid), dtype=torch.float32)
        actual_flags, actual_minutes = targets(valid)
        for width in WIDTHS:
            for duration_weight in TIME_WEIGHTS:
                for model, history in train_epochs(
                    training, width, duration_weight, CHECKPOINT_EPOCHS, seed=SEED + fold
                ):
                    flags, minutes = candidates(model, valid_attributes, uniforms)
                    selected = representative_indices(flags, minutes)
                    rows = np.arange(len(valid))
                    scores = metrics_for_points(
                        flags[rows, selected], minutes[rows, selected], actual_flags, actual_minutes
                    )
                    joint_loss = 0.5 * (
                        1 - scores["activity_set_jaccard"]
                        + len(TIME) * scores["time_mae_minutes"] / (2 * BUDGET)
                    )
                    records.append({
                        "fold": fold, "person_days": len(valid),
                        "households": valid["household_id"].nunique(),
                        "width": width, "duration_weight": duration_weight, "epochs": len(history),
                        "mean_joint_loss": joint_loss.mean(),
                        "mean_jaccard": scores["activity_set_jaccard"].mean(),
                        "mean_duration_mae_minutes": scores["time_mae_minutes"].mean(),
                        "mean_brier": ((flags.mean(axis=1) - actual_flags) ** 2).mean(),
                    })
            print(f"Finished fold {fold}/{FOLDS} with width={width}.", flush=True)
    results = pd.DataFrame(records)
    scores = (
        results.assign(weighted_loss=results["mean_joint_loss"] * results["person_days"])
        .groupby(["width", "duration_weight", "epochs"])["weighted_loss"].sum()
    )
    width, weight, epochs = scores.idxmin()
    return int(width), float(weight), int(epochs), results


def main():
    torch.set_num_threads(1)
    reference, test, fields, source = load_data()
    sobol = qmc.Sobol(d=N_ACTIVITIES, scramble=True, seed=SEED)
    uniforms = torch.as_tensor(sobol.random_base2(int(np.log2(DRAW_COUNT))), dtype=torch.float32)
    print(f"Verified {len(reference):,} reference and {len(test):,} household-disjoint test person-days.", flush=True)
    width, time_weight, epochs, validation = validate_configuration(reference, fields, uniforms)
    print(f"Refitting on all {len(reference):,} reference days: width={width}, weight={time_weight}, epochs={epochs}.", flush=True)

    design = Design(reference, fields)
    training = Dataset.from_frame(reference, design)
    (model, history), = train_epochs(training, width, time_weight, (epochs,), seed=SEED)
    test_features = torch.as_tensor(design.transform(test), dtype=torch.float32)
    flags, minutes = candidates(model, test_features, uniforms)
    print(f"Generated {len(test) * DRAW_COUNT:,} candidates. Scoring all test days.", flush=True)
    predictions = prediction_table(test, flags, minutes, np.full(len(test), DRAW_COUNT))
    overall, activity = summary_tables(predictions)

    output = ROOT / "实验结果"
    output.mkdir(exist_ok=True)
    atomic_write(output / "个人日预测.csv", predictions)
    atomic_write(output / "总体与分组误差.csv", overall)
    atomic_write(output / "总体与分组活动统计.csv", activity)
    atomic_write(output / "训练内交叉验证.csv", validation)
    atomic_write(output / "最终训练过程.csv", pd.DataFrame(history))
    weights = ROOT / "模型权重.pt"
    temporary_weights = weights.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary_weights)
    temporary_weights.replace(weights)
    atomic_write(ROOT / "实验设置.json", {
        "method": "two-head time-budget MLP",
        "data": source,
        "design": design.settings(),
        "time_components": TIME,
        "participation_labels": ACTIVITIES[1:],
        "budget_minutes": BUDGET,
        "width": width,
        "duration_weight": time_weight,
        "epochs": epochs,
        "architecture_search": {"widths": WIDTHS, "duration_weights": TIME_WEIGHTS, "epochs": CHECKPOINT_EPOCHS},
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "dropout": DROPOUT,
        "seed": SEED,
        "cross_validation_folds": FOLDS,
        "cross_validation_group": "household_id",
        "cross_validation_criterion": "mean joint activity-set and daily time-allocation loss",
        "candidates_per_test_day": DRAW_COUNT,
        "candidate_count": int(len(test) * DRAW_COUNT),
        "candidate_participation": "independent Bernoulli draws conditional on the ten inputs, using scrambled Sobol uniforms",
        "candidate_duration": "masked time shares conditional on sampled activities, rounded to integer minutes",
        "individual_selector": "minimum equally weighted Jaccard and normalized L1 loss across candidates",
    })
    print(overall.loc[overall["dimension"] == "all"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
