"""Train a conditional VAE for PSRC daily activity participation and time allocation."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri
from scipy.stats import qmc
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
MLP_ROOT = ROOT.parent / "MLP正式实验_1147训练_4383测试"
sys.path.append(str(MLP_ROOT))

from run_mlp import (
    BATCH_SIZE, CHECKPOINT_EPOCHS, DRAW_COUNT, FOLDS, LEARNING_RATE, N_ACTIVITIES,
    SEED, WEIGHT_DECAY, Dataset, TimeBudgetMLP,
)
from evaluation import (
    ACTIVITIES, TIME, metrics_for_points, prediction_table, representative_indices, summary_tables, targets,
)
from mdcev import BUDGET, round_minutes
from run_mdcev import Design, atomic_write, load_data, load_json


LATENT_SIZES = (2, 4, 8)
KL_WEIGHTS = (0.02, 0.08)
WARMUP_EPOCHS = 20


class TimeBudgetCVAE(nn.Module):
    def __init__(self, input_size, width, latent_size):
        super().__init__()
        self.prior = self.gaussian_network(input_size, width, latent_size)
        self.encoder = self.gaussian_network(input_size + N_ACTIVITIES + len(TIME), width, latent_size)
        self.decoder = TimeBudgetMLP(input_size + latent_size, width)

    @staticmethod
    def gaussian_network(input_size, width, latent_size):
        return nn.Sequential(nn.Linear(input_size, width), nn.SiLU(), nn.Linear(width, 2 * latent_size))

    @staticmethod
    def gaussian_parameters(output):
        mean, log_variance = output.chunk(2, dim=-1)
        return mean, log_variance.clamp(-6, 3)

    def losses(self, attributes, flags, shares):
        prior_mean, prior_log_variance = self.gaussian_parameters(self.prior(attributes))
        evidence = torch.cat((attributes, flags, shares), dim=-1)
        mean, log_variance = self.gaussian_parameters(self.encoder(evidence))
        latent = mean + (0.5 * log_variance).exp() * torch.randn_like(mean)
        context = self.decoder.shared(torch.cat((attributes, latent), dim=-1))
        reconstruction = self.decoder.shares(context, flags)
        participation_loss = F.binary_cross_entropy_with_logits(self.decoder.participation(context), flags)
        duration_loss = 0.5 * (reconstruction - shares).abs().sum(dim=1).mean()
        kl = 0.5 * (
            prior_log_variance - log_variance
            + (log_variance.exp() + (mean - prior_mean).square()) * (-prior_log_variance).exp()
            - 1
        ).mean()
        return participation_loss, duration_loss, kl

    def sample_prior(self, attributes, noise, uniforms):
        mean, log_variance = self.gaussian_parameters(self.prior(attributes))
        latent = mean[:, None, :] + (0.5 * log_variance).exp()[:, None, :] * noise
        repeated = attributes[:, None, :].expand(-1, noise.shape[0], -1)
        context = self.decoder.shared(torch.cat((repeated, latent), dim=-1))
        probabilities = self.decoder.participation(context).sigmoid()
        flags = uniforms[None, :, :] < probabilities
        return flags, self.decoder.shares(context, flags), probabilities


def train_epochs(data, width, latent_size, time_weight, kl_weight, checkpoints, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = TimeBudgetCVAE(data.attributes.shape[1], width, latent_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history = []
    rows = len(data.attributes)
    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        effective_kl_weight = kl_weight * min(1, epoch / WARMUP_EPOCHS)
        loss_sums = np.zeros(4)
        for batch in torch.randperm(rows, generator=rng).split(BATCH_SIZE):
            participation, duration, kl = model.losses(
                data.attributes[batch], data.flags[batch], data.shares[batch]
            )
            loss = participation + time_weight * duration + effective_kl_weight * kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sums += len(batch) * np.array((loss.item(), participation.item(), duration.item(), kl.item()))
        mean_loss, mean_participation, mean_duration, mean_kl = (loss_sums / rows).tolist()
        if not np.isfinite(mean_loss):
            raise RuntimeError(f"Non-finite CVAE training loss at epoch {epoch}.")
        history.append({
            "epoch": epoch, "training_loss": mean_loss, "participation_bce": mean_participation,
            "time_share_l1_half": mean_duration, "kl_per_latent_dimension": mean_kl,
            "effective_kl_weight": effective_kl_weight,
        })
        if epoch in checkpoints:
            yield model, history


def forecast_draws(latent_size):
    engine = qmc.Sobol(d=latent_size + N_ACTIVITIES, scramble=True, seed=SEED)
    base = engine.random_base2(int(np.log2(DRAW_COUNT)))
    return (
        torch.as_tensor(ndtri(base[:, :latent_size].clip(1e-12, 1 - 1e-12)), dtype=torch.float32),
        torch.as_tensor(base[:, latent_size:], dtype=torch.float32),
    )


@torch.inference_mode()
def candidates(model, attributes, noise, uniforms):
    model.eval()
    flags_batches, minute_batches, latent_sd = [], [], []
    for features in attributes.split(128):
        flags, time, probabilities = model.sample_prior(features, noise, uniforms)
        shares = time.to(torch.float64).numpy()
        minutes = round_minutes(BUDGET * shares / shares.sum(axis=-1, keepdims=True))
        flags_batches.append(flags.numpy())
        minute_batches.append(minutes)
        latent_sd.append(probabilities.std(dim=1, correction=0).numpy())
    flags = np.concatenate(flags_batches)
    minutes = np.concatenate(minute_batches)
    if (
        not (minutes.sum(axis=-1) == BUDGET).all()
        or (minutes[:, :, [0, -1]] <= 0).any()
        or ((minutes[:, :, 1:-1] > 0) & ~flags).any()
    ):
        raise RuntimeError("The CVAE produced an infeasible candidate.")
    return flags, minutes, np.concatenate(latent_sd)


def validate(reference, fields, width, time_weight, simulation):
    records = []
    folds = GroupKFold(n_splits=FOLDS).split(reference, groups=reference["household_id"])
    for fold, (train_rows, valid_rows) in enumerate(folds, start=1):
        train, valid = reference.iloc[train_rows], reference.iloc[valid_rows]
        design = Design(train, fields)
        training = Dataset.from_frame(train, design)
        attributes = torch.as_tensor(design.transform(valid), dtype=torch.float32)
        obs_flags, obs_minutes = targets(valid)
        for size in LATENT_SIZES:
            for weight in KL_WEIGHTS:
                for model, history in train_epochs(
                    training, width, size, time_weight, weight, CHECKPOINT_EPOCHS, seed=SEED + fold
                ):
                    flags, minutes, latent_sd = candidates(model, attributes, *simulation[size])
                    selected = representative_indices(flags, minutes)
                    rows = np.arange(len(valid))
                    scores = metrics_for_points(flags[rows, selected], minutes[rows, selected], obs_flags, obs_minutes)
                    loss = 0.5 * (
                        1 - scores["activity_set_jaccard"]
                        + len(TIME) * scores["time_mae_minutes"] / (2 * BUDGET)
                    )
                    records.append({
                        "fold": fold, "person_days": len(valid), "households": valid["household_id"].nunique(),
                        "latent_size": size, "kl_weight": weight, "epochs": len(history),
                        "mean_joint_loss": loss.mean(), "mean_jaccard": scores["activity_set_jaccard"].mean(),
                        "mean_duration_mae_minutes": scores["time_mae_minutes"].mean(),
                        "mean_brier": ((flags.mean(axis=1) - obs_flags) ** 2).mean(),
                        "mean_latent_participation_sd": float(latent_sd.mean()),
                    })
            print(f"Finished fold {fold}/{FOLDS} with latent size={size}.", flush=True)
    results = pd.DataFrame(records)
    score = (
        results.assign(weighted=results["mean_joint_loss"] * results["person_days"])
        .groupby(["latent_size", "kl_weight", "epochs"])["weighted"].sum()
    )
    size, weight, epochs = score.idxmin()
    return int(size), float(weight), int(epochs), results


def main():
    torch.set_num_threads(1)
    reference, test, fields, source = load_data()
    mlp_setup = load_json(MLP_ROOT / "实验设置.json")
    if any(mlp_setup["data"][key] != source[key] for key in ("reference_sha256", "test_sha256")):
        raise ValueError("The MLP and CVAE input data must match.")
    width, time_weight = mlp_setup["width"], mlp_setup["duration_weight"]
    simulation = {size: forecast_draws(size) for size in LATENT_SIZES}
    print(f"Verified {len(reference):,} reference and {len(test):,} household-disjoint test days.", flush=True)
    size, weight, epochs, validation = validate(reference, fields, width, time_weight, simulation)
    print(f"Refitting on all reference days: latent size={size}, KL weight={weight:g}, epochs={epochs}.", flush=True)

    design = Design(reference, fields)
    training = Dataset.from_frame(reference, design)
    (model, history), = train_epochs(training, width, size, time_weight, weight, (epochs,), seed=SEED)
    test_attributes = torch.as_tensor(design.transform(test), dtype=torch.float32)
    flags, minutes, latent_sd = candidates(model, test_attributes, *simulation[size])
    print(f"Generated {len(test) * DRAW_COUNT:,} candidates from the conditional prior.", flush=True)
    predictions = prediction_table(test, flags, minutes, np.full(len(test), DRAW_COUNT))
    predictions["mean_latent_participation_sd"] = latent_sd.mean(axis=1)
    overall, activity = summary_tables(predictions)

    output = ROOT / "实验结果"
    output.mkdir(exist_ok=True)
    atomic_write(output / "个人日预测.csv", predictions)
    atomic_write(output / "总体与分组误差.csv", overall)
    atomic_write(output / "总体与分组活动统计.csv", activity)
    atomic_write(output / "训练内交叉验证.csv", validation)
    atomic_write(output / "最终训练过程.csv", pd.DataFrame(history))
    checkpoint = ROOT / "模型权重.pt"
    temporary = checkpoint.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(checkpoint)
    atomic_write(ROOT / "实验设置.json", {
        "method": "time-budget CVAE with an input-conditioned Gaussian prior",
        "data": source,
        "design": design.settings(),
        "budget_minutes": BUDGET,
        "time_components": TIME,
        "participation_labels": ACTIVITIES[1:],
        "decoder_width": width,
        "duration_weight": time_weight,
        "latent_size": size,
        "kl_weight": weight,
        "kl_warmup_epochs": WARMUP_EPOCHS,
        "epochs": epochs,
        "search": {"latent_sizes": LATENT_SIZES, "kl_weights": KL_WEIGHTS, "epochs": CHECKPOINT_EPOCHS},
        "cross_validation_folds": FOLDS,
        "cross_validation_group": "household_id",
        "cross_validation_criterion": "mean joint activity-set and daily time-allocation loss",
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "seed": SEED,
        "candidates_per_test_day": DRAW_COUNT,
        "candidate_count": int(len(test) * DRAW_COUNT),
        "candidate_latents": "drawn from p(z | attributes, weekday) using transformed scrambled Sobol uniforms",
        "candidate_durations": "masked shares conditional on sampled participation, converted to integer minutes",
        "mean_latent_participation_sd": float(latent_sd.mean()),
    })
    print(overall.loc[overall["dimension"] == "all"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
