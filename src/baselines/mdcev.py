"""Daily log-utility MDCEV. Home is the outside good, and time is in hours during fitting."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import qmc


BUDGET = 1440
N_COMPONENTS = 8
N_ACTIVITY_FLAGS = 6
EPS = 1e-7


@dataclass
class MDCEV:
    beta: np.ndarray
    gamma_hours: np.ndarray
    zero_minute_visit_rate: np.ndarray
    iterations: int
    penalized_nll_per_day: float


def log_likelihood_objective(theta, design, hours, consumed, penalty):
    n, width = design.shape
    n_inside = hours.shape[1] - 1
    beta = theta[: width * n_inside].reshape(width, n_inside)
    gamma = np.exp(theta[width * n_inside :])
    shifted = hours.copy()
    shifted[:, 1:] += gamma
    consumed_count = consumed.sum(axis=1)
    consumed_total = np.where(consumed, shifted, 0).sum(axis=1)
    utility = np.column_stack(
        [-np.log(hours[:, 0]), design @ beta - np.log1p(hours[:, 1:] / gamma)]
    )
    normalizer = logsumexp(utility, axis=1)
    log_likelihood = (
        (utility * consumed).sum(axis=1)
        - consumed_count * normalizer
        + gammaln(consumed_count)
        + np.log(consumed_total)
        - (np.log(shifted) * consumed).sum(axis=1)
    )
    residual = consumed - consumed_count[:, None] * np.exp(utility - normalizer[:, None])
    beta_gradient = -(design.T @ residual[:, 1:]) / n
    beta_gradient[1:] += penalty * beta[1:]
    log_gamma_gradient = -np.mean(
        residual[:, 1:] * hours[:, 1:] / shifted[:, 1:]
        + consumed[:, 1:] * (gamma / consumed_total[:, None] - gamma / shifted[:, 1:]),
        axis=0,
    )
    loss = -log_likelihood.mean() + 0.5 * penalty * np.sum(beta[1:] ** 2)
    return loss, np.r_[beta_gradient.ravel(), log_gamma_gradient]


def fit(design, minutes, participation, penalty):
    hours = minutes / 60
    consumed = hours > 0
    n_inside = hours.shape[1] - 1
    beta_size = design.shape[1] * n_inside
    initial = np.zeros(beta_size + n_inside)
    initial[:n_inside] = -3
    for k in range(n_inside):
        positive = hours[consumed[:, k + 1], k + 1]
        if positive.size == 0:
            raise ValueError(f"No positive observed duration for component {k + 1}.")
        initial[beta_size + k] = np.log(np.clip(np.median(positive), 0.1, 8))

    fitted = minimize(
        log_likelihood_objective,
        initial,
        args=(design, hours, consumed, penalty),
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None)] * beta_size + [(-6, 5)] * n_inside,
        options={"maxiter": 800, "ftol": 1e-11, "gtol": 2e-6},
    )
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise RuntimeError(f"MDCEV estimation failed (ridge={penalty}): {fitted.message}")

    # Brief reported visits can have a participation flag but zero minutes.
    zero_minutes = minutes[:, 1:-1] == 0
    zero_visit = (zero_minutes & participation).sum(axis=0)
    zero_count = zero_minutes.sum(axis=0)
    return MDCEV(
        beta=fitted.x[:beta_size].reshape(design.shape[1], n_inside),
        gamma_hours=np.exp(fitted.x[beta_size:]),
        zero_minute_visit_rate=np.divide(
            zero_visit, zero_count, out=np.zeros(n_inside - 1), where=zero_count > 0
        ),
        iterations=int(fitted.nit),
        penalized_nll_per_day=float(fitted.fun),
    )


def allocate_minutes(utilities, gamma, shocks):
    """Solve the time-budget allocation by adding inside goods in order of marginal utility."""
    latent = utilities[:, None, :] + shocks[None, :, :]
    psi = np.exp(latent - latent.max(axis=2, keepdims=True))
    inside = psi[:, :, 1:]
    order = np.argsort(-inside, axis=2)
    sorted_inside = np.take_along_axis(inside, order, axis=2)
    sorted_gamma = gamma[order]
    numerator = psi[:, :, 0].copy()
    denominator = np.full(numerator.shape, BUDGET / 60)
    for k in range(inside.shape[2]):
        enters = sorted_inside[:, :, k] > numerator / denominator
        numerator += enters * sorted_gamma[:, :, k] * sorted_inside[:, :, k]
        denominator += enters * sorted_gamma[:, :, k]
    multiplier = numerator / denominator
    home = psi[:, :, 0] / multiplier
    positive_hours = gamma * np.maximum(inside / multiplier[:, :, None] - 1, 0)
    minutes = np.concatenate([home[:, :, None], positive_hours], axis=2) * 60
    if not np.allclose(minutes.sum(axis=2), BUDGET, rtol=0, atol=1e-7):
        raise RuntimeError("The continuous MDCEV allocations violate the daily budget.")
    return minutes


def round_minutes(minutes):
    """Round by largest remainders and retain one minute for home and travel when needed."""
    rounded = np.floor(minutes).astype(np.int64)
    remainders = minutes - rounded
    order = np.argsort(-remainders, axis=-1, kind="stable")
    increment_in_rank_order = np.arange(N_COMPONENTS) < (BUDGET - rounded.sum(axis=-1))[..., None]
    increments = np.empty_like(rounded)
    np.put_along_axis(increments, order, increment_in_rank_order, axis=-1)
    rounded += increments

    flat = rounded.reshape(-1, N_COMPONENTS)
    for required in (0, N_COMPONENTS - 1):
        missing = np.flatnonzero(flat[:, required] == 0)
        largest = flat[missing].argmax(axis=1)
        flat[missing, largest] -= 1
        flat[missing, required] = 1
    return rounded


def simulate(model, design, n_candidates, seed):
    """Return equally weighted candidates conditional on positive home and travel time."""
    utilities = np.column_stack([np.zeros(len(design)), design @ model.beta])
    uniforms = qmc.Sobol(d=N_COMPONENTS + N_ACTIVITY_FLAGS, scramble=True, seed=seed)
    uniform_draws = uniforms.random_base2(13)
    gumbel = -np.log(-np.log(uniform_draws[:, :N_COMPONENTS].clip(1e-12, 1 - 1e-12)))
    short_visits = uniform_draws[:, N_COMPONENTS:] < model.zero_minute_visit_rate
    all_times = np.empty((len(design), n_candidates, N_COMPONENTS), dtype=int)
    all_flags = np.empty((len(design), n_candidates, N_ACTIVITY_FLAGS), dtype=bool)
    draws_used = np.zeros(len(design), dtype=int)
    n_accepted = np.zeros(len(design), dtype=int)

    for start in range(0, len(utilities), 64):
        stop = min(start + 64, len(utilities))
        remaining = np.arange(start, stop)
        offset = 0
        while remaining.size:
            step = min(max(128, offset), len(gumbel) - offset)
            if step == 0:
                raise RuntimeError("Not enough positive-travel draws for a person-day.")
            new_minutes = allocate_minutes(
                utilities[remaining], model.gamma_hours, gumbel[offset : offset + step]
            )
            feasible = (new_minutes[:, :, 0] > EPS) & (new_minutes[:, :, -1] > EPS)
            for j, i in enumerate(remaining):
                accepted = np.flatnonzero(feasible[j])[: n_candidates - n_accepted[i]]
                if accepted.size == 0:
                    continue
                continuous = new_minutes[j, accepted]
                target = slice(n_accepted[i], n_accepted[i] + len(accepted))
                all_times[i, target] = round_minutes(continuous)
                all_flags[i, target] = (continuous[:, 1:-1] > EPS) | short_visits[offset + accepted]
                n_accepted[i] += len(accepted)
                draws_used[i] = offset + accepted[-1] + 1
            remaining = remaining[n_accepted[remaining] < n_candidates]
            offset += step

    if (
        not (all_times.sum(axis=-1) == BUDGET).all()
        or (all_times[:, :, [0, -1]] <= 0).any()
        or ((all_times[:, :, 1:-1] > 0) & ~all_flags).any()
    ):
        raise RuntimeError("An integer candidate violates the daily feasibility rules.")
    return all_flags, all_times, draws_used
