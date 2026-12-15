"""Replication aggregation, confidence intervals and staffing recommendations.

Confidence intervals are obtained by bootstrapping independent replications
(a cluster bootstrap), not by treating individual customers as independent
observations.  For a timeout probability with zero observed events, a
percentile bootstrap collapses to ``[0, 0]``; in that case the upper bound is a
Wilson upper limit computed from the total number of observed customers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .model import SimulationConfig, positive_int
from .simulation import generate_customer_stream, simulate_stream
from .theory import mmc_theory

Z_95 = 1.96
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED_TAG = 2027


@dataclass(frozen=True)
class WindowStudy:
    """Output of a common-random-numbers comparison across window counts."""

    summary: pd.DataFrame
    replications: pd.DataFrame
    config: SimulationConfig
    windows: tuple[int, ...]


def _wilson_upper_zero(sample_size: int, z: float = Z_95) -> float:
    """Upper endpoint of the Wilson 95% interval when zero events were seen."""

    if sample_size <= 0:
        return math.nan
    return z * z / (sample_size + z * z)


def _bootstrap_cis(
    group: pd.DataFrame,
    windows: int,
    config: SimulationConfig,
) -> dict[str, tuple[float, float, float]]:
    """Cluster bootstrap CI for mean wait, utilization and timeout probability.

    Replications are resampled with replacement.  Customers inside a
    replication are correlated through the shared queue, so they must not be
    treated as independent binomial trials.  Each entry is
    ``(point_estimate, lower_95, upper_95)``.
    """

    columns = ("avg_wait", "utilization", "p_wait_over")
    values = group[list(columns)].to_numpy(dtype=float)
    finite_rows = np.isfinite(values).all(axis=1)
    clean = values[finite_rows]

    if clean.shape[0] < 2:
        result: dict[str, tuple[float, float, float]] = {}
        for index, name in enumerate(columns):
            mean = float(clean[:, index].mean()) if clean.shape[0] else math.nan
            result[name] = (mean, math.nan, math.nan)
        return result

    rng = np.random.default_rng(
        np.random.SeedSequence([int(config.base_seed), BOOTSTRAP_SEED_TAG, int(windows)])
    )
    indices = rng.integers(0, clean.shape[0], size=(BOOTSTRAP_SAMPLES, clean.shape[0]))
    result = {}
    for index, name in enumerate(columns):
        column = clean[:, index]
        boot_means = column[indices].mean(axis=1)
        lower, upper = np.quantile(boot_means, [0.025, 0.975])
        result[name] = (float(column.mean()), float(lower), float(upper))
    return result


def _validate_window_counts(window_counts: Iterable[int]) -> tuple[int, ...]:
    counts = tuple(positive_int(value, "窗口数") for value in window_counts)
    if not counts:
        raise ValueError("至少需要一个待比较的窗口数。")
    if len(set(counts)) != len(counts):
        raise ValueError("窗口数列表不能包含重复值。")
    return tuple(sorted(counts))


def run_window_study(
    config: SimulationConfig,
    window_counts: Iterable[int] = (1, 2, 3, 4, 5, 6, 7, 8),
) -> WindowStudy:
    """Simulate every window count with common random numbers.

    For each replication, one customer stream is sampled and reused for every
    window count.  The comparison is therefore paired, reducing the noise in
    differences between neighboring staffing options.  Replication ``r`` uses
    seed ``base_seed + r``.  Replications themselves are independent.
    """

    if not isinstance(config, SimulationConfig):
        raise TypeError("config 必须是 SimulationConfig。")
    counts = _validate_window_counts(window_counts)

    replication_rows: list[dict[str, float | int]] = []
    for replication in range(config.replications):
        seed = config.base_seed + replication
        stream = generate_customer_stream(config, seed)
        for windows in counts:
            metrics = simulate_stream(stream, windows, config).metrics
            replication_rows.append(
                {
                    "replication": replication,
                    "seed": seed,
                    "windows": windows,
                    "n_total": metrics.n_total,
                    "n_observed": metrics.n_observed,
                    "n_over": metrics.n_over,
                    "avg_wait": metrics.avg_wait,
                    "max_wait": metrics.max_wait,
                    "utilization": metrics.utilization,
                    "p_wait_over": metrics.p_wait_over,
                    "avg_system_time": metrics.avg_system_time,
                    "rho": metrics.rho,
                }
            )

    replications = pd.DataFrame(replication_rows)

    summary_rows: list[dict[str, float | int | bool]] = []
    for windows in counts:
        group = replications[replications["windows"] == windows]
        ci = _bootstrap_cis(group, windows, config)
        avg_wait, avg_wait_low, avg_wait_high = ci["avg_wait"]
        utilization, utilization_low, utilization_high = ci["utilization"]
        p_wait_over, p_wait_over_low, p_wait_over_high = ci["p_wait_over"]

        n_observed = int(group["n_observed"].sum())
        n_over = int(group["n_over"].sum())
        if n_over == 0 and n_observed > 0:
            # A percentile bootstrap is degenerate at zero events.  Report a
            # one-sided-safe Wilson upper limit instead of a fake [0, 0] CI.
            p_wait_over_low = 0.0
            p_wait_over_high = _wilson_upper_zero(n_observed)

        theory = mmc_theory(
            config.arrival_rate,
            config.mean_service_time,
            windows,
            config.threshold,
        )
        max_wait_values = group["max_wait"].to_numpy(dtype=float)
        finite_max = max_wait_values[np.isfinite(max_wait_values)]
        max_wait = float(finite_max.max()) if finite_max.size else math.nan

        summary_rows.append(
            {
                "windows": windows,
                "n_simulated": int(group["n_total"].sum()),
                "n_observed": n_observed,
                "n_over": n_over,
                "avg_wait": avg_wait,
                "avg_wait_ci_lower": avg_wait_low,
                "avg_wait_ci_upper": avg_wait_high,
                "max_wait": max_wait,
                "utilization": utilization,
                "utilization_ci_lower": utilization_low,
                "utilization_ci_upper": utilization_high,
                "p_wait_over": p_wait_over,
                "p_wait_over_ci_lower": p_wait_over_low,
                "p_wait_over_ci_upper": p_wait_over_high,
                "avg_system_time": float(
                    group["avg_system_time"].dropna().mean()
                ),
                "theory_stable": theory.stable,
                "theory_rho": theory.rho,
                "theory_avg_wait": theory.mean_wait if theory.stable else math.nan,
                "theory_utilization": theory.utilization if theory.stable else math.nan,
                "theory_p_wait_over": theory.p_wait_over if theory.stable else math.nan,
            }
        )

    return WindowStudy(
        summary=pd.DataFrame(summary_rows),
        replications=replications,
        config=config,
        windows=counts,
    )


def recommend_windows(
    summary: pd.DataFrame,
    target_probability: float,
) -> int | None:
    """Return the smallest stable window count meeting the timeout target.

    The target uses the simulated point estimate ``p_wait_over``.  A candidate
    must also have ``rho < 1`` according to the theoretical traffic intensity;
    unstable configurations are never recommended.
    """

    target = float(target_probability)
    if not 0.0 < target < 1.0:
        raise ValueError("目标超时概率必须在 (0, 1) 内。")
    if "windows" not in summary or "p_wait_over" not in summary:
        raise ValueError("summary 缺少 windows 或 p_wait_over 列。")
    eligible = summary[
        summary["theory_stable"].astype(bool)
        & np.isfinite(summary["p_wait_over"])
        & (summary["p_wait_over"] <= target)
    ]
    if eligible.empty:
        return None
    return int(eligible["windows"].min())


def add_target_columns(
    summary: pd.DataFrame,
    target_probability: float,
) -> tuple[pd.DataFrame, int | None]:
    """Add target-dependent ``meets_target`` and ``recommended`` booleans."""

    result = summary.copy()
    recommended = recommend_windows(summary, target_probability)
    result["meets_target"] = (
        result["theory_stable"].astype(bool)
        & np.isfinite(result["p_wait_over"])
        & (result["p_wait_over"] <= float(target_probability))
    )
    if recommended is None:
        result["recommended"] = False
    else:
        result["recommended"] = result["windows"] == recommended
    return result, recommended
