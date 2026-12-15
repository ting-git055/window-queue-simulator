"""Tests for replication aggregation, theory comparison and recommendations."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from queue_lab import (
    SimulationConfig,
    add_target_columns,
    mmc_theory,
    recommend_windows,
    run_window_study,
)


def _small_config(**overrides: object) -> SimulationConfig:
    values: dict[str, object] = {
        "arrival_rate": 1.2,
        "mean_service_time": 2.0,
        "duration": 90.0,
        "warmup": 15.0,
        "threshold": 5.0,
        "replications": 5,
        "base_seed": 77,
    }
    values.update(overrides)
    return SimulationConfig(**values)  # type: ignore[arg-type]


def _synthetic_summary() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "windows": [1, 2, 3, 4],
            "theory_stable": [False, True, True, True],
            "p_wait_over": [1.0, 0.30, 0.05, 0.01],
        }
    )


def test_window_study_shapes_columns_and_common_random_numbers() -> None:
    config = _small_config()
    study = run_window_study(config, (3, 4, 5))
    assert study.windows == (3, 4, 5)
    assert list(study.summary["windows"]) == [3, 4, 5]
    assert len(study.replications) == config.replications * 3
    # Each replication reuses the same arrival count for every window count.
    for _, group in study.replications.groupby("replication"):
        assert group["n_total"].nunique() == 1
        assert group["n_observed"].nunique() == 1
    assert (study.replications["seed"] >= config.base_seed).all()
    assert "n_over" in study.replications.columns
    assert study.summary["theory_stable"].tolist() == [True, True, True]
    assert study.summary["theory_avg_wait"].notna().all()
    assert study.summary["theory_p_wait_over"].notna().all()


def test_summary_values_come_from_replication_metrics() -> None:
    config = _small_config()
    study = run_window_study(config, (3, 4))
    for windows in (3, 4):
        group = study.replications[study.replications["windows"] == windows]
        row = study.summary[study.summary["windows"] == windows].iloc[0]
        assert row["avg_wait"] == pytest.approx(group["avg_wait"].mean())
        assert row["utilization"] == pytest.approx(group["utilization"].mean())
        assert row["p_wait_over"] == pytest.approx(group["p_wait_over"].mean())
        assert row["max_wait"] == pytest.approx(group["max_wait"].max())
        assert row["n_observed"] == int(group["n_observed"].sum())
        assert row["n_simulated"] == int(group["n_total"].sum())
        assert row["n_over"] == int(group["n_over"].sum())
        for lower_col, upper_col, probability_scale in (
            ("avg_wait_ci_lower", "avg_wait_ci_upper", False),
            ("utilization_ci_lower", "utilization_ci_upper", True),
            ("p_wait_over_ci_lower", "p_wait_over_ci_upper", True),
        ):
            lower = float(row[lower_col])
            upper = float(row[upper_col])
            assert math.isfinite(lower) and math.isfinite(upper)
            assert 0.0 <= lower <= upper
            if probability_scale:
                assert upper <= 1.0
        assert row["theory_avg_wait"] == pytest.approx(
            mmc_theory(1.2, 2.0, windows, 5.0).mean_wait
        )


def test_simulation_roughly_matches_erlang_c() -> None:
    # 100 replications keep Monte Carlo error small enough for a loose check.
    config = SimulationConfig(
        arrival_rate=1.2,
        mean_service_time=2.0,
        duration=240.0,
        warmup=30.0,
        threshold=5.0,
        replications=100,
        base_seed=2026,
    )
    study = run_window_study(config, (4,))
    row = study.summary.iloc[0]
    theory = mmc_theory(1.2, 2.0, 4, 5.0)
    assert theory.stable and theory.mean_wait is not None and theory.p_wait_over is not None
    assert row["avg_wait"] == pytest.approx(theory.mean_wait, abs=0.10)
    assert row["utilization"] == pytest.approx(0.6, abs=0.02)
    assert row["p_wait_over"] == pytest.approx(theory.p_wait_over, abs=0.01)


def test_bootstrap_cis_are_reproducible() -> None:
    config = _small_config()
    first = run_window_study(config, (3, 4)).summary
    second = run_window_study(config, (3, 4)).summary
    for column in (
        "avg_wait_ci_lower",
        "avg_wait_ci_upper",
        "utilization_ci_lower",
        "utilization_ci_upper",
        "p_wait_over_ci_lower",
        "p_wait_over_ci_upper",
    ):
        assert first[column].tolist() == pytest.approx(second[column].tolist())


def test_zero_event_probability_uses_wilson_upper_bound() -> None:
    # Very short service times at c=5 make waiting more than 5 minutes
    # impossible in the sampled trajectories, while the binomial upper bound
    # must remain positive.
    config = SimulationConfig(
        arrival_rate=1.2,
        mean_service_time=0.1,
        duration=60.0,
        warmup=10.0,
        threshold=5.0,
        replications=10,
        base_seed=42,
    )
    row = run_window_study(config, (5,)).summary.iloc[0]
    n_observed = int(row["n_observed"])
    assert int(row["n_over"]) == 0
    assert row["p_wait_over"] == 0.0
    assert row["p_wait_over_ci_lower"] == 0.0
    assert row["p_wait_over_ci_upper"] == pytest.approx(
        1.96**2 / (n_observed + 1.96**2)
    )
    assert row["p_wait_over_ci_upper"] > 0.0


def test_unstable_windows_are_flagged_and_have_no_theory_values() -> None:
    study = run_window_study(_small_config(), (1, 2, 4))
    unstable = study.summary[~study.summary["theory_stable"]]
    assert set(unstable["windows"]) == {1, 2}
    assert unstable["theory_avg_wait"].isna().all()
    assert unstable["theory_p_wait_over"].isna().all()
    assert unstable["theory_utilization"].isna().all()
    assert (unstable["theory_rho"] >= 1.0).all()


def test_recommend_windows_chooses_smallest_stable_meeting_target() -> None:
    summary = _synthetic_summary()
    assert recommend_windows(summary, 0.10) == 3
    assert recommend_windows(summary, 0.30) == 2
    assert recommend_windows(summary, 0.04) == 4
    assert recommend_windows(summary, 0.005) is None


def test_recommend_windows_ignores_unstable_rows_and_nan_probabilities() -> None:
    summary = pd.DataFrame(
        {
            "windows": [1, 2, 3],
            "theory_stable": [False, True, True],
            "p_wait_over": [0.0, math.nan, 0.2],
        }
    )
    assert recommend_windows(summary, 0.5) == 3


def test_recommend_windows_validates_target() -> None:
    summary = _synthetic_summary()
    for target in (0.0, 1.0, -0.1, 1.2):
        with pytest.raises(ValueError):
            recommend_windows(summary, target)


def test_add_target_columns_marks_target_and_recommendation() -> None:
    marked, recommended = add_target_columns(_synthetic_summary(), 0.10)
    assert recommended == 3
    assert marked.loc[marked["windows"] == 1, "meets_target"].iloc[0] == False  # noqa: E712
    assert marked.loc[marked["windows"] == 3, "meets_target"].iloc[0] == True  # noqa: E712
    assert marked.loc[marked["windows"] == 3, "recommended"].iloc[0] == True  # noqa: E712
    assert marked.loc[marked["windows"] == 4, "recommended"].iloc[0] == False  # noqa: E712


def test_invalid_window_count_lists_are_rejected() -> None:
    config = _small_config()
    for counts in ((), (1, 1), (0, 2), (-1, 2)):
        with pytest.raises(ValueError):
            run_window_study(config, counts)
