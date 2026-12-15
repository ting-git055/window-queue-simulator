"""Tests for the Erlang C / M/M/c steady-state formulas."""

from __future__ import annotations

import math

import pytest

from queue_lab import erlang_c, mmc_theory


def test_mm1_matches_closed_form() -> None:
    # lambda = 0.25, mu = 0.5, c = 1 => rho = 0.5.
    theory = mmc_theory(0.25, 2.0, 1, threshold=2.0)
    assert theory.stable is True
    assert theory.rho == pytest.approx(0.5)
    assert theory.erlang_c == pytest.approx(0.5)
    assert theory.mean_wait == pytest.approx(2.0)
    assert theory.mean_system_time == pytest.approx(4.0)
    assert theory.utilization == pytest.approx(0.5)
    # For one server, P(W > t) = rho * exp(-(mu - lambda) t).
    assert theory.p_wait_over == pytest.approx(0.5 * math.exp(-(0.5 - 0.25) * 2.0))


def test_mmc4_matches_hand_calculation() -> None:
    # a = lambda * mean_service = 2.4, rho = 2.4 / 4 = 0.6.
    # sum_{k=0}^{3} a^k/k! = 8.584; a^4/(4!(1-rho)) = 3.456.
    theory = mmc_theory(1.2, 2.0, 4, threshold=5.0)
    assert theory.stable is True
    assert theory.rho == pytest.approx(0.6)
    assert theory.erlang_c == pytest.approx(3.456 / (8.584 + 3.456))
    assert theory.erlang_c == pytest.approx(0.28704318936877077)
    assert theory.mean_wait == pytest.approx(0.3588039867109634)
    assert theory.mean_system_time == pytest.approx(2.3588039867109636)
    assert theory.p_wait_over == pytest.approx(0.005257379401948947)
    assert theory.utilization == pytest.approx(0.6)


def test_erlang_c_one_server_equals_rho() -> None:
    assert erlang_c(0.2, 2.5, 1) == pytest.approx(0.5)
    assert erlang_c(1.2, 2.0, 4) == pytest.approx(0.28704318936877077)


def test_probability_of_waiting_is_erlang_c_at_threshold_zero() -> None:
    theory = mmc_theory(1.2, 2.0, 4, threshold=0.0)
    assert theory.p_wait_over == pytest.approx(theory.erlang_c)


def test_probability_decreases_with_threshold() -> None:
    short = mmc_theory(1.2, 2.0, 4, threshold=1.0).p_wait_over
    long = mmc_theory(1.2, 2.0, 4, threshold=5.0).p_wait_over
    assert short is not None and long is not None
    assert 0.0 < long < short <= 1.0


def test_unstable_boundary_and_overload_have_no_stationary_metrics() -> None:
    # c=3, lambda=1.5, mean service=2 => rho=1 exactly; c=2, lambda=1.2 => rho=1.2.
    for windows, arrival_rate in ((3, 1.5), (2, 1.2)):
        theory = mmc_theory(arrival_rate, 2.0, windows, threshold=5.0)
        assert theory.stable is False
        assert theory.rho >= 1.0
        assert theory.erlang_c is None
        assert theory.mean_wait is None
        assert theory.mean_system_time is None
        assert theory.p_wait_over is None
        assert theory.utilization is None


def test_erlang_c_rejects_unstable_system() -> None:
    with pytest.raises(ValueError, match="稳态"):
        erlang_c(1.5, 2.0, 3)


@pytest.mark.parametrize(
    ("arrival_rate", "mean_service_time", "windows", "threshold"),
    [
        (0.0, 2.0, 4, 5.0),
        (-1.0, 2.0, 4, 5.0),
        (1.2, 0.0, 4, 5.0),
        (1.2, 2.0, 0, 5.0),
        (1.2, 2.0, 4, -1.0),
        (float("nan"), 2.0, 4, 5.0),
        (True, 2.0, 4, 5.0),
    ],
)
def test_invalid_inputs_are_rejected(
    arrival_rate: float,
    mean_service_time: float,
    windows: int,
    threshold: float,
) -> None:
    with pytest.raises(ValueError):
        mmc_theory(arrival_rate, mean_service_time, windows, threshold)
