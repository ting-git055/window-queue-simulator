"""Steady-state M/M/c formulas (Erlang C) used as simulation benchmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .model import nonnegative_float, positive_float, positive_int


@dataclass(frozen=True)
class MMCTheory:
    """Steady-state M/M/c metrics for a stable system.

    For an unstable system (``rho >= 1``) the stationary queue does not exist;
    only ``rho`` is populated and the remaining fields are ``None``.
    """

    windows: int
    arrival_rate: float
    mean_service_time: float
    threshold: float
    rho: float
    stable: bool
    erlang_c: float | None
    mean_wait: float | None
    mean_system_time: float | None
    p_wait_over: float | None
    utilization: float | None


def erlang_c(arrival_rate: float, mean_service_time: float, windows: int) -> float:
    """Return the Erlang C probability of waiting for a stable M/M/c queue.

    Parameters use customers per minute and minutes per customer.  The formula
    is evaluated by recurrence on ``a^k / k!`` so it stays accurate for the
    small window counts used by this project.
    """

    windows = positive_int(windows, "窗口数")
    arrival_rate = positive_float(arrival_rate, "平均到达率")
    mean_service_time = positive_float(mean_service_time, "平均服务时间")
    traffic = arrival_rate * mean_service_time
    rho = traffic / windows
    if rho >= 1.0:
        raise ValueError("rho = lambda / (c * mu) >= 1，稳态 M/M/c 指标不存在。")

    series = 1.0  # sum_{k=0}^{c-1} a^k / k!, starting with k = 0
    term = 1.0
    for k in range(1, windows):
        term *= traffic / k
        series += term
    last_term = term * traffic / windows  # a^c / c!
    weighted_last = last_term / (1.0 - rho)
    value = weighted_last / (series + weighted_last)
    return min(max(value, 0.0), 1.0)


def mmc_theory(
    arrival_rate: float,
    mean_service_time: float,
    windows: int,
    threshold: float = 5.0,
) -> MMCTheory:
    """Compute the steady-state M/M/c waiting-time and occupancy metrics."""

    windows = positive_int(windows, "窗口数")
    arrival_rate = positive_float(arrival_rate, "平均到达率")
    mean_service_time = positive_float(mean_service_time, "平均服务时间")
    threshold = nonnegative_float(threshold, "超时阈值")

    service_rate = 1.0 / mean_service_time
    rho = arrival_rate / (windows * service_rate)

    if rho >= 1.0:
        return MMCTheory(
            windows=windows,
            arrival_rate=arrival_rate,
            mean_service_time=mean_service_time,
            threshold=threshold,
            rho=rho,
            stable=False,
            erlang_c=None,
            mean_wait=None,
            mean_system_time=None,
            p_wait_over=None,
            utilization=None,
        )

    probability_of_wait = erlang_c(arrival_rate, mean_service_time, windows)
    spare_capacity = windows * service_rate - arrival_rate
    mean_wait = probability_of_wait / spare_capacity
    mean_system_time = mean_wait + mean_service_time
    p_wait_over = probability_of_wait * math.exp(-spare_capacity * threshold)

    return MMCTheory(
        windows=windows,
        arrival_rate=arrival_rate,
        mean_service_time=mean_service_time,
        threshold=threshold,
        rho=rho,
        stable=True,
        erlang_c=probability_of_wait,
        mean_wait=mean_wait,
        mean_system_time=mean_system_time,
        p_wait_over=p_wait_over,
        utilization=rho,
    )
