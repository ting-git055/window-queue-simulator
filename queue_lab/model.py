"""Core configuration and metric records for the M/M/c queue lab."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _real(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{label} 必须是实数。")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} 必须是有限实数。")
    return number


def positive_float(value: Any, label: str) -> float:
    number = _real(value, label)
    if number <= 0:
        raise ValueError(f"{label} 必须大于 0。")
    return number


def nonnegative_float(value: Any, label: str) -> float:
    number = _real(value, label)
    if number < 0:
        raise ValueError(f"{label} 不能为负。")
    return number


def positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{label} 必须是正整数。")
    number = int(value)
    if number < 1:
        raise ValueError(f"{label} 必须至少为 1。")
    return number


def nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{label} 必须是非负整数。")
    number = int(value)
    if number < 0:
        raise ValueError(f"{label} 不能为负。")
    return number


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters shared by every run in a comparison.

    ``threshold`` is the waiting-time threshold used for the tail probability
    (for example 5 minutes); it is not the queue capacity.
    """

    arrival_rate: float
    mean_service_time: float
    duration: float = 240.0
    warmup: float = 30.0
    threshold: float = 5.0
    replications: int = 20
    base_seed: int = 2026

    def __post_init__(self) -> None:
        arrival_rate = positive_float(self.arrival_rate, "平均到达率")
        mean_service_time = positive_float(self.mean_service_time, "平均服务时间")
        duration = positive_float(self.duration, "仿真时长")
        warmup = nonnegative_float(self.warmup, "预热时长")
        threshold = nonnegative_float(self.threshold, "超时阈值")
        replications = positive_int(self.replications, "重复次数")
        base_seed = nonnegative_int(self.base_seed, "随机种子")

        if warmup >= duration:
            raise ValueError("预热时长必须小于仿真时长，否则没有可统计的观测时段。")

        object.__setattr__(self, "arrival_rate", arrival_rate)
        object.__setattr__(self, "mean_service_time", mean_service_time)
        object.__setattr__(self, "duration", duration)
        object.__setattr__(self, "warmup", warmup)
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "replications", replications)
        object.__setattr__(self, "base_seed", base_seed)

    @property
    def service_rate(self) -> float:
        """Service rate of one window, in customers per minute."""
        return 1.0 / self.mean_service_time

    @property
    def offered_load(self) -> float:
        """Offered load ``a = lambda / mu`` in erlangs."""
        return self.arrival_rate * self.mean_service_time

    def rho(self, windows: int) -> float:
        """Traffic intensity ``lambda / (c * mu)`` for ``c`` windows."""
        count = positive_int(windows, "窗口数")
        return self.offered_load / count

    @property
    def observation_minutes(self) -> float:
        return self.duration - self.warmup


@dataclass(frozen=True)
class RunMetrics:
    """Metrics for one simulated time horizon at a fixed window count.

    Wait times are measured for customers who arrive in the observation window
    ``[warmup, duration]``.  Customers arriving before ``warmup`` only help
    establish the initial system state and contribute to calendar-time
    utilization.  Metrics that need an observed customer are ``NaN`` when the
    observation window contains no arrivals.
    """

    windows: int
    n_total: int
    n_observed: int
    n_over: int
    avg_wait: float
    max_wait: float
    utilization: float
    p_wait_over: float
    avg_system_time: float
    rho: float


@dataclass(frozen=True)
class Timeline:
    """Sampled queue state for illustrating one simulation run."""

    times: NDArray[np.float64]
    queue_lengths: NDArray[np.int64]
    busy_windows: NDArray[np.int64]
    warmup: float
    duration: float


@dataclass(frozen=True)
class SimulationResult:
    """Result of one simulation horizon."""

    metrics: RunMetrics
    timeline: Timeline | None = None
