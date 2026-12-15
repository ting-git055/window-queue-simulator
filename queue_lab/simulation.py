"""SimPy-based discrete-event simulation of a multi-window M/M/c queue.

Randomness is generated separately (NumPy) from the queue mechanics (SimPy):

* ``generate_customer_stream`` samples Poisson arrivals and exponential
  service times for one replication.
* ``simulate_stream`` feeds the same customer stream into SimPy for a given
  number of windows and lets the event engine handle contention, queueing and
  service.

Sharing the same stream across window counts implements common random numbers
for the configuration comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import simpy
from numpy.typing import NDArray

from .model import (
    RunMetrics,
    SimulationConfig,
    SimulationResult,
    Timeline,
    nonnegative_int,
    positive_float,
    positive_int,
)


@dataclass(frozen=True)
class CustomerStream:
    """Pre-sampled customers for one replication."""

    arrival_times: NDArray[np.float64]
    service_times: NDArray[np.float64]


def generate_customer_stream(config: SimulationConfig, seed: int) -> CustomerStream:
    """Sample Poisson arrivals and exponential service times for one horizon.

    Arrivals are generated until the next one would fall after ``duration``.
    The first and second random streams are independent, which keeps the
    arrival and service draws decoupled and reproducible.
    """

    if not isinstance(config, SimulationConfig):
        raise TypeError("config 必须是 SimulationConfig。")
    seed = nonnegative_int(seed, "随机种子")

    arrival_rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    service_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))

    arrivals: list[float] = []
    clock = 0.0
    while True:
        clock += float(arrival_rng.exponential(scale=1.0 / config.arrival_rate))
        if clock > config.duration:
            break
        arrivals.append(clock)

    arrival_array = np.asarray(arrivals, dtype=float)
    service_array = service_rng.exponential(
        scale=config.mean_service_time, size=arrival_array.size
    ).astype(float)
    return CustomerStream(arrival_times=arrival_array, service_times=service_array)


def _validate_stream(stream: CustomerStream, config: SimulationConfig) -> tuple[NDArray, NDArray]:
    if not isinstance(stream, CustomerStream):
        raise TypeError("stream 必须是 CustomerStream。")
    arrivals = np.asarray(stream.arrival_times, dtype=float)
    services = np.asarray(stream.service_times, dtype=float)
    if arrivals.ndim != 1 or services.ndim != 1 or arrivals.shape != services.shape:
        raise ValueError("到达时间与服务时间必须是一维数组且长度相同。")
    if arrivals.size and (
        not np.isfinite(arrivals).all()
        or not np.isfinite(services).all()
        or (arrivals < 0).any()
        or (services < 0).any()
    ):
        raise ValueError("到达时间与服务时间必须是有限的非负数。")
    if arrivals.size > 1 and (np.diff(arrivals) < 0).any():
        raise ValueError("到达时间必须按非降序排列。")
    if arrivals.size and float(arrivals.max()) > config.duration:
        raise ValueError("到达时间不能晚于仿真时长。")
    return arrivals, services


def simulate_stream(
    stream: CustomerStream,
    windows: int,
    config: SimulationConfig,
    *,
    record_timeline: bool = False,
    timeline_interval: float = 1.0,
) -> SimulationResult:
    """Run one SimPy simulation for pre-sampled customers.

    The system starts empty at time 0.  The observation window for waiting
    statistics is ``[warmup, duration]``.  If ``record_timeline`` is true, the
    queue length and number of busy windows are sampled at a fixed interval;
    that timeline is illustrative and is not used for the headline metrics.
    """

    if not isinstance(config, SimulationConfig):
        raise TypeError("config 必须是 SimulationConfig。")
    windows = positive_int(windows, "窗口数")
    timeline_interval = positive_float(timeline_interval, "采样间隔")
    arrivals, services = _validate_stream(stream, config)

    env = simpy.Environment()
    resource = simpy.Resource(env, capacity=windows)
    records: list[tuple[float, float, float]] = []

    def customer_process(arrival_time: float, service_time: float):
        with resource.request() as request:
            yield request
            service_start = env.now
            yield env.timeout(service_time)
            records.append((arrival_time, service_start, env.now))

    def arrival_process():
        for arrival_time, service_time in zip(arrivals, services):
            if arrival_time > env.now:
                yield env.timeout(arrival_time - env.now)
            env.process(customer_process(float(arrival_time), float(service_time)))

    timeline_times: list[float] = []
    timeline_queue: list[int] = []
    timeline_busy: list[int] = []

    if record_timeline:
        sample_count = int(math.floor(config.duration / timeline_interval)) + 1

        def observer_process():
            for index in range(sample_count):
                timeline_times.append(index * timeline_interval)
                timeline_queue.append(len(resource.queue))
                timeline_busy.append(resource.count)
                if index + 1 < sample_count:
                    yield env.timeout(timeline_interval)

        env.process(observer_process())

    env.process(arrival_process())
    env.run()

    if records:
        record_array = np.asarray(records, dtype=float)
        recorded_arrivals = record_array[:, 0]
        service_starts = record_array[:, 1]
        service_ends = record_array[:, 2]
        waits = service_starts - recorded_arrivals
    else:
        recorded_arrivals = service_starts = service_ends = waits = np.empty(0, dtype=float)

    observed = recorded_arrivals >= config.warmup
    observed_waits = waits[observed]
    n_observed = int(observed_waits.size)

    if n_observed:
        n_over = int(np.sum(observed_waits > config.threshold))
        avg_wait = float(observed_waits.mean())
        max_wait = float(observed_waits.max())
        p_wait_over = float(n_over / n_observed)
        avg_system_time = float(np.mean(service_ends[observed] - recorded_arrivals[observed]))
    else:
        n_over = 0
        avg_wait = math.nan
        max_wait = math.nan
        p_wait_over = math.nan
        avg_system_time = math.nan

    if service_ends.size:
        overlap = np.clip(
            np.minimum(service_ends, config.duration)
            - np.maximum(service_starts, config.warmup),
            0.0,
            None,
        )
        utilization = float(overlap.sum() / (windows * config.observation_minutes))
    else:
        utilization = 0.0

    metrics = RunMetrics(
        windows=windows,
        n_total=int(arrivals.size),
        n_observed=n_observed,
        n_over=n_over,
        avg_wait=avg_wait,
        max_wait=max_wait,
        utilization=utilization,
        p_wait_over=p_wait_over,
        avg_system_time=avg_system_time,
        rho=config.rho(windows),
    )

    timeline = None
    if record_timeline:
        timeline = Timeline(
            times=np.asarray(timeline_times, dtype=float),
            queue_lengths=np.asarray(timeline_queue, dtype=np.int64),
            busy_windows=np.asarray(timeline_busy, dtype=np.int64),
            warmup=config.warmup,
            duration=config.duration,
        )

    return SimulationResult(metrics=metrics, timeline=timeline)


def simulate_once(
    config: SimulationConfig,
    windows: int,
    seed: int,
    *,
    record_timeline: bool = False,
) -> SimulationResult:
    """Sample one customer stream and simulate one run with SimPy."""

    stream = generate_customer_stream(config, seed)
    return simulate_stream(stream, windows, config, record_timeline=record_timeline)
